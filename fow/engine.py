"""Stockfish wrapper and FoW-specific move scoring.

FoW has no check, but Stockfish and python-chess do: on a sampled board where
our king is attacked, Stockfish would only consider evasions, and a position
with the non-moving side's king attacked is "invalid" to both. So a candidate
move is scored by *making it* and evaluating the result:

    score_move(board, move, depth) -> float in [-1, 1], from the mover's POV
      - their king gone after the move: +1
      - our king attacked by any of their pieces: -1 (a clairvoyant opponent takes it)
      - else -clamp(tanh(cp/600)) with cp Stockfish's score for the side to
        move (the opponent) at `depth`.

MultiPV is never used on the pre-move position, and never on a position where
either king is attacked. (position, move, depth) -> score is cached within a
move decision (cleared by new_decision()).

Transport: a minimal synchronous UCI client over pipes. python-chess's
SimpleEngine costs ~2 ms per depth-1 call on Windows (asyncio proactor
round-trips); the raw client costs ~0.3 ms, which is the difference between
B1 decisions fitting the brief's 0.15-0.4 s budget or not.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import chess

from . import rules

_ROOT = Path(__file__).resolve().parents[1]
MATE_CP = 100000
_PT_SYMS = [(chess.PAWN, "Pp"), (chess.KNIGHT, "Nn"), (chess.BISHOP, "Bb"),
            (chess.ROOK, "Rr"), (chess.QUEEN, "Qq"), (chess.KING, "Kk")]
_RUNS = re.compile(r"-+")
# positions Stockfish 19 refuses with a fatal "Unsupported position" error
# (a repaired belief board or a fog-as-empty board can have them)
UNSUPPORTED = (chess.STATUS_TOO_MANY_KINGS | chess.STATUS_NO_WHITE_KING | chess.STATUS_NO_BLACK_KING
               | chess.STATUS_PAWNS_ON_BACKRANK | chess.STATUS_TOO_MANY_WHITE_PAWNS
               | chess.STATUS_TOO_MANY_BLACK_PAWNS | chess.STATUS_TOO_MANY_WHITE_PIECES
               | chess.STATUS_TOO_MANY_BLACK_PIECES | chess.STATUS_OPPOSITE_CHECK)


def unsupported(board: chess.Board) -> bool:
    return bool(board.status() & UNSUPPORTED)


def find_stockfish() -> str:
    p = os.environ.get("STOCKFISH")
    if p:
        return p
    w = shutil.which("stockfish")
    if w:
        return w
    for cand in sorted((_ROOT / "tools").rglob("stockfish*")):
        if cand.is_file() and (cand.suffix == ".exe" or os.access(cand, os.X_OK)):
            return str(cand)
    raise FileNotFoundError(
        "No Stockfish binary: set STOCKFISH, put one on PATH, or in tools/")


class EngineDied(RuntimeError):
    pass


class UCI:
    """Synchronous UCI over pipes. One engine process, reused."""

    def __init__(self, path: str, options: dict):
        self.path = path
        self.options = options
        self.multipv = 1
        self.proc: subprocess.Popen | None = None
        self.deaths = 0
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(
            [self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._send("uci")
        self._wait("uciok")
        for k, v in self.options.items():
            self._send(f"setoption name {k} value {v}")
        self._send("setoption name MultiPV value 1")
        self.multipv = 1
        self._send("isready")
        self._wait("readyok")

    def _send(self, s: str):
        try:
            self.proc.stdin.write(s + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise EngineDied(f"{e} on write; exit code {self.proc.poll()}; "
                             f"last cmd {s[:80]!r}")

    def _wait(self, prefix: str) -> list[str]:
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise EngineDied(f"exit code {self.proc.poll()}; last: {lines[-3:]}")
            line = line.rstrip("\r\n")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def restart(self):
        self.deaths += 1
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                f.close()               # a dead pipe's buffered writer raises on flush
            except OSError:
                pass
        try:
            self.proc.kill()
        except OSError:
            pass
        self._start()

    BATCH = 16   # queued position/go pairs per write; small enough for the pipes

    def go(self, fen: str, depth: int, multipv: int = 1) -> dict[int, tuple[int, str | None]]:
        """{multipv_index: (cp_from_side_to_move, first_pv_move_uci)}.
        Mate scores are mapped to ±MATE_CP."""
        if multipv != self.multipv:
            self._send(f"setoption name MultiPV value {multipv}")
            self.multipv = multipv
        self._send(f"position fen {fen}\ngo depth {depth}")
        return self._parse(self._wait("bestmove"))

    def go_many(self, fens: list[str], depth: int) -> list[dict[int, tuple[int, str | None]]]:
        """Pipelined single-PV searches: Stockfish queues `position`/`go`
        pairs and runs them in order, so one write per BATCH positions
        removes the per-call pipe round-trip (the dominant cost at depth 1)."""
        if self.multipv != 1:
            self._send("setoption name MultiPV value 1")
            self.multipv = 1
        out = []
        for i in range(0, len(fens), self.BATCH):
            chunk = fens[i:i + self.BATCH]
            self._send("".join(f"position fen {f}\ngo depth {depth}\n" for f in chunk)[:-1])
            for _ in chunk:
                out.append(self._parse(self._wait("bestmove")))
        return out

    @staticmethod
    def _parse(lines: list[str]) -> dict[int, tuple[int, str | None]]:
        out: dict[int, tuple[int, str | None]] = {}
        for line in lines:
            if not line.startswith("info ") or " score " not in line:
                continue
            tok = line.split()
            try:
                i = tok.index("score")
                kind, val = tok[i + 1], int(tok[i + 2])
            except (ValueError, IndexError):
                continue
            cp = val if kind == "cp" else (MATE_CP if val > 0 else -MATE_CP)
            idx = int(tok[tok.index("multipv") + 1]) if "multipv" in tok else 1
            mv = tok[tok.index("pv") + 1] if "pv" in tok and tok.index("pv") + 1 < len(tok) else None
            out[idx] = (cp, mv)
        return out

    def quit(self):
        if self.proc is None:
            return
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None


class Engine:
    def __init__(self, path: str | None = None, threads: int = 1, hash_mb: int = 16):
        self.path = path or find_stockfish()
        self.uci = UCI(self.path, {"Threads": threads, "Hash": hash_mb})
        self.cache: dict = {}
        self.unsupported = 0             # positions scored as lost without the engine

    @property
    def deaths(self) -> int:
        return self.uci.deaths

    def new_decision(self):
        self.cache.clear()

    @staticmethod
    def fen(board: chess.Board) -> str:
        """board.fen() without its python-side overhead (board_fen() alone
        costs ~0.25 ms); clocks fixed at 0 1 (irrelevant to a fixed-depth
        eval, and it improves cache hits)."""
        pl = ["-"] * 64
        occ_w = board.occupied_co[chess.WHITE]
        for pt, syms in _PT_SYMS:
            bb = board.pieces_mask(pt, chess.WHITE) | board.pieces_mask(pt, chess.BLACK)
            while bb:
                sq = (bb & -bb).bit_length() - 1
                pl[sq] = syms[0] if occ_w >> sq & 1 else syms[1]
                bb &= bb - 1
        ranks = []
        for r in range(7, -1, -1):
            row = "".join(pl[r * 8:r * 8 + 8])
            if "-" in row:
                row = _RUNS.sub(lambda m: str(len(m.group(0))), row)
            ranks.append(row)
        ep = chess.SQUARE_NAMES[board.ep_square] if board.has_pseudo_legal_en_passant() else "-"
        return (f"{'/'.join(ranks)} {'w' if board.turn else 'b'} "
                f"{board.castling_xfen()} {ep} 0 1")

    def _go(self, board: chess.Board, depth: int, multipv: int = 1):
        fen = self.fen(board)
        try:
            return self.uci.go(fen, depth, multipv)
        except EngineDied as e:
            print(f"engine died ({e}) on {fen}; restarting", file=sys.stderr)
            self.uci.restart()
            return self.uci.go(fen, depth, multipv)   # second death propagates

    def score_moves(self, pairs: list[tuple[chess.Board, chess.Move]], depth: int) -> list[float]:
        """score_move for many (board, move) pairs with one pipelined engine
        pass over the distinct, uncached resulting positions."""
        vals: list[float | None] = [None] * len(pairs)
        todo: list[tuple[int, str, bool]] = []
        for i, (board, move) in enumerate(pairs):
            b = board.copy(stack=False)
            rules.apply(b, move)
            them = b.turn
            us = not them
            their_king = b.king(them)
            if their_king is None:
                vals[i] = 1.0
                continue
            our_king = b.king(us)
            if our_king is not None and b.is_attacked_by(them, our_king):
                vals[i] = -1.0
                continue
            fen = self.fen(b)            # the score depends only on the result
            v = self.cache.get((fen, depth))
            if v is not None:
                vals[i] = v
            elif unsupported(b):         # the brief: treat as a terminal loss and log it
                self.unsupported += 1
                self.cache[(fen, depth)] = vals[i] = -1.0
            else:
                todo.append((i, fen, b.is_attacked_by(us, their_king)))
        if todo:
            order = list(dict.fromkeys(f for _, f, _ in todo))
            try:
                res = self.uci.go_many(order, depth)
            except EngineDied as e:
                print(f"engine died ({e}); restarting", file=sys.stderr)
                self.uci.restart()
                try:
                    res = self.uci.go_many(order, depth)
                except EngineDied:
                    print("engine unusable; scoring batch as loss", file=sys.stderr)
                    res = [{} for _ in order]
            by_fen = dict(zip(order, res))
            for i, fen, in_check in todo:
                r = by_fen[fen]
                cp = r[1][0] if 1 in r else (-MATE_CP if in_check else 0)
                v = -max(-1.0, min(1.0, math.tanh(cp / 600.0)))
                self.cache[(fen, depth)] = v
                vals[i] = v
        return vals  # type: ignore[return-value]

    def score_move(self, board: chess.Board, move: chess.Move, depth: int) -> float:
        return self.score_moves([(board, move)], depth)[0]

    def top_moves(self, board: chess.Board, depth: int, n: int) -> list[chess.Move] | None:
        """Top-n replies by Stockfish. None if MultiPV is not allowed here
        (either king attacked / missing) or nothing came back."""
        wk, bk = board.king(chess.WHITE), board.king(chess.BLACK)
        if wk is None or bk is None:
            return None
        if board.is_attacked_by(chess.BLACK, wk) or board.is_attacked_by(chess.WHITE, bk):
            return None
        if unsupported(board):
            self.unsupported += 1
            return None
        try:
            res = self._go(board, depth, multipv=n)
        except EngineDied:
            return None
        out = []
        for idx in sorted(res):
            mv = res[idx][1]
            if mv and mv != "(none)":
                try:
                    out.append(chess.Move.from_uci(mv))
                except ValueError:
                    pass
        return out or None

    def play(self, board: chess.Board, depth: int) -> chess.Move | None:
        """Best move (used by the naive_stockfish opponent)."""
        if unsupported(board):
            self.unsupported += 1
            return None
        try:
            res = self._go(board, depth)
        except EngineDied:
            return None
        mv = res.get(1, (0, None))[1]
        if not mv or mv == "(none)":
            return None
        try:
            return chess.Move.from_uci(mv)
        except ValueError:
            return None

    def close(self):
        self.uci.quit()
