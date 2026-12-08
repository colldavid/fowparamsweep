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
either king is attacked. (fen, move, depth) -> score is cached within a move
decision (cleared by new_decision()).
"""
from __future__ import annotations

import math
import os
import shutil
import sys
from pathlib import Path

import chess
import chess.engine

from . import rules

_ROOT = Path(__file__).resolve().parents[1]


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


class Engine:
    def __init__(self, path: str | None = None, threads: int = 1, hash_mb: int = 16):
        self.path = path or find_stockfish()
        self.threads = threads
        self.hash_mb = hash_mb
        self.sf: chess.engine.SimpleEngine | None = None
        self.cache: dict = {}
        self._open()

    def _open(self):
        self.sf = chess.engine.SimpleEngine.popen_uci(self.path)
        self.sf.configure({"Threads": self.threads, "Hash": self.hash_mb})

    def _restart(self):
        try:
            self.sf.close()
        except Exception:
            pass
        self._open()

    def new_decision(self):
        self.cache.clear()

    def eval_cp(self, board: chess.Board, depth: int) -> int:
        """Centipawns from the side to move's view ('score' of analyse)."""
        info = self.sf.analyse(board, chess.engine.Limit(depth=depth))
        return info["score"].relative.score(mate_score=100000)

    def score_move(self, board: chess.Board, move: chess.Move, depth: int) -> float:
        key = (board.board_fen(), board.turn, board.castling_rights,
               board.ep_square, move.uci() if hasattr(move, "uci") else move, depth)
        v = self.cache.get(key)
        if v is not None:
            return v
        b = board.copy(stack=False)
        rules.apply(b, move)
        them = b.turn
        us = not them
        their_king = b.king(them)
        our_king = b.king(us)
        if their_king is None:
            v = 1.0
        elif our_king is not None and b.is_attacked_by(them, our_king):
            v = -1.0
        else:
            try:
                cp = self.eval_cp(b, depth)
                v = -max(-1.0, min(1.0, math.tanh(cp / 600.0)))
            except chess.engine.EngineTerminatedError:
                # python-chess/Stockfish flagged the position invalid: terminal
                print(f"engine died on {b.fen()}; treating as loss", file=sys.stderr)
                self._restart()
                v = -1.0
            except chess.engine.EngineError:
                print(f"engine error on {b.fen()}; treating as loss", file=sys.stderr)
                v = -1.0
        self.cache[key] = v
        return v

    def top_moves(self, board: chess.Board, depth: int, n: int) -> list[chess.Move] | None:
        """Top-n replies by Stockfish. None if MultiPV is not allowed here
        (either king attacked) or the engine refuses; caller must fall back."""
        wk, bk = board.king(chess.WHITE), board.king(chess.BLACK)
        if wk is None or bk is None:
            return None
        if board.is_attacked_by(chess.BLACK, wk) or board.is_attacked_by(chess.WHITE, bk):
            return None
        try:
            infos = self.sf.analyse(board, chess.engine.Limit(depth=depth), multipv=n)
            out = []
            for info in infos:
                pv = info.get("pv")
                if pv:
                    out.append(pv[0])
            return out or None
        except chess.engine.EngineTerminatedError:
            self._restart()
            return None
        except chess.engine.EngineError:
            return None

    def close(self):
        if self.sf is not None:
            try:
                self.sf.quit()
            except Exception:
                pass
            self.sf = None
