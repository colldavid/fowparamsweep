"""Baseline opponents: random, greedy (capture highest value visible piece else
random), naive_stockfish (treat fog as empty, play Stockfish's move — known to
be weaker than greedy in FoW, a useful sanity check).

None of them track a belief. They generate moves on the visible board (fog =
empty) and, except naive_stockfish, restrict to *safe* moves — moves whose
path and destination are visibly empty (or a visible capture) — which are
guaranteed legal on the true board. Only pawn pushes, slider moves, castling
rook-paths and en passant can be visible-board-legal but true-board-illegal,
and the safe filter excludes exactly those.
"""
from __future__ import annotations

import random
import time

import chess

from fow import rules

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 12}


class VisiblePolicy:
    """Beliefless base: tracks the latest observation and own castling flags."""

    def __init__(self, cfg: dict, game_seed: int):
        self.cfg = cfg
        base = (int(cfg.get("seed", 0)) & 0xFFFFFFFF) * 1000003 + (game_seed & 0xFFFFFFFF)
        self.rng = random.Random(base)
        self.color: chess.Color | None = None
        self.obs: str | None = None
        self._king_moved = False
        self._rook_moved = {True: False, False: False}   # kingside / queenside
        self._cands: list[chess.Move] = []

    def set_color(self, color):
        self.color = color

    def _track_castling(self):
        home = 0 if self.color == chess.WHITE else 7
        king_sym = "K" if self.color == chess.WHITE else "k"
        rook_sym = "R" if self.color == chess.WHITE else "r"
        if self.obs[chess.square(4, home)] != king_sym:
            self._king_moved = True
        if self.obs[chess.square(7, home)] != rook_sym:
            self._rook_moved[True] = True
        if self.obs[chess.square(0, home)] != rook_sym:
            self._rook_moved[False] = True

    def on_obs(self, ply, obs):
        self.obs = obs
        self._track_castling()

    def on_forced(self, move):
        pass

    def on_committed(self, move):
        pass

    def visible_board(self) -> chess.Board:
        b = chess.Board(None)
        for s in range(64):
            c = self.obs[s]
            if c not in ("-", "?"):
                b.set_piece_at(s, chess.Piece.from_symbol(c))
        b.turn = self.color
        rights = 0
        home = 0 if self.color == chess.WHITE else 7
        if not self._king_moved:
            if not self._rook_moved[True]:
                rights |= chess.BB_SQUARES[chess.square(7, home)]
            if not self._rook_moved[False]:
                rights |= chess.BB_SQUARES[chess.square(0, home)]
        b.castling_rights = rights
        return b

    def _is_safe(self, board: chess.Board, m: chess.Move) -> bool:
        obs = self.obs
        if board.is_castling(m) or (
                board.piece_type_at(m.from_square) == chess.KING
                and abs(chess.square_file(m.to_square) - chess.square_file(m.from_square)) > 1):
            home = 0 if self.color == chess.WHITE else 7
            files = (5, 6) if chess.square_file(m.to_square) == 6 else (1, 2, 3)
            return all(obs[chess.square(f, home)] == "-" for f in files)
        for s in chess.SquareSet.between(m.from_square, m.to_square):
            if obs[s] != "-":
                return False
        dest = obs[m.to_square]
        if board.piece_at(m.to_square) is not None:      # visible capture
            return True
        return dest == "-"

    def safe_moves(self) -> list[chess.Move]:
        V = self.visible_board()
        moves = sorted(rules.pseudo_legal_moves(V), key=lambda m: m.uci())
        safe = [m for m in moves if self._is_safe(V, m)]
        return safe if safe else moves                   # forced risk fallback

    def _log(self, policy, move, t0):
        return {"policy": policy, "color": "white" if self.color == chess.WHITE else "black",
                "chosen": move.uci(), "time_s": round(time.monotonic() - t0, 4)}

    def on_reject(self, move):
        self._cands = [m for m in self._cands if m != move]

    def next_choice(self) -> chess.Move:
        if not self._cands:
            self._cands = [m for m in sorted(rules.pseudo_legal_moves(self.visible_board()),
                                             key=lambda m: m.uci())]
        return self._cands.pop(0)

    def close(self):
        pass


class RandomPolicy(VisiblePolicy):
    def choose(self):
        t0 = time.monotonic()
        cands = self.safe_moves()
        mv = self.rng.choice(cands)
        self._cands = [m for m in cands if m != mv]
        return mv, self._log("random", mv, t0)


class GreedyPolicy(VisiblePolicy):
    def choose(self):
        t0 = time.monotonic()
        V = self.visible_board()
        cands = self.safe_moves()
        caps = [(PIECE_VALUES[V.piece_type_at(m.to_square)], m)
                for m in cands if V.piece_at(m.to_square) is not None]
        if caps:
            best = max(v for v, _ in caps)
            mv = self.rng.choice([m for v, m in caps if v == best])
        else:
            mv = self.rng.choice(cands)
        self._cands = [m for m in cands if m != mv]
        return mv, self._log("greedy", mv, t0)


class NaiveStockfishPolicy(VisiblePolicy):
    """Treats fog as empty and asks Stockfish. If the enemy king is fogged it
    is parked on the fog square farthest from our king so the position parses."""

    def __init__(self, cfg, game_seed):
        super().__init__(cfg, game_seed)
        self.depth = int(cfg.get("depth", 6))
        self.engine = None

    def _ensure_engine(self):
        if self.engine is None:
            from fow.engine import Engine
            self.engine = Engine()

    def choose(self):
        t0 = time.monotonic()
        self._ensure_engine()
        b = self.visible_board()
        them = not self.color
        if b.king(them) is None:
            my_k = b.king(self.color)
            fog = [s for s in range(64) if self.obs[s] == "?" and b.piece_at(s) is None]
            if fog:
                park = max(fog, key=lambda s: (chess.square_distance(s, my_k), -s))
                b.set_piece_at(park, chess.Piece(chess.KING, them))
        mv = None
        try:
            res = self.engine.sf.play(b, chess.engine.Limit(depth=self.depth))
            mv = res.move
        except Exception:
            mv = None
        cands = self.safe_moves()
        if mv is None or not rules.is_pseudo_legal(self.visible_board(), mv):
            mv = self.rng.choice(cands)
        self._cands = [m for m in cands if m != mv]
        return mv, self._log("naive_stockfish", mv, t0)

    def close(self):
        if self.engine is not None:
            self.engine.close()
