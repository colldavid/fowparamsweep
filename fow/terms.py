"""Vision / shrinkage / exposure terms. All computed per sampled board from
our color's point of view. Terms enter the evaluation in potential form,
Φ(after) − Φ(before) on the same board, so a move is credited only for
*changing* vision/exposure, never for the level; shrinkage is already a
difference.
"""
from __future__ import annotations

import math
from collections import Counter

import chess

from . import rules

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9}


def vision_count(board: chess.Board, color: chess.Color) -> float:
    """|visible_squares| / 64."""
    return len(rules.visible_squares(board, color)) / 64.0


def exposure(board: chess.Board, color: chess.Color, king_value: int = 12) -> float:
    """Σ over our pieces standing on a square the opponent can see of
    value(piece)/total_own_value (P=1 N=3 B=3 R=5 Q=9, king=king_value)."""
    opp_vis = rules.visible_squares(board, not color)
    total = 0
    seen = 0
    for sq, p in board.piece_map().items():
        if p.color != color:
            continue
        v = king_value if p.piece_type == chess.KING else PIECE_VALUES[p.piece_type]
        total += v
        if sq in opp_vis:
            seen += v
    return seen / total if total else 0.0


def shrinkage(move: chess.Move, sampled_boards: list[chess.Board],
              color: chess.Color, entropy: bool = False) -> float:
    """Expected fraction of the currently sampled boards ruled out by the
    observation we would receive after `move`: 1 − Σ_o p(o)², with p(o) the
    fraction of sampled boards producing observation o after the move.
    Board-independent per move; in [0, 1]; 0 when all boards yield the same
    observation. With entropy=True, returns H(o)/log2(n) instead (also [0,1])."""
    if not sampled_boards:
        return 0.0
    obs = []
    for b in sampled_boards:
        c = b.copy(stack=False)
        rules.apply(c, move)
        obs.append(rules.observation(c, color))
    n = len(obs)
    counts = Counter(obs).values()
    if entropy:
        if n < 2:
            return 0.0
        h = -sum((k / n) * math.log2(k / n) for k in counts)
        return h / math.log2(n)
    return 1.0 - sum((k / n) ** 2 for k in counts)
