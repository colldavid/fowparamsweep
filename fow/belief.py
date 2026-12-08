"""Exact belief tracker: the set of full boards consistent with everything
observed. Boards are stored compactly as tuples
(placement64, turn, castling_rights_bitboard, ep_square_or_-1) — no
chess.Board objects are kept alive. Expansion branches every board by every
opponent pseudo-legal move with early rejection against the next observation;
children are produced by direct placement surgery (no push/pop), verified
equivalent to python-chess in tests. When the set exceeds `cap` after
filtering, a uniform random subset is kept and `overflowed` is latched.
"""
from __future__ import annotations

import random

import chess

from . import rules

Key = tuple[str, bool, int, int]

_EP_NONE = -1
_START_KEY: Key | None = None


def board_key(board: chess.Board) -> Key:
    pl = ["-"] * 64
    for s, p in board.piece_map().items():
        pl[s] = p.symbol()
    ep = board.ep_square if (board.ep_square is not None
                             and board.has_pseudo_legal_en_passant()) else _EP_NONE
    return ("".join(pl), board.turn, board.clean_castling_rights(), ep)


def board_from_key(key: Key) -> chess.Board:
    pl, turn, cr, ep = key
    b = chess.Board(None)
    for s in range(64):
        c = pl[s]
        if c != "-":
            b.set_piece_at(s, chess.Piece.from_symbol(c))
    b.turn = turn
    b.castling_rights = cr
    b.ep_square = ep if ep >= 0 else None
    return b


def fen_key(fen: str) -> Key:
    return board_key(chess.Board(fen))


def child_key(key: Key, move: chess.Move) -> Key:
    """Key of the position after `move`, by placement surgery (no push)."""
    pl, turn, cr, ep = key
    l = list(pl)
    fr, to = move.from_square, move.to_square
    pc = l[fr]
    captured = l[to]
    white_mover = pc.isupper()
    # en passant capture: pawn moves diagonally to an empty square
    if pc in "Pp" and (fr & 7) != (to & 7) and l[to] == "-":
        l[to - 8 if white_mover else to + 8] = "-"
    # castling: king moves two files; move the rook too
    if pc in "Kk" and abs((fr & 7) - (to & 7)) > 1:
        if to > fr:
            rf, rt = fr + 3, fr + 1
        else:
            rf, rt = fr - 4, fr - 1
        l[rt] = l[rf]
        l[rf] = "-"
    if move.promotion:
        sym = chess.piece_symbol(move.promotion)
        l[to] = sym.upper() if white_mover else sym
    else:
        l[to] = pc
    l[fr] = "-"
    # castling rights: king move clears the mover's back rank bits; any move
    # from or to a rights square (rook moved or captured) clears that bit
    ncr = cr
    if pc in "Kk":
        ncr &= ~(chess.BB_RANK_1 if white_mover else chess.BB_RANK_8)
    if captured in "Kk":    # king captured: that side's rights are gone
        ncr &= ~(chess.BB_RANK_1 if captured == "K" else chess.BB_RANK_8)
    ncr &= ~(chess.BB_SQUARES[fr] | chess.BB_SQUARES[to])
    # new ep square (xfen: only if an enemy pawn could pseudo-legally capture)
    nep = _EP_NONE
    if pc in "Pp" and abs(to - fr) == 16:
        opp_pawn = "p" if white_mover else "P"
        f = to & 7
        if (f > 0 and l[to - 1] == opp_pawn) or (f < 7 and l[to + 1] == opp_pawn):
            nep = (fr + to) // 2
    return ("".join(l), not turn, ncr, nep)


def key_consistent(key: Key, obs: str, color: chess.Color) -> bool:
    own = rules.own_symbols(color)
    pl = key[0]
    for i in range(64):
        c = obs[i]
        if c == "?":
            if pl[i] in own:
                return False
        elif c != pl[i]:
            return False
    return True


def _move_ok_on_key(key: Key, move: chess.Move) -> bool:
    """Is a move (already known to be true-board-legal) applicable to this
    candidate board? Everything our own move touches is visible — and hence
    identical across consistent boards — except the en passant right."""
    pl, _turn, cr, ep = key
    pc = pl[move.from_square]
    if pc == "-":
        return False
    if pc in "Pp" and (move.from_square & 7) != (move.to_square & 7) and pl[move.to_square] == "-":
        return ep == move.to_square                     # ep capture requires the right
    return True


class Belief:
    def __init__(self, color: chess.Color, cap: int | None = 5000, seed: int = 0):
        self.color = color
        self.cap = cap
        self.rng = random.Random(seed)
        self.keys: set[Key] = {board_key(chess.Board())}
        self.overflowed = False          # latched once the set is ever truncated

    @property
    def size(self) -> int:
        return len(self.keys)

    def contains(self, fen: str) -> bool:
        return fen_key(fen) in self.keys

    # -- updates ------------------------------------------------------------

    def update_own_move(self, move: chess.Move) -> None:
        """Apply our (referee-accepted) move to every board. Boards on which it
        is impossible (missing ep right) are refuted and dropped."""
        self.keys = {child_key(k, move) for k in self.keys if _move_ok_on_key(k, move)}

    def expand_opponent(self, obs: str | None = None) -> None:
        """Branch every board by every opponent pseudo-legal move. With `obs`
        (the observation we just received, i.e. after their move) impossible
        branches are rejected early: a destination we see as empty, a capture
        of a piece we see still standing, a source square we still see
        occupied, or a visible piece-letter mismatch."""
        own = rules.own_symbols(self.color)
        new: set[Key] = set()
        add = new.add
        for k in self.keys:
            b = board_from_key(k)
            pl = k[0]
            for m in rules.pseudo_legal_moves(b):
                fr, to = m.from_square, m.to_square
                if obs is not None:
                    c_to = obs[to]
                    if c_to == "-":
                        continue
                    if c_to in own:
                        continue
                    pc = pl[fr]
                    if m.promotion:
                        sym = chess.piece_symbol(m.promotion)
                        sym = sym.upper() if pc.isupper() else sym
                    else:
                        sym = pc
                    if c_to != "?" and c_to != sym:
                        continue
                    if obs[fr] not in ("?", "-"):
                        continue
                    if pc in "Pp" and (fr & 7) != (to & 7) and pl[to] == "-":
                        cap_sq = to - 8 if pc.isupper() else to + 8
                        if obs[cap_sq] in own:
                            continue
                add(child_key(k, m))
        self.keys = new

    def expand_opponent_reference(self) -> None:
        """Push/pop reference expansion (no pruning); used by equivalence tests."""
        new: set[Key] = set()
        for k in self.keys:
            b = board_from_key(k)
            for m in rules.pseudo_legal_moves(b):
                b.push(m)
                new.add(board_key(b))
                b.pop()
        self.keys = new

    def filter(self, obs: str) -> None:
        """Drop boards inconsistent with obs, then enforce the cap."""
        self.keys = {k for k in self.keys if key_consistent(k, obs, self.color)}
        self._truncate()

    def refute_move(self, move: chess.Move) -> None:
        """The referee rejected `move` as illegal on the true board: keep only
        boards on which it is not pseudo-legal."""
        keep = set()
        for k in self.keys:
            b = board_from_key(k)
            if not rules.is_pseudo_legal(b, move):
                keep.add(k)
        if keep:            # never empty the belief on a refutation
            self.keys = keep

    def _truncate(self) -> None:
        if self.cap is not None and len(self.keys) > self.cap:
            self.keys = set(self.rng.sample(sorted(self.keys), self.cap))
            self.overflowed = True

    # -- sampling -----------------------------------------------------------

    def sample(self, k: int, rng: random.Random, weight_fn=None) -> list[chess.Board]:
        """k boards; uniform without replacement (all of them if size <= k, in
        which case rng is not consumed). With weight_fn: weighted, with
        replacement."""
        keys = sorted(self.keys)
        if weight_fn is not None:
            boards = [board_from_key(x) for x in keys]
            w = [weight_fn(b) for b in boards]
            idx = rng.choices(range(len(boards)), weights=w, k=k)
            return [boards[i] for i in idx]
        if len(keys) > k:
            keys = rng.sample(keys, k)
        return [board_from_key(x) for x in keys]
