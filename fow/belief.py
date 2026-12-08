"""Exact belief tracker: the set of full boards consistent with everything
observed.

Storage: a NumPy uint8 array of unique 66-byte records — placement[64]
(FEN letters, '-' empty, a1..h8), castling bits (1=K 2=Q 4=k 8=q), ep square
(255 = none). All boards share the side to move (`turn`). No chess.Board
objects are kept alive.

Expansion branches every board by every opponent pseudo-legal move, rejects
children inconsistent with the observation we just received, and dedups.
The hot path is the compiled core in fowfast.c (loaded via _fast.py); the
pure-Python path here is the reference implementation and the tests assert
the two agree on random positions. Filtering, applying our own move, and
move-legality checks are vectorised over the array.

When the set exceeds `cap` after filtering, a uniform random subset is kept
and `overflowed` is latched. Row order is deterministic given the update
history, so sampling with a seeded RNG is reproducible (the referee replays
it to compute truth_in_belief / truth_in_sample).
"""
from __future__ import annotations

import random

import chess
import numpy as np

from . import rules
from . import _fast

REC = 66
EP_NONE = 255
_EMPTY = ord("-")
_CORNER_BIT = {chess.H1: 1, chess.A1: 2, chess.H8: 4, chess.A8: 8}
_OWN = {chess.WHITE: np.frombuffer(b"PNBRQK", dtype=np.uint8),
        chess.BLACK: np.frombuffer(b"pnbrqk", dtype=np.uint8)}

Key = bytes


# ---------------------------------------------------------------------------
# key <-> board

def board_key(board: chess.Board) -> Key:
    pl = bytearray(b"-" * 64)
    for s, p in board.piece_map().items():
        pl[s] = ord(p.symbol())
    cr = board.clean_castling_rights()
    c = ((1 if cr & chess.BB_H1 else 0) | (2 if cr & chess.BB_A1 else 0)
         | (4 if cr & chess.BB_H8 else 0) | (8 if cr & chess.BB_A8 else 0))
    ep = board.ep_square if (board.ep_square is not None
                             and board.has_pseudo_legal_en_passant()) else EP_NONE
    return bytes(pl) + bytes((c, ep))


def key_to_fen(key: Key, turn: chess.Color) -> str:
    ranks = []
    for r in range(7, -1, -1):
        row, run = [], 0
        for ch in key[r * 8:r * 8 + 8]:
            if ch == _EMPTY:
                run += 1
            else:
                if run:
                    row.append(str(run))
                    run = 0
                row.append(chr(ch))
        if run:
            row.append(str(run))
        ranks.append("".join(row))
    c = key[64]
    cast = "".join(s for bit, s in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if c & bit) or "-"
    ep = chess.SQUARE_NAMES[key[65]] if key[65] != EP_NONE else "-"
    return f"{'/'.join(ranks)} {'w' if turn else 'b'} {cast} {ep} 0 1"


def board_from_key(key: Key, turn: chess.Color) -> chess.Board:
    return chess.Board(key_to_fen(key, turn))


def fen_key(fen: str) -> Key:
    return board_key(chess.Board(fen))


def child_key(key: Key, move: chess.Move) -> Key:
    """Key after `move`, by placement surgery (reference implementation of
    the C core's `emit`; verified against python-chess push in tests)."""
    l = bytearray(key)
    fr, to = move.from_square, move.to_square
    pc = chr(l[fr])
    captured = chr(l[to])
    white = pc.isupper()
    if pc in "Pp" and (fr & 7) != (to & 7) and captured == "-":
        l[to - 8 if white else to + 8] = _EMPTY
    if pc in "Kk" and abs((fr & 7) - (to & 7)) > 1:
        if to > fr:
            rf, rt = fr + 3, fr + 1
        else:
            rf, rt = fr - 4, fr - 1
        l[rt] = l[rf]
        l[rf] = _EMPTY
    if move.promotion:
        sym = chess.piece_symbol(move.promotion)
        l[to] = ord(sym.upper() if white else sym)
    else:
        l[to] = ord(pc)
    l[fr] = _EMPTY
    cr = l[64]
    if pc in "Kk":
        cr &= ~3 if white else ~12
    if captured == "K":
        cr &= ~3
    if captured == "k":
        cr &= ~12
    cr &= ~_CORNER_BIT.get(fr, 0)
    cr &= ~_CORNER_BIT.get(to, 0)
    l[64] = cr & 15
    ep = EP_NONE
    if pc in "Pp" and abs(to - fr) == 16:
        opp = ord("p" if white else "P")
        f = to & 7
        if (f > 0 and l[to - 1] == opp) or (f < 7 and l[to + 1] == opp):
            ep = (fr + to) // 2
    l[65] = ep
    return bytes(l)


def key_consistent(key: Key, obs: str, color: chess.Color) -> bool:
    own = rules.own_symbols(color)
    for i in range(64):
        c = obs[i]
        if c == "?":
            if chr(key[i]) in own:
                return False
        elif ord(c) != key[i]:
            return False
    return True


def _early_reject(pl: Key, m: chess.Move, obs: str, own: frozenset) -> bool:
    fr, to = m.from_square, m.to_square
    c_to = obs[to]
    if c_to == "-" or c_to in own:
        return True
    pc = chr(pl[fr])
    if m.promotion:
        sym = chess.piece_symbol(m.promotion)
        sym = sym.upper() if pc.isupper() else sym
    else:
        sym = pc
    if c_to != "?" and c_to != sym:
        return True
    if obs[fr] not in ("?", "-"):
        return True
    if pc in "Pp" and (fr & 7) != (to & 7) and pl[to] == _EMPTY:
        if obs[to - 8 if pc.isupper() else to + 8] in own:
            return True
    return False


def _rows(keys) -> np.ndarray:
    keys = list(keys)
    if not keys:
        return np.zeros((0, REC), dtype=np.uint8)
    return np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(-1, REC)


# ---------------------------------------------------------------------------

class Belief:
    def __init__(self, color: chess.Color, cap: int | None = 5000, seed: int = 0):
        self.color = color
        self.cap = cap
        self.rng = random.Random(seed)
        self.turn = chess.WHITE
        self.arr = _rows([board_key(chess.Board())])
        self.overflowed = False          # latched once the set is ever truncated
        self.repaired = 0                # times an emptied set was repaired instead
        self._consistent_with: str | None = None   # obs the array is already filtered by

    @property
    def size(self) -> int:
        return len(self.arr)

    @property
    def keys(self) -> set[Key]:
        return {r.tobytes() for r in self.arr}

    def set_keys(self, keys, turn: chess.Color) -> None:
        self.arr = _rows(sorted(set(keys)))
        self.turn = turn
        self._consistent_with = None

    def contains(self, fen: str) -> bool:
        b = chess.Board(fen)
        if b.turn != self.turn or not len(self.arr):
            return False
        k = np.frombuffer(board_key(b), dtype=np.uint8)
        return bool((self.arr == k).all(axis=1).any())

    # -- updates ------------------------------------------------------------

    def update_own_move(self, move: chess.Move) -> None:
        """Apply our (referee-accepted) move to every board. Everything it
        touches is visible, hence identical across boards, except the en
        passant right: boards lacking it are refuted and dropped."""
        arr = self.arr
        self.turn = not self.turn
        self._consistent_with = None
        if not len(arr):
            return
        fr, to = move.from_square, move.to_square
        pc = chr(arr[0, fr])
        captured = chr(arr[0, to])
        white = pc.isupper()
        new = arr.copy()
        if pc in "Pp" and (fr & 7) != (to & 7) and captured == "-":
            new = new[new[:, 65] == to]
            new[:, to - 8 if white else to + 8] = _EMPTY
        if pc in "Kk" and abs((fr & 7) - (to & 7)) > 1:
            if to > fr:
                rf, rt = fr + 3, fr + 1
            else:
                rf, rt = fr - 4, fr - 1
            new[:, rt] = new[:, rf]
            new[:, rf] = _EMPTY
        if move.promotion:
            sym = chess.piece_symbol(move.promotion)
            new[:, to] = ord(sym.upper() if white else sym)
        else:
            new[:, to] = ord(pc)
        new[:, fr] = _EMPTY
        mask = 15
        if pc in "Kk":
            mask &= ~3 if white else ~12
        if captured == "K":
            mask &= ~3
        if captured == "k":
            mask &= ~12
        mask &= ~_CORNER_BIT.get(fr, 0)
        mask &= ~_CORNER_BIT.get(to, 0)
        new[:, 64] &= mask
        new[:, 65] = EP_NONE
        if pc in "Pp" and abs(to - fr) == 16:
            opp = ord("p" if white else "P")
            f = to & 7
            adj = np.zeros(len(new), dtype=bool)
            if f > 0:
                adj |= new[:, to - 1] == opp
            if f < 7:
                adj |= new[:, to + 1] == opp
            new[adj, 65] = (fr + to) // 2
        self.arr = new

    def expand_opponent(self, obs: str | None = None, fast: bool | None = None) -> None:
        """Branch every board by every opponent pseudo-legal move. With `obs`
        (our observation after their move) children inconsistent with it are
        dropped — cheap early rejection on the move's squares, then the full
        per-square check. `fast=None` uses the compiled core when available."""
        mover = self.turn
        use_fast = _fast.available if fast is None else fast
        obs_b = obs.encode() if obs is not None else None
        self._consistent_with = None
        if use_fast and len(self.arr):
            # the cap is applied inside the core as seeded reservoir sampling,
            # so a huge child set is never materialised in Python
            limit = self.cap or 0
            seed = self.rng.getrandbits(64) if limit else 0
            out, total = _fast.expand(self.arr.tobytes(), len(self.arr),
                                      mover == chess.WHITE, obs_b, limit, seed)
            children = np.frombuffer(out, dtype=np.uint8).reshape(-1, REC)
            if limit and total > limit:
                self.overflowed = True
            if obs is not None:
                if not len(children):
                    children = self._repair(self.arr, obs)
                self._consistent_with = obs
            self.arr = children
        else:
            own = rules.own_symbols(self.color)
            children: set[Key] = set()
            for row in self.arr:
                k = row.tobytes()
                b = board_from_key(k, mover)
                for m in rules.pseudo_legal_moves(b):
                    if obs is not None and _early_reject(k, m, obs, own):
                        continue
                    ck = child_key(k, m)
                    if obs is not None and not key_consistent(ck, obs, self.color):
                        continue
                    children.add(ck)
            if obs is not None and not children and len(self.arr):
                self.arr = self._repair(self.arr, obs)
                self._consistent_with = obs
            else:
                self.arr = _rows(sorted(children))
        self.turn = not mover

    def expand_opponent_reference(self) -> None:
        """Push/pop reference expansion (no pruning); used by equivalence tests."""
        mover = self.turn
        children: set[Key] = set()
        for row in self.arr:
            b = board_from_key(row.tobytes(), mover)
            for m in rules.pseudo_legal_moves(b):
                b.push(m)
                children.add(board_key(b))
                b.pop()
        self.arr = _rows(sorted(children))
        self.turn = not mover

    def _consistent_mask(self, obs: str) -> np.ndarray:
        o = np.frombuffer(obs.encode(), dtype=np.uint8)
        vis = o != ord("?")
        pl = self.arr[:, :64]
        ok = (pl[:, vis] == o[vis]).all(axis=1)
        if not vis.all():
            ok &= ~np.isin(pl[:, ~vis], _OWN[self.color]).any(axis=1)
        return ok

    def filter(self, obs: str) -> None:
        """Drop boards inconsistent with obs, then enforce the cap. If that
        would drop every board (the truth was lost to the cap), repair the
        boards instead of emptying the set."""
        if len(self.arr) and obs != self._consistent_with:
            mask = self._consistent_mask(obs)
            self.arr = self.arr[mask] if mask.any() else self._repair(self.arr, obs)
        self._consistent_with = None
        self._truncate()

    _CASTLE_REQ = ((1, chess.E1, "K", chess.H1, "R"), (2, chess.E1, "K", chess.A1, "R"),
                   (4, chess.E8, "k", chess.H8, "r"), (8, chess.E8, "k", chess.A8, "r"))

    def _repair(self, rows: np.ndarray, obs: str) -> np.ndarray:
        """Force rows to agree with obs: visible squares take the observed
        content, our pieces vanish from fogged squares, a now-visible enemy
        king displaces hidden copies, castling bits without their king/rook
        are cleared, ep is dropped. Consistent by construction; hidden
        material may be off, which is the price of having lost the truth."""
        o = np.frombuffer(obs.encode(), dtype=np.uint8)
        vis = o != ord("?")
        new = rows.copy()
        pl = new[:, :64]
        pl[~vis[None, :] & np.isin(pl, _OWN[self.color])] = _EMPTY
        ek = ord("k" if self.color == chess.WHITE else "K")
        if (o == ek).any():
            pl[~vis[None, :] & (pl == ek)] = _EMPTY
        pl[:, vis] = o[vis]
        # a visible enemy piece may duplicate a hidden copy: trim hidden
        # enemy material back to legal counts (8 pawns, 16 pieces), pawns first
        enemy = _OWN[not self.color]
        e_pawn = enemy[0]
        fog_cols = np.flatnonzero(~vis)
        pawns = (pl == e_pawn).sum(axis=1)
        pieces = np.isin(pl, enemy).sum(axis=1)
        for r in np.flatnonzero((pawns > 8) | (pieces > 16)):
            row = pl[r]
            hidden = [s for s in fog_cols if row[s] in enemy]
            hidden.sort(key=lambda s: (row[s] != e_pawn, s))   # pawns, then others
            excess_p, excess_t = int(pawns[r]) - 8, int(pieces[r]) - 16
            for s in hidden:
                if excess_p <= 0 and excess_t <= 0:
                    break
                if row[s] == e_pawn and excess_p > 0 or excess_t > 0:
                    if row[s] == e_pawn:
                        excess_p -= 1
                    excess_t -= 1
                    row[s] = _EMPTY
        for bit, ksq, ksym, rsq, rsym in self._CASTLE_REQ:
            bad = (pl[:, ksq] != ord(ksym)) | (pl[:, rsq] != ord(rsym))
            new[bad, 64] &= 255 - bit
        new[:, 65] = EP_NONE
        self.repaired += 1
        return np.unique(new, axis=0)

    def _legal_mask(self, move: chess.Move) -> np.ndarray:
        """Per-board pseudo-legality of one of OUR candidate moves. Only
        blockable paths, pawn-push destinations, the castling rook path and
        the en passant right can differ between consistent boards."""
        arr = self.arr
        n = len(arr)
        fr, to = move.from_square, move.to_square
        pc = chr(arr[0, fr])
        pl = arr[:, :64]
        if pc in "Kk" and abs((fr & 7) - (to & 7)) > 1:
            home = 0 if pc == "K" else 56
            sqs = [home + 5, home + 6] if to > fr else [home + 1, home + 2, home + 3]
            return (pl[:, sqs] == _EMPTY).all(axis=1)
        if pc in "Pp" and (fr & 7) != (to & 7):
            if arr[0, to] == _EMPTY:                 # ep capture attempt
                return arr[:, 65] == to
            return np.ones(n, dtype=bool)
        between = list(chess.SquareSet.between(fr, to))
        ok = (pl[:, between] == _EMPTY).all(axis=1) if between else np.ones(n, dtype=bool)
        dest = pl[:, to]
        if pc in "Pp":
            ok &= dest == _EMPTY
        else:
            enemy = _OWN[not self.color]
            ok &= (dest == _EMPTY) | np.isin(dest, enemy)
        return ok

    def refute_move(self, move: chess.Move) -> None:
        """The referee rejected `move` as illegal on the true board: keep only
        boards on which it is not pseudo-legal (never empty the belief)."""
        if not len(self.arr):
            return
        keep = ~self._legal_mask(move)
        if keep.any():
            self.arr = self.arr[keep]

    def _truncate(self) -> None:
        n = len(self.arr)
        if self.cap is not None and n > self.cap:
            idx = sorted(self.rng.sample(range(n), self.cap))
            self.arr = self.arr[idx]
            self.overflowed = True

    # -- sampling -----------------------------------------------------------

    def sample(self, k: int, rng: random.Random, weight_fn=None) -> list[chess.Board]:
        """k boards; uniform without replacement (all of them if size <= k, in
        which case rng is not consumed). With weight_fn: weighted, with
        replacement."""
        n = len(self.arr)
        if weight_fn is not None:
            boards = [board_from_key(r.tobytes(), self.turn) for r in self.arr]
            w = [weight_fn(b) for b in boards]
            idx = rng.choices(range(n), weights=w, k=k)
            return [boards[i] for i in idx]
        idx = range(n) if n <= k else rng.sample(range(n), k)
        return [board_from_key(self.arr[i].tobytes(), self.turn) for i in idx]
