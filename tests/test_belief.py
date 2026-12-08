"""Belief tracker: surgery/push equivalence, compiled core vs Python
reference, vectorised filter/update vs per-key reference, exactness (truth
always in the set)."""
import random

import chess
import numpy as np
import pytest

from fow import _fast
from fow import belief as B
from fow import rules


def random_game_positions(seed, n_games=30, max_plies=60):
    rng = random.Random(seed)
    for _ in range(n_games):
        b = chess.Board()
        for _ in range(rng.randrange(5, max_plies)):
            if rules.terminal(b) is not None:
                break
            moves = sorted(rules.pseudo_legal_moves(b), key=lambda m: m.uci())
            b.push(rng.choice(moves))
            yield b


def test_child_key_matches_push_on_many_positions():
    n = 0
    for b in random_game_positions(1, n_games=40, max_plies=80):
        k = B.board_key(b)
        for m in rules.pseudo_legal_moves(b):
            b2 = b.copy(stack=False)
            b2.push(m)
            assert B.child_key(k, m) == B.board_key(b2), (b.fen(), m.uci())
            n += 1
        if n > 25000:
            break
    assert n >= 1000


def test_board_key_round_trip():
    for b in random_game_positions(2, n_games=10):
        k = B.board_key(b)
        assert B.board_key(B.board_from_key(k, b.turn)) == k
        assert B.key_to_fen(k, b.turn).split(" ")[:4] == b.fen(en_passant="xfen").split(" ")[:4]


def _single(b, color):
    bel = B.Belief(color, cap=None, seed=0)
    bel.set_keys([B.board_key(b)], b.turn)
    return bel


@pytest.mark.skipif(not _fast.available, reason="compiled core not built")
def test_compiled_core_matches_reference_on_1000_positions():
    """The brief's requirement for a compiled belief tracker: equivalence
    with the Python reference on >= 1,000 random positions, pruned and not."""
    n = 0
    for b in random_game_positions(4, n_games=60, max_plies=70):
        if rules.terminal(b) is not None:
            continue
        color = not b.turn
        ref = _single(b, color)
        ref.expand_opponent_reference()
        fast = _single(b, color)
        fast.expand_opponent(None, fast=True)
        assert fast.keys == ref.keys, b.fen()
        # pruned against the observation after a real move
        m = sorted(rules.pseudo_legal_moves(b), key=lambda x: x.uci())[n % 3]
        after = b.copy(stack=False)
        after.push(m)
        obs = rules.observation(after, color)
        ref.filter(obs)
        fast2 = _single(b, color)
        fast2.expand_opponent(obs, fast=True)
        assert fast2.keys == ref.keys, (b.fen(), m.uci())
        assert B.board_key(after) in fast2.keys
        n += 1
    assert n >= 1000


def test_python_path_matches_reference():
    for b in random_game_positions(5, n_games=12, max_plies=40):
        if rules.terminal(b) is not None:
            continue
        color = not b.turn
        m = sorted(rules.pseudo_legal_moves(b), key=lambda x: x.uci())[0]
        after = b.copy(stack=False)
        after.push(m)
        obs = rules.observation(after, color)
        ref = _single(b, color)
        ref.expand_opponent_reference()
        ref.filter(obs)
        py = _single(b, color)
        py.expand_opponent(obs, fast=False)
        assert py.keys == ref.keys
        assert B.board_key(after) in py.keys


def test_vectorised_filter_matches_key_consistent():
    rng = random.Random(9)
    keys = [B.board_key(b) for b in random_game_positions(6, n_games=20, max_plies=30)]
    for color in (chess.WHITE, chess.BLACK):
        bel = B.Belief(color, cap=None, seed=0)
        bel.set_keys(keys, chess.WHITE)
        truth = rng.choice(list(bel.keys))
        obs = rules.observation(B.board_from_key(truth, chess.WHITE), color)
        mask = bel._consistent_mask(obs)
        expect = np.array([B.key_consistent(r.tobytes(), obs, color) for r in bel.arr])
        assert (mask == expect).all()
        assert expect.any()


def test_vectorised_own_move_matches_child_key():
    for b in random_game_positions(7, n_games=15, max_plies=40):
        if rules.terminal(b) is not None:
            continue
        color = b.turn
        bel = _single(b, color)
        bel.expand_opponent_reference()           # a few dozen boards, them to move
        bel.turn = color                          # pretend they are ours to move
        # real consistent boards agree on all our pieces and on the (visible)
        # destination; keep only rows that do, relative to row 0
        arr = bel.arr
        own = np.isin(arr[0, :64], B._OWN[color])
        same = (arr[:, :64][:, own] == arr[0, :64][own]).all(axis=1)
        same &= ~np.isin(arr[:, :64][:, ~own], B._OWN[color]).any(axis=1)
        first = B.board_from_key(arr[0].tobytes(), color)
        m = sorted(rules.pseudo_legal_moves(first), key=lambda x: x.uci())[0]
        same &= arr[:, m.to_square] == arr[0, m.to_square]
        bel.arr = arr[same].copy()
        legal = bel._legal_mask(m)
        expect = {B.child_key(r.tobytes(), m) for r, ok in zip(bel.arr, legal) if ok}
        bel.arr = bel.arr[legal]
        bel.update_own_move(m)
        assert bel.keys == expect
        assert bel.turn == (not color)


def test_legal_mask_matches_rules():
    for b in random_game_positions(8, n_games=25, max_plies=50):
        if rules.terminal(b) is not None:
            continue
        color = b.turn
        bel = B.Belief(color, cap=None, seed=0)
        # siblings: boards consistent with our observation (same visible
        # squares, different hidden content)
        obs = rules.observation(b, color)
        rows = [B.board_key(b)]
        for sib in random_game_positions(80 + b.ply(), n_games=4, max_plies=30):
            if sib.turn == color and rules.is_consistent(sib, obs, color):
                rows.append(B.board_key(sib))
        bel.set_keys(rows, color)
        for m in rules.pseudo_legal_moves(b)[:12]:
            if bel.arr[0, m.from_square] != ord(b.piece_at(m.from_square).symbol()):
                continue
            mask = bel._legal_mask(m)
            for r, ok in zip(bel.arr, mask):
                brd = B.board_from_key(r.tobytes(), color)
                assert bool(ok) == rules.is_pseudo_legal(brd, m), (brd.fen(), m.uci())


def drive_game(seed, cap=None, max_plies=50, size_stop=20000):
    """Random FoW game with both sides' beliefs driven exactly like the bot
    protocol: per ply each side gets its obs (expand+filter on its own turn
    after ply 0, filter only otherwise); the mover then applies its move."""
    rng = random.Random(seed)
    board = chess.Board()
    bels = {chess.WHITE: B.Belief(chess.WHITE, cap=cap, seed=seed),
            chess.BLACK: B.Belief(chess.BLACK, cap=cap, seed=seed)}
    ply = 0
    while ply < max_plies and rules.terminal(board) is None:
        if max(bels[chess.WHITE].size, bels[chess.BLACK].size) > size_stop:
            return
        mover = board.turn
        for color in (chess.WHITE, chess.BLACK):
            obs = rules.observation(board, color)
            if color == mover:
                if ply > 0:
                    bels[color].expand_opponent(obs)
                bels[color].filter(obs)
            else:
                bels[color].filter(obs)
        yield board, bels, mover
        moves = sorted(rules.pseudo_legal_moves(board), key=lambda m: m.uci())
        mv = rng.choice(moves)
        bels[mover].update_own_move(mv)
        board.push(mv)
        ply += 1


def test_truth_always_in_exact_belief():
    for g in range(4):
        for board, bels, mover in drive_game(100 + g, cap=None, max_plies=40):
            fen = board.fen()
            assert bels[chess.WHITE].contains(fen), (g, fen)
            assert bels[chess.BLACK].contains(fen), (g, fen)


def test_refute_move_keeps_only_blocked_boards():
    # white pawn e2; is e3 occupied? boards disagree on the fogged e3 square
    base = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    blocked = chess.Board("4k3/8/8/8/8/4n3/4P3/4K3 w - - 0 1")
    bel = B.Belief(chess.WHITE, cap=None, seed=0)
    bel.set_keys([B.board_key(base), B.board_key(blocked)], chess.WHITE)
    bel.refute_move(chess.Move.from_uci("e2e3"))
    assert bel.keys == {B.board_key(blocked)}


def test_filter_repairs_instead_of_emptying():
    # open h-file: white's rook sees h8 empty, but the only board in the
    # belief still has black's rook (and castling right) there
    truth = chess.Board("rnbqkbr1/ppppppp1/8/8/8/8/PPPPPPP1/RNBQKBNR w KQq - 0 1")
    wrong = chess.Board("rnbqkbnr/ppppppp1/8/8/8/8/PPPPPPP1/RNBQKBNR w KQkq - 0 1")
    bel = B.Belief(chess.WHITE, cap=None, seed=0)
    bel.set_keys([B.board_key(wrong)], chess.WHITE)
    obs = rules.observation(truth, chess.WHITE)
    assert obs[chess.H8] == "-" and obs[chess.G8] == "?"
    bel.filter(obs)
    assert bel.size == 1 and bel.repaired == 1
    row = bel.arr[0].tobytes()
    assert B.key_consistent(row, obs, chess.WHITE)
    assert row[chess.H8] == ord("-")
    assert row[64] & 4 == 0                 # black's kingside right gone with the rook
    assert row[64] & 8 and row[64] & 3      # queenside (hidden) and white's rights kept
    # a consistent set is left alone
    ok = B.Belief(chess.WHITE, cap=None, seed=0)
    ok.set_keys([B.board_key(truth)], chess.WHITE)
    ok.filter(obs)
    assert ok.size == 1 and ok.repaired == 0


def test_repair_trims_duplicated_enemy_material():
    # black (us) believes white's pawns are still at home; truth has them
    # advanced where black sees them -> naive overwrite would give 11 pawns
    truth = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    for u in ("e2e4", "e7e5", "d2d4", "e5d4", "c2c3"):
        truth.push_uci(u)                                    # black to move
    wrong = chess.Board("rnbqkbnr/pppp1ppp/8/8/3p4/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    bel = B.Belief(chess.BLACK, cap=None, seed=0)
    bel.set_keys([B.board_key(wrong)], chess.BLACK)
    obs = rules.observation(truth, chess.BLACK)
    bel.filter(obs)
    assert bel.repaired == 1
    for r in bel.arr:
        pl = r[:64]
        assert (pl == ord("P")).sum() <= 8
        assert np.isin(pl, B._OWN[chess.WHITE]).sum() <= 16
        assert B.key_consistent(r.tobytes(), obs, chess.BLACK)


def test_safe_moves_are_true_legal():
    for b in random_game_positions(11, n_games=25, max_plies=50):
        if rules.terminal(b) is not None:
            continue
        color = b.turn
        obs = rules.observation(b, color)
        V = chess.Board(None)
        for s in range(64):
            if obs[s] not in ("-", "?"):
                V.set_piece_at(s, chess.Piece.from_symbol(obs[s]))
        V.turn = color
        V.castling_rights = b.clean_castling_rights()
        legal = set(rules.pseudo_legal_moves(b))
        for m in rules.pseudo_legal_moves(V):
            if rules.is_safe_move(V, m, obs):
                assert m in legal, (b.fen(), m.uci())


def test_cap_truncates_and_latches():
    bel = B.Belief(chess.WHITE, cap=10, seed=0)
    bel.set_keys([B.board_key(b) for b in random_game_positions(7, n_games=5, max_plies=30)],
                 chess.WHITE)
    assert bel.size > 10
    bel._truncate()
    assert bel.size == 10 and bel.overflowed


def test_sample_deterministic_and_bounded():
    bel = B.Belief(chess.WHITE, cap=None, seed=0)
    bel.set_keys([B.board_key(b) for b in random_game_positions(8, n_games=3, max_plies=20)],
                 chess.WHITE)
    r1 = bel.sample(5, random.Random(42))
    r2 = bel.sample(5, random.Random(42))
    assert [x.fen() for x in r1] == [x.fen() for x in r2]
    assert len(r1) == 5
    small = B.Belief(chess.WHITE, cap=None, seed=0)
    assert len(small.sample(5, random.Random(0))) == 1   # size <= k returns all
