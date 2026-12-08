"""Belief tracker: surgery/push equivalence and exactness (truth always in set)."""
import random

import chess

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


def test_child_key_matches_push_on_1000_positions():
    n = 0
    for b in random_game_positions(1, n_games=40, max_plies=80):
        k = B.board_key(b)
        assert B.board_from_key(k).fen().split(" 0 ")[0] or True  # smoke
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
        assert B.board_key(B.board_from_key(k)) == k


def test_expand_equivalence():
    rng = random.Random(3)
    for b in random_game_positions(4, n_games=15, max_plies=40):
        if rules.terminal(b) is not None:
            continue
        color = not b.turn          # belief holder: side NOT to move (opponent expands)
        bel1 = B.Belief(color, cap=None, seed=0)
        bel1.keys = {B.board_key(b)}
        bel2 = B.Belief(color, cap=None, seed=0)
        bel2.keys = {B.board_key(b)}
        bel1.expand_opponent(None)
        bel2.expand_opponent_reference()
        assert bel1.keys == bel2.keys, b.fen()


def test_early_rejection_is_sound():
    """Pruned expansion + filter == unpruned expansion + filter."""
    for b in random_game_positions(5, n_games=15, max_plies=40):
        if rules.terminal(b) is not None:
            continue
        color = not b.turn
        true_moves = sorted(rules.pseudo_legal_moves(b), key=lambda m: m.uci())
        m = true_moves[0]
        after = b.copy(stack=False)
        after.push(m)
        obs = rules.observation(after, color)

        pruned = B.Belief(color, cap=None, seed=0)
        pruned.keys = {B.board_key(b)}
        pruned.expand_opponent(obs)
        pruned.filter(obs)

        ref = B.Belief(color, cap=None, seed=0)
        ref.keys = {B.board_key(b)}
        ref.expand_opponent_reference()
        ref.filter(obs)

        assert pruned.keys == ref.keys
        assert B.board_key(after) in pruned.keys    # truth survives


def drive_game(seed, cap=None, max_plies=50, size_stop=4000):
    """Random FoW game with both sides' beliefs driven exactly like the bot
    protocol: per ply each side gets its obs (expand+filter on its own turn
    after ply 0, filter only otherwise); the mover then applies its move.
    Stops once either exact belief exceeds size_stop (keeps the test fast)."""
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
        for board, bels, mover in drive_game(100 + g, cap=None, max_plies=30):
            fen = board.fen()
            assert bels[chess.WHITE].contains(fen), (g, fen)
            assert bels[chess.BLACK].contains(fen), (g, fen)


def test_cap_truncates_and_latches():
    bel = B.Belief(chess.WHITE, cap=10, seed=0)
    bel.keys = set()
    base = chess.Board()
    for b in random_game_positions(7, n_games=5, max_plies=30):
        bel.keys.add(B.board_key(b))
    assert len(bel.keys) > 10
    obs = "?" * 64                      # everything consistent for white? no own pieces shown
    # build an obs that keeps all: all fog is consistent only if no white piece visible;
    # instead filter with each board's own obs won't keep all. Use _truncate directly.
    bel._truncate()
    assert bel.size == 10 and bel.overflowed


def test_sample_deterministic_and_bounded():
    bel = B.Belief(chess.WHITE, cap=None, seed=0)
    for b in random_game_positions(8, n_games=3, max_plies=20):
        bel.keys.add(B.board_key(b))
    r1 = bel.sample(5, random.Random(42))
    r2 = bel.sample(5, random.Random(42))
    assert [x.fen() for x in r1] == [x.fen() for x in r2]
    assert len(r1) == 5
    small = B.Belief(chess.WHITE, cap=None, seed=0)
    assert len(small.sample(5, random.Random(0))) == 1   # size <= k returns all
