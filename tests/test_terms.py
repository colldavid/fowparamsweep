"""Milestone 5: potential form, exposure, shrinkage."""
import chess

from fow import rules, terms
from fow.belief import Belief


def test_potential_form_zero_when_nothing_changes():
    # White Ka1, Rh1 vs black Kh8. Rh1-g1 moves the rook's 13 squares from the
    # h-file/first rank to the g-file/first rank: same count, and black (who
    # sees only g7, g8, h7) sees no white piece before or after.
    b = chess.Board("7k/8/8/8/8/8/8/K6R w - - 0 1")
    m = chess.Move.from_uci("h1g1")
    a = b.copy()
    a.push(m)
    assert terms.vision_count(a, chess.WHITE) - terms.vision_count(b, chess.WHITE) == 0.0
    assert terms.exposure(a, chess.WHITE) - terms.exposure(b, chess.WHITE) == 0.0
    assert terms.vision_count(b, chess.WHITE) == 17 / 64


def test_potential_form_credits_change_not_level():
    # same level of vision, different change: moving toward the centre
    b = chess.Board("7k/8/8/8/8/8/8/K6R w - - 0 1")
    before = terms.vision_count(b, chess.WHITE)
    a = b.copy()
    a.push(chess.Move.from_uci("h1h4"))
    assert terms.vision_count(a, chess.WHITE) - before > 0


def test_exposure_hidden_queen_is_zero():
    assert terms.exposure(chess.Board(), chess.WHITE) == 0.0       # nothing seen at start
    hidden = chess.Board("4k3/8/8/3p4/8/8/8/Q3K3 b - - 0 1")
    assert terms.exposure(hidden, chess.WHITE) == 0.0
    seen = chess.Board("4k3/8/8/3p4/4Q3/8/8/4K3 b - - 0 1")        # pawn d5 attacks e4
    assert abs(terms.exposure(seen, chess.WHITE) - 9 / (9 + 12)) < 1e-12
    assert abs(terms.exposure(seen, chess.WHITE, king_value=0) - 1.0) < 1e-12


def test_exposure_uses_opponent_visibility_not_ours():
    # white queen e4 sees black king; black sees nothing of white (pawn on d6 only pushes)
    b = chess.Board("4k3/8/3p4/8/4Q3/8/8/4K3 w - - 0 1")
    assert terms.exposure(b, chess.WHITE) == 0.0
    assert terms.vision_count(b, chess.WHITE) > 0.2


def _sampled_boards():
    """A realistic sample: white's belief after 1.e4 (unknown black reply)."""
    bel = Belief(chess.WHITE, cap=None, seed=0)
    bel.update_own_move(chess.Move.from_uci("e2e4"))
    bel.expand_opponent()
    start = chess.Board()
    start.push_uci("e2e4")
    start.push_uci("e7e5")
    bel.filter(rules.observation(start, chess.WHITE))
    return bel.sample(64, __import__("random").Random(0))


def test_shrinkage_bounds_and_zero_on_identical_observations():
    same = [chess.Board() for _ in range(5)]
    assert terms.shrinkage(chess.Move.from_uci("e2e4"), same, chess.WHITE) == 0.0
    assert terms.shrinkage(chess.Move.from_uci("e2e4"), same, chess.WHITE, entropy=True) == 0.0
    boards = _sampled_boards()
    assert len(boards) > 1
    for uci in ("d2d4", "g1f3", "f1c4", "a2a3"):
        m = chess.Move.from_uci(uci)
        q = terms.shrinkage(m, boards, chess.WHITE)
        h = terms.shrinkage(m, boards, chess.WHITE, entropy=True)
        assert 0.0 <= q <= 1.0 and 0.0 <= h <= 1.0
    # a developing move that looks into the enemy camp disambiguates more than a2a3
    assert terms.shrinkage(chess.Move.from_uci("f1c4"), boards, chess.WHITE) > \
        terms.shrinkage(chess.Move.from_uci("a2a3"), boards, chess.WHITE)
    assert terms.shrinkage(chess.Move.from_uci("e2e4"), [], chess.WHITE) == 0.0
