"""Engine scoring rules (skipped without a Stockfish binary)."""
import chess
import pytest

from fow import engine as E

try:
    E.find_stockfish()
    HAVE_SF = True
except FileNotFoundError:
    HAVE_SF = False

pytestmark = pytest.mark.skipif(not HAVE_SF, reason="no Stockfish binary")


@pytest.fixture(scope="module")
def eng():
    e = E.Engine()
    yield e
    e.close()


def test_king_capture_is_plus_one(eng):
    b = chess.Board("4k3/8/8/8/8/8/8/4RK2 w - - 0 1")
    b.set_piece_at(chess.E8, chess.Piece.from_symbol("k"))
    assert eng.score_move(b, chess.Move.from_uci("e1e8"), 1) == 1.0


def test_hanging_king_is_minus_one(eng):
    # white king walks next to the black rook's file: a clairvoyant opponent takes it
    b = chess.Board("4k3/8/8/8/8/8/r7/3K4 w - - 0 1")
    assert eng.score_move(b, chess.Move.from_uci("d1d2"), 1) == -1.0     # into the rook's rank
    assert -1.0 < eng.score_move(b, chess.Move.from_uci("d1e1"), 1) < 1.0


def test_sign_and_range(eng):
    # white is a queen up: any quiet white move should score clearly positive
    b = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    s = eng.score_move(b, chess.Move.from_uci("d1d4"), 1)
    assert 0.3 < s < 1.0
    # and the mirror from black's side is clearly negative
    b2 = chess.Board("4k3/8/8/8/8/8/8/3QK3 b - - 0 1")
    s2 = eng.score_move(b2, chess.Move.from_uci("e8f8"), 1)
    assert -1.0 < s2 < -0.3


def test_cache_within_decision(eng):
    b = chess.Board()
    eng.new_decision()
    m = chess.Move.from_uci("e2e4")
    v1 = eng.score_move(b, m, 1)
    assert len(eng.cache) == 1
    assert eng.score_move(b, m, 1) == v1
    eng.new_decision()
    assert len(eng.cache) == 0


def test_multipv_refused_when_king_attacked(eng):
    b = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")     # white in check
    assert eng.top_moves(b, 1, 3) is None
    b = chess.Board()
    top = eng.top_moves(b, 1, 3)
    assert top is not None and 1 <= len(top) <= 3
    assert all(m in b.legal_moves for m in top)


def test_mated_side_scores_as_lost(eng):
    # after Qxf7# black has no legal moves: the mover (white) gets +1-ish
    b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    assert eng.score_move(b, chess.Move.from_uci("h5f7"), 1) > 0.99


def test_unsupported_positions_never_reach_stockfish(eng):
    # 9 white pawns (a repaired belief can produce this): Stockfish 19 would
    # exit with "Unsupported position"; we must score it as lost and survive
    b = chess.Board("4k3/8/8/8/8/P7/PPPPPPPP/4K3 b - - 0 1")
    deaths = eng.deaths
    assert eng.score_move(b, chess.Move.from_uci("e8e7"), 1) == -1.0
    assert eng.unsupported >= 1 and eng.deaths == deaths
    # the naive bot's fog board: side not to move in check
    b = chess.Board("4k3/8/8/7Q/8/8/8/4K3 w - - 0 1")     # Qh5 attacks e8 with white to move
    assert E.unsupported(b)
    assert eng.play(b, 2) is None and eng.deaths == deaths
    assert eng.top_moves(b, 1, 3) is None
    # a normal position still works afterwards
    assert -1 < eng.score_move(chess.Board(), chess.Move.from_uci("e2e4"), 1) < 1


def test_fen_matches_python_chess(eng):
    b = chess.Board()
    b.push_uci("e2e4"); b.push_uci("d7d5")
    assert E.Engine.fen(b).split(" ")[:4] == b.fen().split(" ")[:4]
    assert eng.deaths == 0
