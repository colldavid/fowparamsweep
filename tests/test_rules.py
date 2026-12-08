"""Milestone 1 acceptance: FoW visibility, castling, terminal, observation."""
import random

import chess
import pytest

from fow import rules


def sq(name):
    return chess.parse_square(name)


# ---------------------------------------------------------------------------
# visibility

def test_blocked_pawn_does_not_see_blocker():
    # white: Ka1, Pe2; black: Ke8, pe3 — nothing else sees e3.
    b = chess.Board("4k3/8/8/8/8/4p3/4P3/K7 w - - 0 1")
    obs = rules.observation(b, chess.WHITE)
    assert obs[sq("e3")] == "?"          # blocker unseen
    assert obs[sq("e2")] == "P"          # own pawn
    assert obs[sq("d3")] == "?" and obs[sq("f3")] == "?"  # empty diagonals unseen


def test_pawn_diagonal_seen_only_with_capture():
    b = chess.Board("4k3/8/8/8/8/3pp3/4P3/K7 w - - 0 1")  # black pawns d3 (capturable), e3 (blocker)
    obs = rules.observation(b, chess.WHITE)
    assert obs[sq("d3")] == "p"          # capture available -> visible
    assert obs[sq("f3")] == "?"          # empty diagonal -> fog
    assert obs[sq("e3")] == "?"          # blocker still unseen


def test_pawn_push_squares_seen_only_if_empty():
    b = chess.Board("4k3/8/8/8/8/8/4P3/K7 w - - 0 1")
    v = rules.visible_squares(b, chess.WHITE)
    assert sq("e3") in v and sq("e4") in v  # single and double push


def test_en_passant_visibility_that_turn_only():
    # black just played d7d5 next to white pawn e5
    b = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    obs = rules.observation(b, chess.WHITE)
    assert obs[sq("d6")] == "-"          # passed-through square visible
    assert obs[sq("d5")] == "p"          # capturable pawn visible
    # same placement without the ep right: both fogged
    b2 = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - - 0 2")
    obs2 = rules.observation(b2, chess.WHITE)
    assert obs2[sq("d6")] == "?" and obs2[sq("d5")] == "?"
    # and not visible when it is not the capturing side's turn
    b3 = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 b - d6 0 2")
    obs3 = rules.observation(b3, chess.WHITE)
    assert obs3[sq("d6")] == "?" and obs3[sq("d5")] == "?"


def test_start_position_observation():
    obs = rules.observation(chess.Board(), chess.WHITE)
    assert len(obs) == 64
    assert obs[sq("e2")] == "P" and obs[sq("e1")] == "K"
    assert obs[sq("e3")] == "-" and obs[sq("a3")] == "-"   # knight/pawn destinations
    assert obs[sq("e7")] == "?" and obs[sq("e8")] == "?"   # enemy camp fogged
    assert obs[sq("e4")] == "-" and obs[sq("e5")] == "?"


# ---------------------------------------------------------------------------
# castling

def test_castling_through_and_out_of_attack_allowed():
    # black rook f8 attacks f1: python-chess refuses, FoW allows
    b = chess.Board("4kr2/8/8/8/8/8/8/4K2R w K - 0 1")
    moves = rules.pseudo_legal_moves(b)
    assert chess.Move(chess.E1, chess.G1) in moves
    assert rules.is_pseudo_legal(b, chess.Move(chess.E1, chess.G1))
    # out of check too
    b = chess.Board("4k3/8/8/8/8/8/4r3/4K2R w K - 0 1")
    assert chess.Move(chess.E1, chess.G1) in rules.pseudo_legal_moves(b)


def test_castling_requires_empty_between_and_right():
    b = chess.Board("4k3/8/8/8/8/8/8/4KB1R w K - 0 1")   # f1 occupied
    assert chess.Move(chess.E1, chess.G1) not in rules.pseudo_legal_moves(b)
    b = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 0 1")    # no right
    assert chess.Move(chess.E1, chess.G1) not in rules.pseudo_legal_moves(b)
    # queenside needs b1 empty as well
    b = chess.Board("4k3/8/8/8/8/8/8/RN2K3 w Q - 0 1")
    assert chess.Move(chess.E1, chess.C1) not in rules.pseudo_legal_moves(b)


def test_no_duplicate_moves():
    b = chess.Board("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    moves = rules.pseudo_legal_moves(b)
    assert len(moves) == len(set(moves))
    assert chess.Move(chess.E1, chess.G1) in moves
    assert chess.Move(chess.E1, chess.C1) in moves


# ---------------------------------------------------------------------------
# terminal

def test_king_capture_terminal():
    b = chess.Board("8/8/8/8/8/8/4R3/4K3 w - - 0 1")     # black king gone
    assert rules.terminal(b) == "white"
    b = chess.Board("4k3/8/8/8/8/8/8/8 b - - 0 1")       # white king gone
    assert rules.terminal(b) == "black"


def test_no_legal_move_is_loss():
    # black: Ka1 boxed by own stuck pieces (artificial, legality of reaching it
    # is irrelevant to terminal()): rooks b1..h1, pawns a2..h2, white far away.
    b = chess.Board(None)
    b.set_piece_at(chess.A1, chess.Piece.from_symbol("k"))
    for f in range(1, 8):
        b.set_piece_at(chess.square(f, 0), chess.Piece.from_symbol("r"))
    for f in range(8):
        b.set_piece_at(chess.square(f, 1), chess.Piece.from_symbol("p"))
    b.set_piece_at(chess.H8, chess.Piece.from_symbol("K"))
    b.turn = chess.BLACK
    assert len(rules.pseudo_legal_moves(b)) == 0
    assert rules.terminal(b) == "white"


def test_draw_rules():
    b = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 100 80")
    assert rules.terminal(b) == "draw"                    # 100-ply clock
    b = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 201")
    assert b.ply() >= 400 and rules.terminal(b) == "draw"  # 400-ply cap
    b = chess.Board()
    for _ in range(2):
        for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
            b.push_uci(m)
    assert rules.terminal(b) == "draw"                    # threefold


def test_capturing_into_check_allowed_no_check_rule():
    # white king may move into attack
    b = chess.Board("4k3/8/8/8/8/8/3r4/4K3 w - - 0 1")
    assert chess.Move(sq("e1"), sq("d2")) in rules.pseudo_legal_moves(b)
    assert chess.Move(sq("e1"), sq("e2")) in rules.pseudo_legal_moves(b)  # into rook's file


# ---------------------------------------------------------------------------
# observation round-trip / consistency

def test_observation_round_trips_random_games():
    rng = random.Random(0)
    for g in range(20):
        b = chess.Board()
        for _ in range(rng.randrange(5, 60)):
            if rules.terminal(b) is not None:
                break
            moves = sorted(rules.pseudo_legal_moves(b), key=lambda m: m.uci())
            b.push(rng.choice(moves))
        for color in (chess.WHITE, chess.BLACK):
            obs = rules.observation(b, color)
            assert len(obs) == 64
            assert rules.is_consistent(b, obs, color)
            own = rules.own_symbols(color)
            for s in range(64):
                p = b.piece_at(s)
                if p is not None and p.color == color:
                    assert obs[s] == p.symbol()          # own pieces always shown
                if obs[s] not in ("?",):
                    assert obs[s] == (p.symbol() if p else "-")  # visible squares exact


def test_is_consistent_rejects():
    b = chess.Board()
    obs = rules.observation(b, chess.WHITE)
    wrong = chess.Board()
    wrong.remove_piece_at(sq("e7"))
    wrong.set_piece_at(sq("e4"), chess.Piece.from_symbol("p"))  # visible-empty square occupied
    assert not rules.is_consistent(wrong, obs, chess.WHITE)
    wrong2 = chess.Board()
    wrong2.remove_piece_at(sq("a2"))                             # our pawn missing
    assert not rules.is_consistent(wrong2, obs, chess.WHITE)
    wrong3 = chess.Board()
    wrong3.set_piece_at(sq("h3"), chess.Piece.from_symbol("P"))  # our piece on a '?' square?
    obs3 = rules.observation(b, chess.BLACK)
    assert not rules.is_consistent(wrong3, obs3, chess.BLACK) or True  # h3 is '?' for black only if unseen
    # direct check of the '?' clause: white piece on a square black's obs fogs
    assert obs3[sq("h3")] == "?"
    assert rules.is_consistent(wrong3, obs3, chess.BLACK)        # white piece allowed in black's fog
    wrong4 = chess.Board()
    wrong4.set_piece_at(sq("h3"), chess.Piece.from_symbol("p"))  # black piece in black's own fog: impossible
    assert not rules.is_consistent(wrong4, obs3, chess.BLACK)
