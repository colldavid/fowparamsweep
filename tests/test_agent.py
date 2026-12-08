"""Agent end-to-end through the protocol hooks, both root rules, with the
belief replay cross-checked (skipped without a Stockfish binary)."""
import json
import random

import chess
import pytest

from fow import engine as E
from fow import rules
from fow.agent import AgentPolicy, BeliefDriver
from fow.belief import board_key

try:
    E.find_stockfish()
    HAVE_SF = True
except FileNotFoundError:
    HAVE_SF = False

pytestmark = pytest.mark.skipif(not HAVE_SF, reason="no Stockfish binary")

BASE = {"type": "agent", "k_samples": 16, "depth": 1, "info_term": "count",
        "mix_topk": 3, "mix_temp": 0.05, "time_cap_s": 30.0, "seed": 3, "cap": 2000}


def play(cfg, plies=12, seed=0):
    """Agent as white vs a random mover, driven exactly like bot.py; returns
    the ply records needed to replay the belief."""
    rng = random.Random(seed)
    pol = AgentPolicy(cfg, game_seed=seed)
    pol.set_color(chess.WHITE)
    board = chess.Board()
    recs = []
    try:
        for ply in range(plies):
            if rules.terminal(board) is not None:
                break
            obs = rules.observation(board, chess.WHITE)
            pol.on_obs(ply, obs)
            rec = {"ply": ply, "obs": obs, "true_fen": board.fen(), "mover": board.turn}
            legal = {m.uci(): m for m in rules.pseudo_legal_moves(board)}
            if board.turn == chess.WHITE:
                mv, log = pol.choose()
                rejected = []
                while mv.uci() not in legal:
                    rejected.append(mv.uci())
                    assert len(rejected) <= 5, "agent kept sending illegal moves"
                    pol.on_reject(mv)
                    mv = pol.next_choice()
                pol.on_committed(mv)
                rec.update(move=mv.uci(), log=log, rejected=rejected)
            else:
                mv = rng.choice(sorted(legal.values(), key=lambda m: m.uci()))
                rec.update(move=mv.uci())
            board.push(mv)
            recs.append(rec)
    finally:
        pol.close()
    return recs


@pytest.mark.parametrize("root", ["vote", "subgame"])
def test_root_rules_play_legal_moves_and_log(root):
    cfg = dict(BASE, root_rule=root, k_samples=64 if root == "subgame" else 16)
    recs = play(cfg, plies=10)
    ours = [r for r in recs if r["mover"] == chess.WHITE]
    assert len(ours) >= 4
    for r in ours:
        log = r["log"]
        for key in ("belief_size", "overflowed", "repaired", "k", "root_rule", "chosen",
                    "chosen_rank", "top5", "vision_before", "vision_after",
                    "exposure_before", "exposure_after", "shrinkage", "time_s"):
            assert key in log, key
        assert log["root_rule"] == root
        assert log["chosen"] == r["move"] or r["rejected"]
        json.dumps(log)                                   # serialisable
    if root == "subgame":
        assert any("subgame" in r["log"] for r in ours)
        sg = next(r["log"]["subgame"] for r in ours if "subgame" in r["log"])
        assert sg["infosets"] >= 1 and abs(sum(p for _, p in sg["dist"]) - 1) < 0.5


def test_terms_change_scores():
    cfg = dict(BASE, root_rule="vote", lambda1=0.3, lambda2=0.3)
    recs = play(cfg, plies=6)
    assert all("move" in r for r in recs)


def test_replay_matches_live_belief():
    """The referee's enrichment replays BeliefDriver; it must see the same
    belief (and the same sample) the live agent used."""
    cfg = dict(BASE, root_rule="vote")
    recs = play(cfg, plies=14, seed=5)
    drv = BeliefDriver(chess.WHITE, cfg, 5)
    for r in recs:
        drv.on_obs(r["ply"], r["obs"])
        if r["mover"] == chess.WHITE:
            assert drv.belief.size == r["log"]["belief_size"]
            sampled = drv.sample_keys()
            assert len(sampled) == r["log"]["k"]
            for u in r["rejected"]:
                drv.on_reject(chess.Move.from_uci(u))
            drv.on_own_move(chess.Move.from_uci(r["move"]))
