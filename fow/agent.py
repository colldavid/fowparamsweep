"""Agent(config): vote root and subgame root.

vote: sample k boards from the belief; for each candidate move m (our
pseudo-legal moves on the visible board; a move that is illegal on some
sampled board gets v_b(m) = -1 on that board), compute mean_b v_b(m); play a
move sampled from the top mix_topk by softmax with mix_temp (never
deterministic argmax).

subgame: take our top-8 moves by the vote score. For each (m, b) compute the
opponent's observation after m on b; group the sampled boards by o. Build a
two-player zero-sum matrix game: our actions = the 8 moves; the opponent's
action for each observation group is a reply chosen from the top replies by
Stockfish on a representative board of the group; payoff = mean over boards
in the group of score_move after (m, reply). Solve by regret matching (both
players, average strategy); play our action from the resulting mixed
strategy. Replies depend on what the opponent would see, not on the true
board.
"""
from __future__ import annotations

import math
import random
import time

import chess

from . import rules, terms
from .belief import Belief, board_key
from .engine import Engine

DEFAULTS = dict(k_samples=32, depth=1, root_rule="vote", info_term="count",
                lambda1=0.0, lambda2=0.0, mix_topk=3, mix_temp=0.05,
                time_cap_s=3.0, seed=0, cap=5000, king_value=12)

# subgame root internals (approximation caps; keep under ~1 s at k=128)
SUB_TOP_MOVES = 8
SUB_TOP_REPLIES = 6
SUB_REPS_PER_CELL = 2
SUB_ITERS = 800
SUB_PAYOFF_DEPTH = 1


def _seed_base(cfg_seed, game_seed) -> int:
    return (int(cfg_seed) & 0xFFFFFFFF) * 1000003 + (int(game_seed) & 0xFFFFFFFF)


class BeliefDriver:
    """The exact belief-update call sequence a bot performs. The referee's
    log enrichment replays this class deterministically, so truth_in_belief
    and truth_in_sample are exact, not approximations."""

    def __init__(self, color: chess.Color, cfg: dict, game_seed: int):
        cfg = {**DEFAULTS, **cfg}
        base = _seed_base(cfg["seed"], game_seed)
        self.color = color
        self.k = int(cfg["k_samples"])
        self.belief = Belief(color, cap=cfg["cap"], seed=base * 5 + 3)
        self.rng_sample = random.Random(base * 2 + 1)

    def on_obs(self, ply: int, obs: str) -> None:
        our_turn = (ply % 2 == 0) == (self.color == chess.WHITE)
        if our_turn and ply > 0:
            self.belief.expand_opponent(obs)
        self.belief.filter(obs)

    def sample(self) -> list[chess.Board]:
        return self.belief.sample(self.k, self.rng_sample)

    def sample_keys(self) -> set:
        return {board_key(b) for b in self.sample()}

    def on_own_move(self, move: chess.Move) -> None:
        self.belief.update_own_move(move)

    def on_reject(self, move: chess.Move) -> None:
        self.belief.refute_move(move)


class AgentPolicy:
    def __init__(self, cfg: dict, game_seed: int):
        self.cfg = {**DEFAULTS, **cfg}
        base = _seed_base(self.cfg["seed"], game_seed)
        self.rng_mix = random.Random(base * 3 + 2)
        self.game_seed = game_seed
        self.engine = Engine()
        self.color: chess.Color | None = None
        self.driver: BeliefDriver | None = None
        self.obs: str | None = None
        self._ranked: list[tuple[float, chess.Move]] = []
        self._rejected: set[chess.Move] = set()
        self._boards: list[chess.Board] = []

    # -- protocol hooks -----------------------------------------------------

    def set_color(self, color):
        self.color = color
        self.driver = BeliefDriver(color, self.cfg, self.game_seed)

    def on_obs(self, ply, obs):
        self.obs = obs
        self._rejected.clear()
        self.driver.on_obs(ply, obs)

    def on_forced(self, move):
        self.driver.on_own_move(move)

    def on_committed(self, move):
        self.driver.on_own_move(move)

    def on_reject(self, move):
        self._rejected.add(move)
        self.driver.on_reject(move)
        self._ranked = [(s, m) for s, m in self._ranked if m != move]

    def next_choice(self) -> chess.Move:
        """After a rejection: next by score, then guaranteed-legal safe moves,
        never a move already rejected this turn."""
        if self._ranked:
            return self._ranked.pop(0)[1]
        return self._fallback()

    def _fallback(self) -> chess.Move:
        # never touch rng_sample here: the referee's replay mirrors one
        # sample() per decision, so use the boards that decision already drew
        V = self._visible_board(self._boards)
        for m in rules.safe_moves(V, self.obs):
            if m not in self._rejected:
                return m
        for m in sorted(rules.pseudo_legal_moves(V), key=lambda m: m.uci()):
            if m not in self._rejected:
                return m
        return sorted(rules.pseudo_legal_moves(V), key=lambda m: m.uci())[0]

    def close(self):
        self.engine.close()

    # -- board construction -------------------------------------------------

    def _visible_board(self, boards: list[chess.Board]) -> chess.Board:
        b = chess.Board(None)
        for s in range(64):
            c = self.obs[s]
            if c not in ("-", "?"):
                b.set_piece_at(s, chess.Piece.from_symbol(c))
        b.turn = self.color
        mask = (chess.BB_A1 | chess.BB_H1) if self.color == chess.WHITE \
            else (chess.BB_A8 | chess.BB_H8)
        b.castling_rights = (boards[0].clean_castling_rights() & mask) if boards else 0
        return b

    def _candidates(self, boards: list[chess.Board]) -> list[chess.Move]:
        V = self._visible_board(boards)
        cands = {m.uci(): m for m in rules.pseudo_legal_moves(V)}
        for b in boards:                 # ep rights live on the sampled boards
            if b.ep_square is not None:
                for m in b.generate_pseudo_legal_ep():
                    cands.setdefault(m.uci(), m)
        return [cands[u] for u in sorted(cands)]

    # -- decision -----------------------------------------------------------

    def choose(self):
        t0 = time.monotonic()
        cfg = self.cfg
        color = self.color
        kv = cfg["king_value"]
        lam1, lam2 = cfg["lambda1"], cfg["lambda2"]
        depth = int(cfg["depth"])
        self.engine.new_decision()
        boards = self.driver.sample()
        self._boards = boards
        cands = self._candidates(boards)
        n = len(boards)

        if not boards or not cands:      # no belief at all: a safe move
            self._ranked = []
            mv = self._fallback()
            return mv, {"policy": "agent", "degenerate": True, "chosen": mv.uci(),
                        "color": "white" if color == chess.WHITE else "black",
                        "time_s": round(time.monotonic() - t0, 4)}

        vis_before = [terms.vision_count(b, color) for b in boards]
        expo_before = [terms.exposure(b, color, kv) for b in boards]
        use_count = lam1 != 0 and cfg["info_term"] == "count"
        use_shrink = lam1 != 0 and cfg["info_term"].startswith("shrinkage")

        order = list(range(len(cands)))
        self.rng_mix.shuffle(order)      # score order: fair under the time cap
        deadline = t0 + float(cfg["time_cap_s"]) * 0.9
        scores: dict[str, float] = {}
        legal_per_move: dict[str, list[chess.Board]] = {}
        timed_out = False
        for idx in order:
            if scores and time.monotonic() > deadline:
                timed_out = True
                break
            m = cands[idx]
            legal_idx = [bi for bi, b in enumerate(boards) if rules.is_pseudo_legal(b, m)]
            legal = [boards[bi] for bi in legal_idx]
            es = self.engine.score_moves([(b, m) for b in legal], depth)
            tot = -1.0 * (n - len(legal)) + sum(es)
            if use_count or lam2:
                for bi, b in zip(legal_idx, legal):
                    a = b.copy(stack=False)
                    a.push(m)
                    if use_count:
                        tot += lam1 * (terms.vision_count(a, color) - vis_before[bi])
                    if lam2:
                        tot -= lam2 * (terms.exposure(a, color, kv) - expo_before[bi])
            mean = tot / n
            if use_shrink and legal:
                sh = terms.shrinkage(m, legal, color,
                                     entropy=cfg["info_term"] == "shrinkage_entropy")
                mean += lam1 * sh * (len(legal) / n)
            scores[m.uci()] = mean
            legal_per_move[m.uci()] = legal

        by_uci = {m.uci(): m for m in cands}
        ranked = sorted(scores.items(), key=lambda kvp: (-kvp[1], kvp[0]))

        sub_log = None
        if cfg["root_rule"] == "subgame" and len(ranked) > 1:
            dist, sub_log = self._subgame(ranked, by_uci, boards, depth)
            ucis = [u for u, _ in dist]
            probs = [p for _, p in dist]
            chosen_u = self.rng_mix.choices(ucis, weights=probs, k=1)[0]
            retry_order = [(p, by_uci[u]) for u, p in
                           sorted(dist, key=lambda x: -x[1]) if u != chosen_u]
            retry_order += [(s, by_uci[u]) for u, s in ranked
                            if u != chosen_u and u not in ucis]
        else:
            top = ranked[: int(cfg["mix_topk"])]
            mx = top[0][1]
            temp = max(float(cfg["mix_temp"]), 1e-6)
            ws = [math.exp((s - mx) / temp) for _, s in top]
            chosen_u = self.rng_mix.choices([u for u, _ in top], weights=ws, k=1)[0]
            retry_order = [(s, by_uci[u]) for u, s in ranked if u != chosen_u]
        self._ranked = retry_order
        mv = by_uci[chosen_u]

        # log stats for the chosen move (means over boards where it is legal)
        legal = legal_per_move.get(chosen_u) or boards
        va = ea = 0.0
        for b in legal:
            a = b.copy(stack=False)
            a.push(mv)
            va += terms.vision_count(a, color)
            ea += terms.exposure(a, color, kv)
        nn = len(legal)
        shrink_chosen = terms.shrinkage(mv, legal, color)
        bel = self.driver.belief
        log = {"policy": "agent",
               "color": "white" if color == chess.WHITE else "black",
               "time_s": round(time.monotonic() - t0, 4),
               "belief_size": bel.size, "overflowed": bel.overflowed, "repaired": bel.repaired,
               "unsupported": self.engine.unsupported, "engine_deaths": self.engine.deaths,
               "k": n, "root_rule": cfg["root_rule"], "info_term": cfg["info_term"],
               "lambda1": lam1, "lambda2": lam2,
               "chosen": chosen_u,
               "chosen_rank": 1 + [u for u, _ in ranked].index(chosen_u),
               "top5": [[u, round(s, 4)] for u, s in ranked[:5]],
               "vision_before": round(sum(vis_before) / n, 4),
               "vision_after": round(va / nn, 4),
               "exposure_before": round(sum(expo_before) / n, 4),
               "exposure_after": round(ea / nn, 4),
               "shrinkage": round(shrink_chosen, 4)}
        if timed_out:
            log["timed_out"] = True
        if sub_log:
            log["subgame"] = sub_log
        return mv, log

    # -- subgame root -------------------------------------------------------

    def _subgame(self, ranked, by_uci, boards, depth):
        """Regret matching over the (our-move x opponent-infoset) matrix game.
        Returns ([(uci, prob)], stats)."""
        them = not self.color
        pdepth = SUB_PAYOFF_DEPTH
        top = [by_uci[u] for u, _ in ranked[:SUB_TOP_MOVES]]
        nm = len(top)
        n = len(boards)

        groups: dict[str, dict] = {}     # obs -> {'rep': board, 'cells': {mi: [after]}}
        illegal = [0] * nm
        for mi, m in enumerate(top):
            for b in boards:
                if not rules.is_pseudo_legal(b, m):
                    illegal[mi] += 1
                    continue
                a = b.copy(stack=False)
                a.push(m)
                o = rules.observation(a, them)
                g = groups.setdefault(o, {"rep": a, "cells": {}})
                g["cells"].setdefault(mi, []).append(a)

        acts: dict[str, list[chess.Move]] = {}
        n_evals = 0
        for o, g in groups.items():
            rep = g["rep"]
            replies = self.engine.top_moves(rep, pdepth, SUB_TOP_REPLIES)
            if replies is None:          # king attacked or engine refused: captures
                pl = rules.pseudo_legal_moves(rep)
                caps = [m for m in pl if rep.piece_at(m.to_square) is not None]
                caps.sort(key=lambda m: -terms.PIECE_VALUES.get(
                    rep.piece_type_at(m.to_square), 12))
                replies = caps[:SUB_TOP_REPLIES] or pl[:1]
            acts[o] = replies

        payoff: dict[tuple[int, str], list[float]] = {}
        weight: dict[tuple[int, str], int] = {}
        for o, g in groups.items():
            a_list = acts[o]
            for mi, afters in g["cells"].items():
                weight[(mi, o)] = len(afters)
                reps = afters[:SUB_REPS_PER_CELL]
                keys = [(ai, r) for r in a_list for ai, a in enumerate(reps)
                        if rules.is_pseudo_legal(a, r)]
                es = self.engine.score_moves([(reps[ai], r) for ai, r in keys], pdepth)
                scored = dict(zip(keys, es))
                n_evals += len(keys)
                row = []
                for r in a_list:
                    vals = [-scored[(ai, r)] if (ai, r) in scored else 1.0   # reply impossible here
                            for ai in range(len(reps))]
                    row.append(sum(vals) / len(vals))
                payoff[(mi, o)] = row

        def _norm(reg):
            pos = [max(x, 0.0) for x in reg]
            s = sum(pos)
            if s <= 0:
                return [1.0 / len(reg)] * len(reg)
            return [x / s for x in pos]

        reg_us = [0.0] * nm
        avg_us = [0.0] * nm
        reg_opp = {o: [0.0] * len(acts[o]) for o in groups}
        okeys = list(groups.keys())
        for _ in range(SUB_ITERS):
            x = _norm(reg_us)
            y = {o: _norm(reg_opp[o]) for o in okeys}
            eu = []
            for mi in range(nm):
                tot = -1.0 * illegal[mi]
                for o in okeys:
                    w = weight.get((mi, o))
                    if not w:
                        continue
                    row = payoff[(mi, o)]
                    yo = y[o]
                    tot += w * sum(p * q for p, q in zip(yo, row))
                eu.append(tot / n)
            ev = sum(x[mi] * eu[mi] for mi in range(nm))
            for mi in range(nm):
                reg_us[mi] = max(reg_us[mi] + eu[mi] - ev, 0.0)   # RM+
            for o in okeys:
                a_len = len(acts[o])
                vals = [0.0] * a_len
                for mi in range(nm):
                    w = weight.get((mi, o))
                    if not w:
                        continue
                    row = payoff[(mi, o)]
                    xw = x[mi] * w
                    for aj in range(a_len):
                        vals[aj] += xw * row[aj]
                yo = y[o]
                base = sum(yo[aj] * vals[aj] for aj in range(a_len))
                ro = reg_opp[o]
                for aj in range(a_len):                            # minimizer
                    ro[aj] = max(ro[aj] + base - vals[aj], 0.0)
            for mi in range(nm):
                avg_us[mi] += x[mi]
        s = sum(avg_us)
        dist = [(top[mi].uci(), avg_us[mi] / s) for mi in range(nm)]
        stats = {"infosets": len(groups), "payoff_evals": n_evals,
                 "dist": [[u, round(p, 3)] for u, p in
                          sorted(dist, key=lambda x: -x[1])[:5]]}
        return dist, stats
