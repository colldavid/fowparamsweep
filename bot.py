"""Bot entry point: reads the local protocol on stdin, writes moves to stdout.
One JSON log line per decision on stderr. Config JSON selects the policy:
{"type": "agent"|"random"|"greedy"|"naive_stockfish", ...}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import chess

from fow import protocol


def make_policy(cfg: dict, game_seed: int):
    t = cfg.get("type", "agent")
    if t == "random":
        from harness.opponents import RandomPolicy
        return RandomPolicy(cfg, game_seed)
    if t == "greedy":
        from harness.opponents import GreedyPolicy
        return GreedyPolicy(cfg, game_seed)
    if t == "naive_stockfish":
        from harness.opponents import NaiveStockfishPolicy
        return NaiveStockfishPolicy(cfg, game_seed)
    if t == "agent":
        from fow.agent import AgentPolicy
        return AgentPolicy(cfg, game_seed)
    raise ValueError(f"unknown bot type {t!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    game_seed = int(os.environ.get("FOW_GAME_SEED", "0"))
    policy = make_policy(cfg, game_seed)

    ply = 0
    pending: chess.Move | None = None
    try:
        for line in sys.stdin:
            parts = line.strip().split()
            if not parts:
                continue
            cmd = parts[0]
            if cmd == "color":
                policy.set_color(protocol.parse_color(parts[1]))
            elif cmd == "obs":
                if pending is not None:
                    policy.on_committed(pending)
                    pending = None
                policy.on_obs(ply, parts[1])
                ply += 1
            elif cmd == "forced":
                policy.on_forced(chess.Move.from_uci(parts[1]))
            elif cmd == "clock":
                mv, log = policy.choose()
                pending = mv
                print(protocol.fmt_move(mv), flush=True)
                if log is not None:
                    log["ply"] = ply - 1
                    print(json.dumps(log), file=sys.stderr, flush=True)
            elif cmd == "illegal":
                policy.on_reject(pending)
                mv = policy.next_choice()
                pending = mv
                print(protocol.fmt_move(mv), flush=True)
            elif cmd == "end":
                break
    finally:
        policy.close()


if __name__ == "__main__":
    main()
