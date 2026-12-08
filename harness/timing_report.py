"""Per-bot timing and belief stats from a ladder's game logs — the acceptance
evidence for M4 ("never exceeds time_cap_s"), M7 (subgame overhead at
k=128) and the per-move budget bookkeeping.

    python harness/timing_report.py results/m4_greedy
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def report(ladder_dir: str) -> dict:
    stats = defaultdict(lambda: defaultdict(list))
    for game in Path(ladder_dir).glob("games/*.jsonl"):
        with open(game) as f:
            recs = [json.loads(l) for l in f]
        meta = recs[-1]
        cfgs = {"white": meta["white_cfg"], "black": meta["black_cfg"]}
        for r in recs[:-1]:
            bot = r.get("bot")
            if not bot or "time_s" not in r:
                continue
            name = Path(cfgs[r["mover"]]).stem
            s = stats[name]
            s["wall_s"].append(r["time_s"])            # referee-side, incl. belief update
            s["think_s"].append(bot["time_s"])         # inside choose()
            if "belief_size" in bot:
                s["belief_size"].append(bot["belief_size"])
                s["overflowed"].append(bool(bot["overflowed"]))
                s["timed_out"].append(bool(bot.get("timed_out")))
            if "truth_in_belief" in r:
                s["truth_in_belief"].append(bool(r["truth_in_belief"]))
            if "truth_in_sample" in r:
                s["truth_in_sample"].append(bool(r["truth_in_sample"]))
            if "subgame" in bot:
                s["infosets"].append(bot["subgame"]["infosets"])
                s["payoff_evals"].append(bot["subgame"]["payoff_evals"])
            if r.get("rejected"):
                s["rejected"].append(len(r["rejected"]))
    out = {}
    for name, s in stats.items():
        w, t = np.array(s["wall_s"]), np.array(s["think_s"])
        d = {"moves": int(len(w)),
             "wall_s": {"mean": float(w.mean()), "p95": float(np.percentile(w, 95)), "max": float(w.max())},
             "think_s": {"mean": float(t.mean()), "p95": float(np.percentile(t, 95)), "max": float(t.max())},
             "belief_update_s_mean": float((w - t).mean())}
        for k in ("overflowed", "timed_out", "truth_in_belief", "truth_in_sample"):
            if s[k]:
                d[k + "_rate"] = float(np.mean(s[k]))
        if s["belief_size"]:
            d["belief_size_median"] = float(np.median(s["belief_size"]))
        if s["infosets"]:
            d["subgame"] = {"infosets_mean": float(np.mean(s["infosets"])),
                            "payoff_evals_mean": float(np.mean(s["payoff_evals"]))}
        d["illegal_retries"] = int(sum(s["rejected"]))
        out[name] = d
    return out


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1]), indent=1))
