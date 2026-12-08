"""Milestone 3 acceptance: over N referee games, (a) with cap=∞ the true board
is in the belief on 100% of plies while the exact set is still small (up to
the point where a cap-5000 belief would first overflow), and (b) with
cap=5000 report truth-in-belief rate and per-move update time.

    python harness/belief_check.py --games 50 --out results/m3 --workers 12
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess

from fow.agent import BeliefDriver
from harness.referee import play_game

ROOT = Path(__file__).resolve().parents[1]


def _play(i, out):
    return play_game(f"m3_{i:04d}", str(ROOT / "configs/random.json"),
                     str(ROOT / "configs/random2.json"), out, seed=5000 + i, enrich=False)


def _replay(path: str, cap: int | None, stop_size: int | None):
    """Replay both colours' beliefs over one game log. Returns per-ply records
    (color, ply, size, truth, update_s, overflowed)."""
    recs = [json.loads(l) for l in open(path)]
    plies = [r for r in recs if r.get("type") != "result"]
    out = []
    for color in (chess.WHITE, chess.BLACK):
        cname = "white" if color == chess.WHITE else "black"
        drv = BeliefDriver(color, {"cap": cap, "seed": 0, "k_samples": 32}, 0)
        for r in plies:
            obs = r["obs_white"] if color == chess.WHITE else r["obs_black"]
            t0 = time.perf_counter()
            drv.on_obs(r["ply"], obs)
            dt = time.perf_counter() - t0
            if r["mover"] == cname:
                out.append((cname, r["ply"], drv.belief.size,
                            drv.belief.contains(r["true_fen"]), dt, drv.belief.overflowed))
                if stop_size is not None and drv.belief.size > stop_size:
                    break
                if "move" in r:
                    drv.on_own_move(chess.Move.from_uci(r["move"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--out", default="results/m3")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap", type=int, default=5000)
    args = ap.parse_args()
    games_dir = Path(args.out) / "games"
    games_dir.mkdir(parents=True, exist_ok=True)

    missing = [i for i in range(args.games) if not (games_dir / f"m3_{i:04d}.jsonl").exists()]
    if missing:
        print(f"playing {len(missing)} random-vs-random games ...", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            for f in as_completed([ex.submit(_play, i, args.out) for i in missing]):
                f.result()
    paths = sorted(str(p) for p in games_dir.glob("m3_*.jsonl"))

    print("replaying exact beliefs (cap=inf, until size > cap) ...", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        exact = sum((f.result() for f in as_completed(
            [ex.submit(_replay, p, None, args.cap) for p in paths])), [])
    checked = [r for r in exact if r[2] <= args.cap]
    truth_rate = sum(r[3] for r in checked) / len(checked)
    print(f"exact: {len(checked)} decision plies checked across {len(paths)} games; "
          f"truth-in-belief = {truth_rate:.4f}  (max exact size seen {max(r[2] for r in exact)})")

    print(f"replaying capped beliefs (cap={args.cap}) ...", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        capped = sum((f.result() for f in as_completed(
            [ex.submit(_replay, p, args.cap, None) for p in paths])), [])
    n = len(capped)
    times = [r[4] for r in capped]
    at_cap = [r[4] for r in capped if r[2] >= args.cap * 0.9]
    rep = {
        "games": len(paths), "cap": args.cap,
        "exact_plies_checked": len(checked), "exact_truth_rate": truth_rate,
        "capped_plies": n,
        "capped_truth_rate": sum(r[3] for r in capped) / n,
        "overflowed_fraction": sum(r[5] for r in capped) / n,
        "truth_rate_before_overflow": (lambda xs: sum(x[3] for x in xs) / len(xs))(
            [r for r in capped if not r[5]]),
        "truth_rate_after_overflow": (lambda xs: sum(x[3] for x in xs) / len(xs) if xs else None)(
            [r for r in capped if r[5]]),
        "update_s_mean": statistics.mean(times), "update_s_p95": sorted(times)[int(0.95 * n)],
        "update_s_max": max(times),
        "update_s_at_cap_mean": statistics.mean(at_cap) if at_cap else None,
        "update_s_at_cap_max": max(at_cap) if at_cap else None,
        "plies_over_0.5s": sum(t > 0.5 for t in times),
    }
    print(json.dumps(rep, indent=1))
    with open(Path(args.out) / "belief_check.json", "w") as f:
        json.dump(rep, f, indent=1)
    ok = truth_rate == 1.0 and (rep["update_s_at_cap_max"] or 0) < 0.5
    print("M3 ACCEPT" if ok else "M3 FAIL")


if __name__ == "__main__":
    main()
