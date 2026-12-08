"""Ladder: N seat-swapped games between two configs, parallel, resumable, CI.

    python harness/ladder.py --a configs/x.json --b configs/y.json --games 200 --tc 60+1 --workers 8

Plays N/2 pairs; each pair is two games with colours swapped and the same
random opening (same seed). Resumable: finished game ids are skipped.
Output: score of A, bootstrap 95% CI over pairs, Elo difference, per-game
metadata (games.csv, summary.json). Optional --sprt: two-sided GSPRT on pair
scores with H1 at ±elo1 (default 25); stops early when an effect of that size
is accepted either way, or when both are rejected (flat).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from harness.referee import play_game

ROOT = Path(__file__).resolve().parents[1]


def ladder_name(a: str, b: str) -> str:
    return f"{Path(a).stem}_vs_{Path(b).stem}"


def game_jobs(a: str, b: str, games: int, base_seed: int):
    name = ladder_name(a, b)
    for p in range(games // 2):
        seed = base_seed * 1_000_003 + p
        yield f"{name}_p{p:04d}_aw", a, b, seed, True
        yield f"{name}_p{p:04d}_ab", b, a, seed, False


def load_finished(out: Path) -> dict[str, dict]:
    done = {}
    for f in (out / "games").glob("*.jsonl"):
        try:
            with open(f) as fh:
                last = fh.readlines()[-1]
            rec = json.loads(last)
            if rec.get("type") == "result":
                done[rec["game_id"]] = rec
        except (OSError, IndexError, json.JSONDecodeError):
            continue
    return done


def score_a(rec: dict, a_white: bool) -> float:
    r = rec["result"]
    if r == "draw":
        return 0.5
    return 1.0 if (r == "white") == a_white else 0.0


def elo(s: float) -> float:
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / s - 1.0)


def bootstrap_ci(pair_scores: np.ndarray, n=10000, seed=0):
    if len(pair_scores) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pair_scores), size=(n, len(pair_scores)))
    means = pair_scores[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def gsprt_llr(xs: np.ndarray, elo0: float, elo1: float) -> float:
    """Generalized SPRT log-likelihood ratio on per-pair scores."""
    n = len(xs)
    if n < 2:
        return 0.0
    var = float(xs.var(ddof=1))
    if var <= 0:
        return 0.0
    s0 = 1 / (1 + 10 ** (-elo0 / 400))
    s1 = 1 / (1 + 10 ** (-elo1 / 400))
    return n * (s1 - s0) * (2 * float(xs.mean()) - s0 - s1) / (2 * var)


def sprt_decision(pair_scores: np.ndarray, elo1: float, alpha=0.05, beta=0.05) -> str | None:
    upper = math.log((1 - beta) / alpha)
    lower = math.log(beta / (1 - alpha))
    up = gsprt_llr(pair_scores, 0.0, elo1)
    dn = gsprt_llr(pair_scores, 0.0, -elo1)
    if up >= upper:
        return "H1+"
    if dn >= upper:
        return "H1-"
    if up <= lower and dn <= lower:
        return "H0"
    return None


def summarize(a, b, finished: dict[str, dict], jobs) -> dict:
    pairs: dict[str, list[float]] = {}
    per_game = []
    for gid, w, bl, seed, a_white in jobs:
        rec = finished.get(gid)
        if rec is None:
            continue
        s = score_a(rec, a_white)
        pairs.setdefault(gid[:-3], []).append(s)
        per_game.append({"game_id": gid, "a_white": a_white, "score_a": s,
                         "result": rec["result"], "reason": rec["reason"],
                         "plies": rec["plies"], "seed": seed})
    complete_pairs = np.array([np.mean(v) for v in pairs.values() if len(v) == 2])
    scores = np.array([g["score_a"] for g in per_game])
    n = len(scores)
    mean = float(scores.mean()) if n else float("nan")
    lo, hi = bootstrap_ci(complete_pairs)
    return {
        "a": a, "b": b, "games": n, "pairs": int(len(complete_pairs)),
        "score_a": mean, "ci95": [lo, hi],
        "elo_diff": elo(mean) if n else None,
        "elo_ci95": [elo(lo), elo(hi)] if n else None,
        "wins": int((scores == 1).sum()), "draws": int((scores == 0.5).sum()),
        "losses": int((scores == 0).sum()),
        "reasons": dict(Counter(g["reason"] for g in per_game)),
        "mean_plies": float(np.mean([g["plies"] for g in per_game])) if n else None,
        "_per_game": per_game, "_pair_scores": complete_pairs.tolist(),
    }


def run_ladder(a: str, b: str, games: int, tc: str, workers: int, out: str | None = None,
               sprt: bool = False, sprt_elo: float = 25.0, n_random_plies: int = 4,
               base_seed: int = 0, quiet: bool = False) -> dict:
    out_dir = Path(out) if out else ROOT / "results" / "ladders" / ladder_name(a, b)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = list(game_jobs(a, b, games, base_seed))
    finished = load_finished(out_dir)
    todo = [j for j in jobs if j[0] not in finished]
    decision = None
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(play_game, gid, w, bl, str(out_dir), seed, tc, n_random_plies): gid
                    for gid, w, bl, seed, _ in todo}
            done_n = len(finished)
            for f in as_completed(futs):
                rec = f.result()
                finished[rec["game_id"]] = rec
                done_n += 1
                if not quiet and done_n % 10 == 0:
                    s = summarize(a, b, finished, jobs)
                    print(f"  {done_n}/{len(jobs)} score={s['score_a']:.3f} "
                          f"ci=[{s['ci95'][0]:.3f},{s['ci95'][1]:.3f}]", flush=True)
                if sprt:
                    s = summarize(a, b, finished, jobs)
                    decision = sprt_decision(np.array(s["_pair_scores"]), sprt_elo)
                    if decision is not None:
                        for ff in futs:
                            ff.cancel()
                        break
    summary = summarize(a, b, finished, jobs)
    summary["sprt"] = decision
    summary["tc"] = tc
    per_game = summary.pop("_per_game")
    summary.pop("_pair_scores")
    with open(out_dir / "games.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_game[0].keys()) if per_game else ["game_id"])
        w.writeheader()
        w.writerows(per_game)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    if not quiet:
        print(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--tc", default="60+1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sprt", action="store_true")
    ap.add_argument("--sprt-elo", type=float, default=25.0)
    ap.add_argument("--n-random-plies", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_ladder(args.a, args.b, args.games, args.tc, args.workers, args.out,
               args.sprt, args.sprt_elo, args.n_random_plies, args.seed)


if __name__ == "__main__":
    main()
