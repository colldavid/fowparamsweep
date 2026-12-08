"""Sweep: generate the grid of cells and run ladder.py for each against the
matching reference (same budget / root_rule / info_term, λ₁=λ₂=0).

    python harness/sweep.py --protocol fun            # 16 cells x 200 games
    python harness/sweep.py --protocol full --sprt    # ~64 cells x 300 games
    python harness/sweep.py --protocol fun --only B1_vote

Appends/updates results/results.csv (one row per cell), writes the cell and
reference configs to configs/cells/, and writes results/predictions.json
(pre-registered score ranges per cell) before the first game is played.
Resumable at both the cell and the game level.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.ladder import run_ladder

ROOT = Path(__file__).resolve().parents[1]

BUDGETS = {"B1": (32, 1), "B2": (128, 1), "B3": (128, 3)}

PROTOCOLS = {
    "fun": dict(budgets=["B1", "B2"], roots=["vote", "subgame"], info_terms=["count"],
                l1=[0.1, 0.3], l2=[0.1, 0.3], games=200),
    "full": dict(budgets=["B1", "B2", "B3"], roots=["vote", "subgame"],
                 info_terms=["count", "shrinkage"],
                 l1=[0.05, 0.1, 0.2, 0.4], l2=[0.05, 0.1, 0.2, 0.4], games=300),
}

BASE_CFG = {"type": "agent", "mix_topk": 3, "mix_temp": 0.05, "cap": 5000}
# per-move guard and game clock scale with the budget: they only catch runaway
# moves; the real budget is (k, depth), fixed per cell
TIME_CAP_S = {"B1": 8.0, "B2": 20.0, "B3": 40.0}
TC = {"B1": "240+4", "B2": "600+10", "B3": "1200+20"}

CSV_FIELDS = ["cell_id", "budget", "k_samples", "depth", "root_rule", "info_term",
              "lambda1", "lambda2", "games", "score", "ci_lo", "ci_hi", "elo", "elo_lo",
              "elo_hi", "wins", "draws", "losses", "sprt", "reasons", "mean_plies",
              "ladder_dir", "pred_lo", "pred_hi", "finished_at"]


def predicted_range(budget: str, root: str, l1: float, l2: float) -> tuple[float, float]:
    """Pre-registered expectation per cell, derived from the README hypothesis:
    λ₂ (exposure) helps at every budget under the vote root and loses its
    effect under the subgame root; λ₁ (vision) helps a little at B1 and
    fades with budget. Flat (CI containing 0.5) is a valid outcome."""
    if l2 > 0:
        return (0.47, 0.53) if root == "subgame" else (0.50, 0.58)
    if budget == "B1":
        return (0.48, 0.55)
    return (0.46, 0.52)


def cell_list(proto: dict):
    cells = []
    for budget in proto["budgets"]:
        for root in proto["roots"]:
            for info in proto["info_terms"]:
                for l1 in proto["l1"]:
                    cells.append((budget, root, info, l1, 0.0))
            for l2 in proto["l2"]:
                cells.append((budget, root, "count", 0.0, l2))
    return cells


def cell_id(budget, root, info, l1, l2) -> str:
    return f"{budget}_{root}_{info}_l1-{l1:g}_l2-{l2:g}"


def ref_id(budget, root, info) -> str:
    return f"ref_{budget}_{root}_{info}"


def write_cfg(path: Path, budget, root, info, l1, l2, seed) -> str:
    k, d = BUDGETS[budget]
    cfg = dict(BASE_CFG, k_samples=k, depth=d, root_rule=root, info_term=info,
               lambda1=l1, lambda2=l2, seed=seed, time_cap_s=TIME_CAP_S[budget])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    return str(path)


def load_results(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["cell_id"]: r for r in csv.DictReader(f)}


def save_results(path: Path, rows: dict[str, dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for cid in sorted(rows):
            w.writerow({k: rows[cid].get(k, "") for k in CSV_FIELDS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=PROTOCOLS, default="fun")
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tc", default=None, help="override the per-budget clock")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--sprt", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on cell id")
    args = ap.parse_args()

    proto = PROTOCOLS[args.protocol]
    games = args.games or proto["games"]
    out = Path(args.out)
    cells = cell_list(proto)
    cfg_dir = ROOT / "configs" / "cells"

    pred_path = out / "predictions.json"
    if not pred_path.exists():
        out.mkdir(parents=True, exist_ok=True)
        with open(pred_path, "w") as f:
            json.dump({cell_id(*c): predicted_range(c[0], c[1], c[3], c[4]) for c in cells},
                      f, indent=1)

    results_path = out / "results.csv"
    rows = load_results(results_path)
    refs_written = {}
    for i, (budget, root, info, l1, l2) in enumerate(cells):
        cid = cell_id(budget, root, info, l1, l2)
        if args.only and args.only not in cid:
            continue
        prev = rows.get(cid)
        if prev and int(prev.get("games") or 0) >= games:
            print(f"[skip] {cid}: {prev['games']} games done")
            continue
        rid = ref_id(budget, root, info)
        if rid not in refs_written:
            refs_written[rid] = write_cfg(cfg_dir / f"{rid}.json", budget, root, info, 0.0, 0.0,
                                          seed=100 + len(refs_written))
        cell_cfg = write_cfg(cfg_dir / f"{cid}.json", budget, root, info, l1, l2, seed=1000 + i)
        lo, hi = predicted_range(budget, root, l1, l2)
        print(f"[cell {i + 1}/{len(cells)}] {cid} vs {rid}: {games} games "
              f"(predicted score {lo:.2f}-{hi:.2f})", flush=True)
        t0 = time.time()
        s = run_ladder(cell_cfg, refs_written[rid], games, args.tc or TC[budget], args.workers,
                       out=str(out / "ladders" / cid), sprt=args.sprt, quiet=True)
        k, d = BUDGETS[budget]
        rows[cid] = {
            "cell_id": cid, "budget": budget, "k_samples": k, "depth": d, "root_rule": root,
            "info_term": info, "lambda1": l1, "lambda2": l2, "games": s["games"],
            "score": f"{s['score_a']:.4f}", "ci_lo": f"{s['ci95'][0]:.4f}",
            "ci_hi": f"{s['ci95'][1]:.4f}", "elo": f"{s['elo_diff']:.1f}",
            "elo_lo": f"{s['elo_ci95'][0]:.1f}", "elo_hi": f"{s['elo_ci95'][1]:.1f}",
            "wins": s["wins"], "draws": s["draws"], "losses": s["losses"], "sprt": s["sprt"] or "",
            "reasons": json.dumps(s["reasons"]), "mean_plies": f"{s['mean_plies']:.1f}",
            "ladder_dir": str(out / "ladders" / cid), "pred_lo": lo, "pred_hi": hi,
            "finished_at": time.strftime("%Y-%m-%d %H:%M"),
        }
        save_results(results_path, rows)
        print(f"   -> score {s['score_a']:.3f} CI [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] "
              f"elo {s['elo_diff']:+.0f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
