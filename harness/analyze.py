"""Analysis: score-vs-λ curves with CIs, λ* (grid argmax and quadratic vertex)
with bootstrap CIs, the 2×2 λ* table, and the secondary log analyses
(truth-in-sample by ply, overflow rate, mobility confound, term values).

    python harness/analyze.py                      # results/ -> results/plots/, README table
    python harness/analyze.py --results results --no-readme
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

# validated categorical palette (dataviz reference instance, slots 1-3)
BUDGET_COLOR = {"B1": "#257de0", "B2": "#f47230", "B3": "#00b894"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


# ---------------------------------------------------------------------------
# data

def load_rows(results_dir: Path) -> list[dict]:
    p = results_dir / "results.csv"
    if not p.exists():
        return []
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("lambda1", "lambda2", "score", "ci_lo", "ci_hi", "elo", "pred_lo", "pred_hi"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else float("nan")
        r["games"] = int(r["games"])
    return rows


def pair_scores(ladder_dir: str) -> np.ndarray:
    p = Path(ladder_dir) / "games.csv"
    if not p.exists():
        return np.array([])
    pairs = defaultdict(list)
    with open(p, newline="") as f:
        for g in csv.DictReader(f):
            pairs[g["game_id"][:-3]].append(float(g["score_a"]))
    return np.array([np.mean(v) for v in pairs.values() if len(v) == 2])


def curves(rows: list[dict]):
    """{(axis, budget, root, info): [(lambda, row)...]} with the λ=0 point implied."""
    out = defaultdict(list)
    for r in rows:
        if r["lambda2"] == 0 and r["lambda1"] > 0:
            out[("lambda1", r["budget"], r["root_rule"], r["info_term"])].append((r["lambda1"], r))
        elif r["lambda1"] == 0 and r["lambda2"] > 0:
            out[("lambda2", r["budget"], r["root_rule"], "count")].append((r["lambda2"], r))
    for k in out:
        out[k].sort(key=lambda x: x[0])
    return out


# ---------------------------------------------------------------------------
# lambda*

def vertex_or_argmax(lams: np.ndarray, scores: np.ndarray) -> float:
    """Quadratic fit over the grid (incl. λ=0 at 0.5); the vertex if concave and
    inside the grid span (×1.25), else the grid argmax."""
    i = int(np.argmax(scores))
    if len(lams) >= 3:
        a, b, _ = np.polyfit(lams, scores, 2)
        if a < 0:
            v = -b / (2 * a)
            if 0 <= v <= lams.max() * 1.25:
                return float(v)
    return float(lams[i])


def lambda_star(points: list[tuple[float, dict]], n_boot=2000, seed=0) -> dict:
    lams = np.array([0.0] + [l for l, _ in points])
    means = np.array([0.5] + [r["score"] for _, r in points])
    ps = [pair_scores(r["ladder_dir"]) for _, r in points]
    rng = np.random.default_rng(seed)
    boots = []
    if all(len(p) > 1 for p in ps):
        for _ in range(n_boot):
            m = [0.5] + [float(p[rng.integers(0, len(p), len(p))].mean()) for p in ps]
            boots.append(vertex_or_argmax(lams, np.array(m)))
    star = vertex_or_argmax(lams, means)
    grid_star = float(lams[int(np.argmax(means))])
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None
    return {"lambda_star": star, "grid_argmax": grid_star, "ci95": ci,
            "best_score": float(means.max()),
            "flat": all(r["ci_lo"] <= 0.5 <= r["ci_hi"] for _, r in points)}


# ---------------------------------------------------------------------------
# plots

def plot_curves(cv, axis: str, info: str, plots: Path, stars: dict):
    roots = sorted({k[2] for k in cv if k[0] == axis and k[3] == info})
    if not roots:
        return None
    fig, axes = plt.subplots(1, len(roots), figsize=(5.2 * len(roots), 4), sharey=True, squeeze=False)
    sym = "λ₁ (vision, %s)" % info if axis == "lambda1" else "λ₂ (exposure)"
    for ax, root in zip(axes[0], roots):
        ax.axhline(0.5, color=AXIS, linewidth=1)
        for budget in ("B1", "B2", "B3"):
            pts = cv.get((axis, budget, root, info))
            if not pts:
                continue
            x = [0.0] + [l for l, _ in pts]
            y = [0.5] + [r["score"] for _, r in pts]
            lo = [0.0] + [r["score"] - r["ci_lo"] for _, r in pts]
            hi = [0.0] + [r["ci_hi"] - r["score"] for _, r in pts]
            c = BUDGET_COLOR[budget]
            ax.errorbar(x, y, yerr=[lo, hi], color=c, linewidth=2, marker="o", markersize=7,
                        markeredgecolor="white", markeredgewidth=1.5, capsize=3,
                        label=f"{budget} (k={pts[0][1]['k_samples']}, d={pts[0][1]['depth']})")
            st = stars.get((axis, budget, root, info))
            if st:
                ax.plot([st["lambda_star"]], [st["best_score"]], marker="v", color=c,
                        markersize=9, linestyle="none", zorder=5)
                ax.annotate(f"λ*={st['lambda_star']:.2f}", (st["lambda_star"], st["best_score"]),
                            textcoords="offset points", xytext=(6, 8), color=INK2, fontsize=8)
        ax.set_title(f"{root} root", color=INK, loc="left")
        ax.set_xlabel(sym)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("score vs reference (λ=0)")
    axes[0][0].legend(loc="upper right")
    fig.suptitle(f"Score vs {sym} — 95% bootstrap CIs over seat-swapped pairs",
                 color=INK, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    name = f"score_vs_{axis}" + (f"_{info}" if axis == "lambda1" else "") + ".png"
    fig.savefig(plots / name, dpi=150)
    plt.close(fig)
    return name


# ---------------------------------------------------------------------------
# log analyses

def iter_agent_plies(results_dir: Path):
    for game in (results_dir / "ladders").glob("*/games/*.jsonl"):
        with open(game) as f:
            recs = [json.loads(l) for l in f]
        meta = recs[-1] if recs and recs[-1].get("type") == "result" else {}
        for r in recs:
            bot = r.get("bot")
            if bot and bot.get("policy") == "agent" and "k" in bot:
                yield r, bot, meta


def log_analyses(results_dir: Path, plots: Path) -> dict:
    by_k_ply_sample = defaultdict(lambda: [0, 0])     # (k, ply bucket) -> [hits, n]
    by_k_ply_belief = defaultdict(lambda: [0, 0])
    overflow = defaultdict(lambda: [0, 0])
    times = defaultdict(list)
    confound = defaultdict(lambda: ([], []))          # k -> (dvision, score) at λ=0
    terms = defaultdict(lambda: defaultdict(list))    # term -> ply bucket -> values
    sizes = defaultdict(list)
    n = 0
    for r, bot, meta in iter_agent_plies(results_dir):
        n += 1
        k = bot["k"]
        bucket = (r["ply"] // 20) * 20
        if "truth_in_sample" in r:
            by_k_ply_sample[(k, bucket)][0] += bool(r["truth_in_sample"])
            by_k_ply_sample[(k, bucket)][1] += 1
        if "truth_in_belief" in r:
            by_k_ply_belief[(k, bucket)][0] += bool(r["truth_in_belief"])
            by_k_ply_belief[(k, bucket)][1] += 1
        overflow[k][0] += bool(bot.get("overflowed"))
        overflow[k][1] += 1
        times[k].append(bot["time_s"])
        sizes[bucket].append(bot["belief_size"])
        for t in ("vision_before", "exposure_before", "shrinkage"):
            if t in bot:
                terms[t][bucket].append(bot[t])
        if bot.get("lambda1") == 0 and bot.get("lambda2") == 0:
            sc = dict((u, s) for u, s in bot.get("top5", []))
            if bot["chosen"] in sc:
                confound[k][0].append(bot["vision_after"] - bot["vision_before"])
                confound[k][1].append(sc[bot["chosen"]])
    if n == 0:
        return {}
    out = {"agent_decisions": n}
    out["overflow_rate_by_k"] = {str(k): v[0] / v[1] for k, v in sorted(overflow.items())}
    out["time_s_by_k"] = {str(k): {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)),
                                   "max": float(np.max(v))} for k, v in sorted(times.items())}
    out["mobility_confound_corr_by_k"] = {
        str(k): (float(np.corrcoef(dv, s)[0, 1]) if len(dv) > 2 else None)
        for k, (dv, s) in sorted(confound.items())}
    out["truth_in_sample_by_k"] = {}
    for (k, b), (h, m) in sorted(by_k_ply_sample.items()):
        out["truth_in_sample_by_k"].setdefault(str(k), {})[str(b)] = h / m
    out["truth_in_belief_by_k"] = {}
    for (k, b), (h, m) in sorted(by_k_ply_belief.items()):
        out["truth_in_belief_by_k"].setdefault(str(k), {})[str(b)] = h / m

    # truth-in-sample / -belief by ply
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), sharey=True)
    for ax, (title, data) in zip(axes, (("truth in sample", by_k_ply_sample),
                                        ("truth in belief", by_k_ply_belief))):
        ks = sorted({k for k, _ in data})
        for i, k in enumerate(ks):
            xs = sorted(b for kk, b in data if kk == k)
            ys = [data[(k, b)][0] / data[(k, b)][1] for b in xs]
            col = list(BUDGET_COLOR.values())[i % 3]
            ax.plot(xs, ys, color=col, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"k={k}")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("ply (20-ply buckets)")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("rate")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(plots / "truth_by_ply.png", dpi=150)
    plt.close(fig)

    # term values by ply
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, t in zip(axes, ("vision_before", "exposure_before", "shrinkage")):
        xs = sorted(terms[t])
        med = [float(np.median(terms[t][b])) for b in xs]
        q1 = [float(np.percentile(terms[t][b], 25)) for b in xs]
        q3 = [float(np.percentile(terms[t][b], 75)) for b in xs]
        ax.fill_between(xs, q1, q3, color=BUDGET_COLOR["B1"], alpha=0.15, linewidth=0)
        ax.plot(xs, med, color=BUDGET_COLOR["B1"], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(f"{t} (median, IQR)", loc="left", color=INK)
        ax.set_xlabel("ply (20-ply buckets)")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(plots / "terms_by_ply.png", dpi=150)
    plt.close(fig)

    # belief size by ply
    fig, ax = plt.subplots(figsize=(6, 3.8))
    xs = sorted(sizes)
    ax.plot(xs, [float(np.median(sizes[b])) for b in xs], color=BUDGET_COLOR["B1"],
            linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_yscale("log")
    ax.set_title("belief size at decision (median)", loc="left", color=INK)
    ax.set_xlabel("ply (20-ply buckets)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(plots / "belief_size_by_ply.png", dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# tables

def results_table(rows: list[dict], stars: dict) -> str:
    lines = ["| cell | score | 95% CI | games | Elo | predicted | λ* (curve) |",
             "|------|-------|--------|-------|-----|-----------|------------|"]
    for r in sorted(rows, key=lambda r: (r["budget"], r["root_rule"], r["info_term"],
                                         r["lambda2"] > 0, r["lambda1"] + r["lambda2"])):
        axis = "lambda2" if r["lambda2"] > 0 else "lambda1"
        info = "count" if axis == "lambda2" else r["info_term"]
        st = stars.get((axis, r["budget"], r["root_rule"], info))
        star = f"{st['lambda_star']:.2f}" if st else ""
        lines.append(f"| {r['cell_id']} | {r['score']:.3f} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                     f"| {r['games']} | {r['elo']:+.0f} | {r['pred_lo']:.2f}–{r['pred_hi']:.2f} | {star} |")
    return "\n".join(lines)


def two_by_two(stars: dict) -> str:
    budgets = sorted({k[1] for k in stars})
    roots = [r for r in ("vote", "subgame") if any(k[2] == r for k in stars)]
    cols = [(b, r) for b in budgets for r in roots]
    head = "| optimum | " + " | ".join(f"{b} {r}" for b, r in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    out = [head, sep]
    for axis, label in (("lambda1", "λ₁ (vision)"), ("lambda2", "λ₂ (exposure)")):
        infos = sorted({k[3] for k in stars if k[0] == axis})
        for info in infos:
            cells = []
            for b, r in cols:
                st = stars.get((axis, b, r, info))
                if not st:
                    cells.append("—")
                    continue
                ci = f" [{st['ci95'][0]:.2f}, {st['ci95'][1]:.2f}]" if st["ci95"] else ""
                cells.append(f"{st['lambda_star']:.2f}{ci}" + (" (flat)" if st["flat"] else ""))
            name = label + (f", {info}" if axis == "lambda1" and len(infos) > 1 else "")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def update_readme(block: str):
    p = ROOT / "README.md"
    text = p.read_text(encoding="utf-8")
    b, e = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"
    if b not in text or e not in text:
        print("README markers missing; not updating", file=sys.stderr)
        return
    pre, rest = text.split(b, 1)
    _, post = rest.split(e, 1)
    p.write_text(pre + b + "\n" + block + "\n" + e + post, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--no-readme", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    results = Path(args.results)
    plots = results / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    rows = load_rows(results)
    cv = curves(rows)
    stars = {k: lambda_star(pts, n_boot=args.boot) for k, pts in cv.items()}
    files = []
    for info in sorted({k[3] for k in cv if k[0] == "lambda1"}):
        f = plot_curves(cv, "lambda1", info, plots, stars)
        if f:
            files.append(f)
    f = plot_curves(cv, "lambda2", "count", plots, stars)
    if f:
        files.append(f)
    logs = log_analyses(results, plots)

    with open(results / "lambda_star.json", "w") as f:
        json.dump({"|".join(k): v for k, v in stars.items()}, f, indent=1)
    with open(results / "log_analyses.json", "w") as f:
        json.dump(logs, f, indent=1)

    block = []
    if rows:
        block += ["### Cells", "", results_table(rows, stars), "",
                  "### λ* across (budget × root rule) — the 2×2", "",
                  two_by_two(stars), ""]
    if files:
        block += ["### Plots", ""] + [f"![{f}](results/plots/{f})" for f in files] + [""]
    if logs:
        block += ["### Secondary analyses (from logs)", "",
                  f"- agent decisions logged: {logs['agent_decisions']}",
                  f"- overflow rate by k: {logs['overflow_rate_by_k']}",
                  f"- time per move by k (mean / p95 / max s): "
                  + ", ".join(f"k={k}: {v['mean']:.2f}/{v['p95']:.2f}/{v['max']:.2f}"
                              for k, v in logs['time_s_by_k'].items()),
                  f"- mobility confound, corr(Δvision, engine score of chosen move) at λ=0 by k: "
                  f"{logs['mobility_confound_corr_by_k']}",
                  f"- truth-in-sample by ply bucket: {logs['truth_in_sample_by_k']}",
                  f"- truth-in-belief by ply bucket: {logs['truth_in_belief_by_k']}", ""]
    text = "\n".join(block) if block else "*(no results yet)*"
    print(text)
    if not args.no_readme:
        update_readme(text)


if __name__ == "__main__":
    main()
