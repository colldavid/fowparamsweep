# Is information already priced by sampled-world search? — a Fog-of-War chess experiment

A Fog-of-War (FoW, chess.com rules) chess bot built from scratch in Python, plus a
controlled hyperparameter sweep over two information-term weights. See `BRIEF.md`
(and `fowsweepmd.pdf`) for the full brief.

## Hypothesis (pre-registered, written before any runs)

Hand-written "information" corrections (a bonus for seeing more squares, a penalty for
being seen) are compensating for a **biased estimator**, not adding to the objective.
Deeper/wider search already prices the value of *our* information (we see the
consequences of not knowing: we walk into hidden pieces), so the optimal weight on a
"vision" term should shrink toward zero as search budget grows. But no amount of search
prices the value of *the opponent's* ignorance, because the engine never simulates an
ignorant opponent — so the optimal weight on an "exposure" term should stay positive
with depth and only fall when the root decision explicitly models what the opponent can
see.

### Pre-registered 2×2 prediction

|                       | more search budget | opponent-view root rule |
|-----------------------|--------------------|-------------------------|
| λ₁ (vision) optimum   | **falls toward 0** | roughly unchanged       |
| λ₂ (exposure) optimum | **stays positive** | **falls toward 0**      |

The deliverable is the measured Elo-vs-λ curves across (budget × root rule), with CIs,
plus a short write-up saying whether the 2×2 held. A flat curve everywhere is also a
valid result (and has 25 years of company); the point is to measure it properly.

## Exact term definitions

All computed **per sampled board**, from our color's point of view, after applying the
candidate move unless stated. All terms enter in **potential form**: Φ(after) − Φ(before)
on the same board, so a move is credited only for *changing* vision/exposure, never for
the level.

- `vision_count(board, color) = |visible_squares(board, color)| / 64`
- `exposure(board, color)` = Σ over our pieces standing on a square the **opponent** can
  see (`visible_squares(board, opponent)`) of value(piece)/total_own_value, with
  P=1, N=3, B=3, R=5, Q=9; the king counts as `king_value` (config, default 12).
- `shrinkage(move, sampled_boards)`: the expected fraction of the currently sampled
  boards that would be ruled out by the observation we would receive after `move`.
  For each sampled board b, o_b = observation(b after move, us); then
  `shrinkage = 1 − Σ_o p(o)²` where p(o) is the fraction of sampled boards producing
  observation o. (Entropy variant also implemented; quadratic is the default.)
  `shrinkage` is already a difference (board-independent per move).
- Evaluation of candidate move m on sampled board b:
  `v_b(m) = score_move(b, m, depth) + λ₁·info_b(m) − λ₂·(exposure(b after m) − exposure(b))`
  where `info_b(m)` is `vision_count(after) − vision_count(before)` for the count
  variant and `shrinkage` for the shrinkage variant. Config key `info_term: count | shrinkage`.

Note for the write-up: the count variant is nearly the classical engine "mobility" term;
Stockfish already pays ~3–8 cp per reachable square. Expect it to be the weaker, more
confounded variant.

## Grids and budgets

- Budgets: B1: k=32, depth=1 · B2: k=128, depth=1 · B3: k=128, depth=3
  (depth is the Stockfish search depth in `score_move`).
- Full grids: λ₁ ∈ {0, 0.05, 0.1, 0.2, 0.4} with λ₂=0; λ₂ ∈ {0, 0.05, 0.1, 0.2, 0.4}
  with λ₁=0. (Units: the evaluation is in [−1,1] win-ish units; vision is a fraction of
  64; exposure is a fraction of own material. If the whole effect is below 0.05 or above
  0.4, extend the grid and report the grid used.)
- Fun-size protocol (run first): budgets B1 and B2 only; roots vote and subgame;
  info_term = count only for λ₁ at first; λ grid {0, 0.1, 0.3} for each λ.
  16 cells × 200 games.
- A **cell** = (budget, root_rule, info_term, λ₁, λ₂). Each cell plays against the
  **reference** with the same budget, root_rule and info_term but λ₁=λ₂=0. Games are
  seat-swapped pairs with shared random openings. The cell's result is its score vs the
  reference (0.5 = no effect) with a bootstrap 95% CI.

## How to run

```bash
pip install -r requirements.txt
# Stockfish: set STOCKFISH=/path/to/stockfish (a binary in tools/stockfish/ is
# auto-discovered if present)
pytest tests/ -q                       # milestone unit tests
python harness/sweep.py --protocol fun # fun-size sweep -> results/results.csv
python harness/analyze.py              # plots + lambda* table -> results/plots/
```

Single ladder: `python harness/ladder.py --a configs/x.json --b configs/y.json --games 200 --tc 60+1 --workers 8`

Reproducibility: random seeds are fixed per game id; the referee's opening plies and the
bots' sampling are reproducible. Report in score and win probability; convert to Elo only
in the summary table.

## Milestone status (brief §5)

| # | milestone | acceptance | status |
|---|-----------|------------|--------|
| 1 | rules | `pytest tests/test_rules.py` | **green** (14 tests) |
| 2 | v0 bot + referee | 20 games, zero protocol errors | **accepted** — 20/20 adjudicated by the rules, no junk/timeouts |
| 3 | belief tracker | truth-in-belief 100% until first overflow; < 0.5 s/update at cap | **accepted** — 50 random-vs-random games: exact set 100% on 876 decision plies (sets up to 42k boards); cap=5000: 100% before overflow, 60 ms mean / 0.33 s max per update at cap, 0 updates over 0.5 s (`harness/belief_check.py`; needed the compiled core in `fow/fowfast.c` — pure Python was 2.6 s mean) |
| 4 | engine + vote agent (λ=0) | ≥ 85% vs greedy, ≥ 60% vs naive_stockfish, 100 games each at B1, never over `time_cap_s` | **accepted** — vs greedy 0.96 [0.92, 0.99], vs naive_stockfish 0.985 [0.96, 1.00]; all 200 games decided by the rules (no forfeits); think time mean 1.2 s / max 7.96 s under 12-game load with an 8 s cap (the guard truncated scoring on 0.4% of moves). A first run before the belief-repair fix had 8 agent forfeits in 100 games from empty-belief decisions; see DESIGN_DECISIONS. |
| 5 | terms | unit tests | **green** (5 tests) |
| 6 | ladder null test | 200 games same config / different seed → CI ∋ 0.5 | **accepted** — B1 vote (seed 11) vs B1 vote (seed 12): 0.5225 [0.455, 0.590], 103–3–94, all 200 games decided by the rules; mean 64 plies |
| 7 | subgame root | < 1 s/move overhead at k=128; ≥ 50% vs vote at B2 over 200 games | *(pending)* |
| 8 | sweep + analyze (fun-size) | results.csv, plots, README table, verdict | *(pending)* |

Measured per-move cost on the development machine (22 cores, Stockfish 19): a B1
decision (k=32, depth 1, ~1,000 engine evaluations) takes ~0.8 s unloaded; B2 about 4×.
This is engine-bound (~0.4 ms per depth-1 search, pipelined), above the brief's 0.15–0.4 s
expectation, so the local clocks are 90+1 (B1) and 300+4 (B2); the per-cell budget (k,
depth) is what is held fixed.

## Predicted score ranges (written before each run)

| run | predicted (before) | actual (after) |
|-----|--------------------|----------------|
| null test (same config, different seed), 200 games | CI contains 0.5 | **0.5225** [0.455, 0.590] ✓ |
| vote λ=0 at B1 vs greedy, 100 games | ≥ 0.85 | **0.96** [0.92, 0.99] |
| vote λ=0 at B1 vs naive_stockfish, 100 games | ≥ 0.60 | **0.985** [0.96, 1.00] |
| subgame vs vote at B2, 200 games | ≥ 0.50, under 1 s/move | *(pending)* |
| fun-size cells | small positive effect for λ₂ cells at B1, shrinking at B2 only for λ₁; flat is a valid outcome | *(pending)* |

## Results

*(generated by `harness/analyze.py` from `results/results.csv` and the game logs)*

<!-- RESULTS:BEGIN -->
*(no results yet)*
<!-- RESULTS:END -->

**2×2 verdict:** *(one paragraph with the numbers, written after the fun-size run.)*
