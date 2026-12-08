# Design decisions

Interpretations, deviations, and engineering choices made while implementing the brief
(`fowsweepmd.pdf` / `BRIEF.md`). Anything the brief pins down exactly is not repeated here.

## Rules (`fow/rules.py`)

- **Visibility = union of pseudo-legal destinations ∪ own squares.** A consequence worth
  knowing: knight and king destinations can never be fogged on the true board (their
  moves are unblockable / adjacent, and own-occupied squares are visible anyway). Only
  pawn pushes, slider paths, the queenside castle rook-path (b-file), and en passant can
  be *visible-board-legal but true-board-illegal*. The opponents' "safe move" filter and
  the referee's illegal-move handling are built on exactly this fact.
- **Castling is hand-generated** (rights + empty between-squares, attacks ignored),
  because python-chess's generator refuses to castle through/out of check even in its
  pseudo-legal move set. python-chess's own castling moves are stripped and replaced.
- **En passant visibility** ("that turn only") is implemented by clearing the ep square
  whenever visibility is computed for the side not to move, and adding the capturable
  pawn's square (the passed-through square is already a move destination).
- **`is_consistent` is the cheap per-square check from the brief**, not full observation
  equality. It is sound (never drops a truly consistent board) but slightly loose: e.g. a
  candidate board with an enemy piece on a fogged square diagonally in front of our pawn
  would actually have been visible. The spec chooses this deliberately for speed; the
  few impossible boards it admits only dilute the belief slightly.
- **No-legal-move positions** are essentially unreachable in real play (every capture is
  pseudo-legal), but `terminal()` implements the rule anyway and the test constructs an
  artificial boxed-king position.

## Belief (`fow/belief.py`)

- Boards are stored as tuples `(placement64, turn, castling_bitboard, ep_square|-1)` —
  never as live `chess.Board` objects. The ep component uses xfen semantics (set only if
  an enemy pawn could pseudo-legally capture) to maximize deduplication.
- **Expansion children are produced by direct placement surgery** (string edit handling
  ep/castling/promotion/rights) instead of `push()`/`pop()` — this and the early
  rejection are what keep the pure-Python update near budget. Surgery is verified
  equivalent to python-chess `push()` over ~25k random-game moves in
  `tests/test_belief.py` (this caught a real bug: capturing a king must also clear that
  side's castling rights, because `clean_castling_rights()` does).
- **Early rejection during expansion** uses the *next* observation: destination seen
  empty, capture of a piece we still see standing, source square still visibly occupied,
  visible piece-letter mismatch, and the ep-captured-pawn square still showing our pawn.
  Tests assert pruned+filter ≡ unpruned+filter.
- **Cap handling:** uniform subset via `rng.sample(sorted(keys), cap)` — sorting makes
  truncation deterministic under Python's randomized string hashing. `overflowed`
  latches forever once truncation happens (the belief is no longer guaranteed exact),
  and that latched value is what gets logged.
- `update_own_move` applies our move by surgery to all boards without per-board legality
  checks, except en passant: everything else our move touches is visible and therefore
  identical across consistent boards. An ep capture drops boards lacking the ep right —
  which is exactly the correct refutation.

## Determinism and truth-in-belief (`fow/agent.py` BeliefDriver, referee enrichment)

- Each bot derives **three independent RNG streams** from `(config.seed, game_seed)`:
  belief truncation, board sampling, and move mixing. The first two have a
  deterministic call pattern (one `sample()` per decision), so the referee can replay
  the belief **exactly** after the game from the logged observation stream and compute
  `truth_in_belief` / `truth_in_sample` without the bot leaking anything and without
  doubling belief computation during play. `BeliefDriver` is the single shared
  implementation of the update call-sequence used by both the live agent and the
  replayer, so they cannot drift apart. `game_seed` reaches the bot via the
  `FOW_GAME_SEED` env var, keeping the text protocol arena-shaped.

## Protocol deviations from the arena shape (`fow/protocol.py`, `harness/referee.py`)

- **`forced <uci>`**: random-opening plies are chosen by the referee, but a belief
  tracker must know its own moves, so the mover is told which move was made for it.
  Only the mover learns it; the opponent just sees the next observation.
- **`illegal` + retry (max 5)**: a bot can emit a move that is legal on its visible
  board but illegal on the true board (pawn push into fog, slider through fog). The
  chess.com UI simply refuses such moves; forfeiting on them locally would inject
  forfeit noise that *correlates with the vision term* (λ₁ changes how often bots poke
  at fog), confounding the sweep. So the referee rejects and the bot picks its
  next-ranked candidate. The agent also **refutes its belief** on rejection (keeps only
  boards where the move was illegal) — real information, as on chess.com. Rejections are
  logged and replayed by the enrichment.
- Both bots receive an observation every ply (mover and waiter), matching the arena's
  per-ply observation and giving the waiter's belief the post-own-move filter for free.
- Timeout/junk-line forfeits are protocol errors; illegal-move exhaustion is recorded
  as reason `illegal`, not a protocol error (relevant to the M2 acceptance criterion).
- SIGSTOP of the idle bot is skipped: Windows has no SIGSTOP. Local fairness comes from
  the per-cell fixed (k, depth) budget, not the wall clock.

## Engine scoring (`fow/engine.py`)

- The brief's rule exactly: make the move, then +1 if their king is gone, −1 if our king
  is attacked on the result (clairvoyant opponent), else `−clamp(tanh(cp/600))` with cp
  from the side to move (the opponent) at `depth`. MultiPV is never used on the
  pre-move position and `top_moves()` refuses any position with a king attacked.
- Mate scores use `mate_score=100000`, which tanh saturates to ±1 — no special casing.
- Engine death on a position python-chess/Stockfish consider invalid is caught, logged
  to stderr, scored as −1 (pessimistic), and the engine restarts. The score cache lives
  for one decision (`new_decision()` clears it) keyed by (position, move, depth).

## Terms (`fow/terms.py`)

- Exposure's denominator is **total own material including the king at `king_value`**,
  so the value is a fraction in [0,1] and a hidden queen contributes exactly 0 (unit
  test). Shrinkage is computed over the sampled boards where the candidate is legal and
  scaled by the legal fraction when added to the mean (illegal boards contributed −1 and
  no information).
- The chosen move's vision/exposure/shrinkage are logged **every move even at λ=0** —
  the λ=0 logs are what the mobility-confound correlation analysis needs. This is a
  constant per-move logging overhead paid equally by every cell, so it cannot bias the
  comparison.

## Vote root (`fow/agent.py`)

- Candidates are our pseudo-legal moves on the visible board (fog = empty, our castling
  rights taken from the belief, which all boards share), **plus en passant captures from
  any sampled board** — ep rights are not in the observation string, they live in the
  belief. A candidate illegal on a sampled board scores −1 there, per the brief.
- Candidate scoring order is shuffled per decision so that if the `time_cap_s` guard
  ever truncates scoring, the bias is random rather than systematically favoring
  a1-side moves. Softmax over the top `mix_topk` by `mix_temp`, never argmax.

## Subgame root approximations (`fow/agent.py _subgame`)

The brief's construction, with explicit caps to hold ~1 s/move at k=128 (all constants
at the top of `agent.py`):

- Infosets are keyed by the opponent's observation **merged across our top-8 moves** —
  that is the point of the rule (replies depend on what they would see, not on which
  move we actually made).
- Opponent action set per infoset: Stockfish MultiPV top-6 on a representative board;
  if MultiPV is forbidden (a king attacked) the fallback is captures ordered by victim
  value. Payoffs at fixed depth 1 regardless of cell depth, averaged over at most 2
  boards per (move, infoset) cell; a reply illegal on a board pays us +1 (their gamble
  failed). Solved with regret matching+ (800 iterations, average strategy); our move is
  sampled from the average mixed strategy.
- These caps (top-8 moves, top-6 replies, 2 boards/cell, depth-1 payoffs) are the knobs
  to loosen if the M7 budget allows; they under-approximate the matrix but keep the
  root rule's structure intact.

## Opponents (`harness/opponents/`)

- random/greedy restrict to **safe moves** — path and destination visibly empty, or a
  visible capture — which are guaranteed true-board-legal (see the visibility fact
  above), falling back to all visible-board moves only when no safe move exists. They
  deliberately never play en passant.
- naive_stockfish builds the fog-as-empty board; if the enemy king is fogged it parks
  one on the fog square farthest from our king so the position parses. Its moves may be
  true-board-illegal — that, and attacking a parked king, is *why* it is weaker than
  greedy, which is the sanity check the brief wants.

## Repo / environment

- Stockfish 19 lives in `tools/stockfish/` (gitignored; `fow.engine.find_stockfish()`
  checks `STOCKFISH`, then PATH, then `tools/`). Game logs under `results/*/games/` are
  gitignored (~50 KB each); summary CSVs and plots are committed.
- Windows notes: process spawning uses plain pipes + reader threads (no `select`), no
  SIGSTOP, and multiprocessing in the ladder uses spawn-safe entry points.
