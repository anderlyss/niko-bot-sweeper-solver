# 02 — Solver

## Purpose

Given a partially revealed board, compute exact mine probabilities per hidden cell, identify
guaranteed-safe and guaranteed-mine cells, and rank next clicks by survival probability and
expected value. No guessing presented as certainty.

## Input

`SolveRequest`:

- `board: Board` — cells marked `revealed` with known numbers, `hidden` otherwise
- `mine_count: int | None` — 8 or 9 when known; otherwise use a prior
- `mine_prior: tuple[float, float]` — `P(8), P(9)`, default estimated from data
- `reward_model: RewardModel | None` — mean reward per safe cell, bag/diamond mix
- `monte_carlo: MonteCarloConfig | None` — fallback bounds and seed

Flagged mines are not part of the live game state: bombs are hidden until a loss. The solver
therefore treats every non-revealed cell as potentially mined and only uses revealed numbers.

## Output

`SolveResult`:

- `safe_cells: list[CellCoord]` — probability 1.0
- `mine_cells: list[CellCoord]` — probability 1.0
- `probabilities: dict[CellCoord, float]` — mine probability per hidden cell
- `expected_rewards: dict[CellCoord, Decimal]` — safe probability × mean reward
- `best_click: CellCoord | None`
- `win_probability: float | None` — probability that a safe click exists, or simulation-based
- `solution_count: int` — number of consistent mine assignments (weighted if prior)
- `method: str` — `exact` | `monte_carlo`
- `seed: int | None`, `iterations: int | None`
- `elapsed_ms: float`

Ordering: safe cells first, then descending safe probability; ties broken by expected reward then
row-major order for determinism.

## Algorithm

1. **Normalize.** Mark known revealed cells; compute for each revealed cell the residual mine
   requirement `r = number - known_bombs_in_neighbors` (always `number` in live play).
2. **Propagate.** Apply subset rules on overlapping constraints; fix cells when a constraint is
   saturated (all mines) or zero (all safe). Iterate to a fixed point.
3. **Decompose.** Split remaining constraints into connected components over the frontier
   (hidden cells adjacent to at least one revealed cell). Free hidden cells that touch no number
   are not constrained except by the global total.
4. **Enumerate components.** For each component, enumerate assignments consistent with its
   constraints. Count by number of mines placed. Components are small; pruning keeps this fast.
5. **Combine.** Convolve component count vectors, then distribute the remaining mines among free
   cells with binomial coefficients. Enforce the global total. If `mine_count` is unknown, repeat
   for 8 and 9 and weight by the prior.
6. **Aggregate.** Sum weighted counts of assignments per cell to obtain mine frequencies; divide
   by total weight. Exact probabilities are rational ratios of counts.
7. **EV.** `expected_reward(cell) = P(safe) * mean_reward`; rank. A cell with `P(safe)=1` is a
   guaranteed safe click.
8. **Fallback.** If the frontier is too large for the configured budget, sample consistent
   assignments uniformly with a seeded RNG; report `method="monte_carlo"` and the iteration count.
   Never silently degrade: the result carries the method.

Correctness notes:

- Every consistent assignment is counted once; combinadic indexing and bitmasks avoid duplicates.
- Floating probabilities are derived from integer counts (or long integers) to avoid drift.
- Determinism: no time- or hash-order-dependent iteration; sort coordinates.

## EV and strategy boundary

The solver returns probabilities and per-cell expected reward. Multi-step strategy (information
value of a click, risk of losing the round) belongs to `simulator/strategy.py`. The UI may show
"best immediate click" from the solver, but full EV per game comes from simulation.

## Performance targets

- Typical mid-game board: under 200 ms for exact solve on a laptop.
- Worst case: bounded enumeration with a configurable node budget; switch to Monte Carlo only
  when the budget is exceeded, and expose it in the result.
- Pure functions; no global state; safe to call from UI worker threads.

## Testing

- **Brute force reference** on boards with ≤16 hidden cells: enumerate all mine placements,
  filter by constraints and total, compare probabilities exactly.
- **Golden boards**: hand-checked cases including corners, saturated constraints, overlapping
  subsets, disconnected components, free cells, and both 8 and 9 mines.
- **Property tests** (Hypothesis): random consistent boards from the generator; solver must
  agree with brute force and never mark a mined cell as safe.
- **Regression**: every bug found gets a failing test first.
- **Performance smoke**: a marked slow test asserts the budget is respected.
