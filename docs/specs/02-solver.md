# 02 — Solver

## Purpose

Given a partially revealed board, compute exact mine probabilities per hidden cell, identify
guaranteed-safe and guaranteed-mine cells, and rank next clicks by survival probability and
expected value. No guessing presented as certainty.

## Input

`SolveRequest`:

- `board: Board` — `revealed` and `post_loss` cells are known-safe constraints with known
  numbers; `bomb` cells are known mines; `hidden` cells are unknown. Live boards contain no
  bombs, but final loss boards do, so the solver supports both.
- `mine_count: int | None` — total mines in the round, including known bombs; 8 or 9 when known
- `mine_prior: tuple[float, float]` — `P(8), P(9)`, default estimated from data
- `reward_model: RewardModel | None` — mean reward per safe cell, from the bag/diamond mix
- `monte_carlo: MonteCarloConfig | None` — fallback bounds and seed

The solver never treats a hidden cell as known. Known bombs are fixed constraints and count
toward the round total; in live play there are none, and every non-revealed cell is potentially
mined.

## Output

`SolveResult`:

- `safe_cells: list[CellCoord]` — probability 1.0
- `mine_cells: list[CellCoord]` — probability 1.0, including known bombs
- `probabilities: dict[CellCoord, float]` — mine probability per hidden cell
- `expected_rewards: dict[CellCoord, Decimal]` — safe probability × mean safe reward; empty when
  no reward model is supplied
- `best_click: CellCoord | None`
- `best_click_survival: float | None` — highest safe probability among hidden cells; full-game
  win probability belongs to the simulator
- `solution_count: int` — exact: number of consistent mine assignments; Monte Carlo: number of
  accepted samples
- `mine_count_used: int | None` — the explicit total, or `None` when totals are prior-weighted
- `feasible_mine_counts: tuple[int, ...]` — totals that have at least one consistent assignment
- `method: str` — `exact` | `monte_carlo`
- `seed: int | None`, `iterations: int | None` — recorded fallback seed and accepted samples
- `elapsed_ms: float`

Ordering: safe cells first, then descending safe probability; ties broken by expected reward then
row-major order for determinism. An unsatisfiable board raises `UnsatisfiableBoardError`; it is
never silently reported as "no safe cells".

## Algorithm

1. **Normalize.** Fix known-safe cells (`revealed`, `post_loss`) and known bombs. For each
   known-safe cell compute the residual requirement
   `r = number - known_bombs_in_neighbors`. If `r < 0` or `r > hidden_neighbors`, the board is
   unsatisfiable. The remaining mine budget is `mine_count - known_bombs` (or 8/9 when the count
   is unknown).
2. **Propagate.** Apply subset rules on overlapping constraints; fix cells when a constraint is
   saturated (all mines) or zero (all safe). Iterate to a fixed point.
3. **Decompose.** Split remaining constraints into connected components over the frontier
   (hidden cells adjacent to at least one known-safe cell). Free hidden cells that touch no
   number are not constrained except by the global total.
4. **Enumerate components.** For each component, enumerate assignments consistent with its
   constraints. Count by number of mines placed. Components are small; pruning keeps this fast.
5. **Combine.** Convolve component count vectors, then distribute the remaining mines among free
   cells with binomial coefficients. Enforce the global total. If `mine_count` is unknown, repeat
   for 8 and 9 and weight by the prior.
6. **Aggregate.** Sum weighted counts of assignments per cell to obtain mine frequencies; divide
   by total weight. Exact probabilities are rational ratios of counts. Known bombs have
   probability 1.0; known-safe cells are not in the hidden probability map.
7. **EV.** `RewardModel` supplies `mean_bag`, `mean_diamond`, and `diamond_probability`;
   `mean_safe_reward = (1 - p) * mean_bag + p * mean_diamond`.
   `expected_reward(cell) = P(safe) * mean_safe_reward`. A cell with `P(safe)=1` is a guaranteed
   safe click.
8. **Fallback.** If the frontier exceeds the configured enumeration budget, sample consistent
   assignments with a seeded randomized search; report `method="monte_carlo"` and the iteration
   count. The result is approximate and must say so; never silently degrade.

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
  filter by constraints and total, compare probabilities exactly. Cover `post_loss` constraints
  and known `bomb` cells as well as live boards.
- **Golden boards**: hand-checked cases including corners, saturated constraints, overlapping
  subsets, disconnected components, free cells, both 8 and 9 mines, and unsatisfiable boards.
- **Property tests** (Hypothesis): random consistent boards from the generator; solver must
  agree with brute force and never mark a mined cell as safe.
- **Prior weighting**: with unknown `mine_count`, per-cell probabilities match the weighted
  sum of the 8-mine and 9-mine solutions.
- **Regression**: every bug found gets a failing test first.
- **Performance smoke**: a marked slow test asserts the budget is respected.
