# 03 — Simulator and analytics

## Purpose

Reconstruct the generator, estimate the payout function, and compute expected value and
profitability under explicit assumptions. Every output states its config and seed.

## Generator hypotheses

The board is generated on the first click; 8 or 9 mines; 3 cells are guaranteed clear. Candidate
models, fit against observed final boards:

- **H1 — random clear set.** Pick 3 distinct clear cells uniformly from 28; place `M` mines
  uniformly among the other 25; the first click is one of the clear cells.
- **H2 — local clear set.** The first click and cells adjacent to it (or a fixed subset) are
  clear; place mines uniformly among the rest.
- **H3 — mixed / weighted.** Clear cells and mines follow a non-uniform distribution (e.g.,
  corners favored); estimated from data.

Mine count prior: `P(M=8)`, `P(M=9)`, optionally conditioned on bet size. The prior is estimated
with Laplace smoothing and stored with the fitted model.

Fitting method: exact likelihood where feasible, otherwise approximate Bayesian computation
(ABC) or simulation-based comparison of summary statistics (mine-count distribution, degree
distribution, adjacency counts, corner frequencies). Report which hypotheses are rejected.

## Simulator

`simulate_game(generator, strategy, seed)` returns: outcome, opened cells, collected rewards,
mines, payout (via payout model), net.

Strategies:

- `CornerFirst` — first click uniformly among corners, then Bayesian-greedy: choose the hidden
  cell with the highest safe probability; ties by row-major order.
- `OptimalFirst` — choose the first click that maximizes simulated win probability; continuation
  uses Bayesian-greedy.
- `EVGreedy` — maximize immediate expected reward subject to survival; used for comparison.
- `RandomSafe` — baseline for sanity checks.

Monte Carlo runs are seeded and vectorized where possible. Default run: 20,000 games per
configuration for tests, 200,000 for reports (configurable). Report win rate, mean net, standard
error, and bootstrap CI.

KPI: expected net per game and per hour, using `games_per_hour` (default 20).

## Payout model

Inputs: `bet`, `mine_count`, `safe_opened`, `bags`, `diamonds`, `perfect_clear`, `outcome`.
Observed text may be gross or net (Q2).

`perfect_clear` means a win where every non-mine cell is in the `revealed` state (the player
opened all safe cells); `post_loss` cells never count. Developer-provided behavior to fit, not
assume: perfect clear grants an extra bonus, general gain was slightly increased, diamonds are
slightly rarer, and a diamond pays 16.7%–20% more than a bag.

Candidate models, compared by fit and residual structure:

1. **Multiplicative.** `payout = bet * (a + b * safe_opened + c * diamonds + d * bags +
   e * perfect_clear)`.
2. **Mine-adjusted.** Multiplicative with coefficients depending on `mine_count`.
3. **Table/multiplier.** Discrete multiplier lookup by opened-cell buckets; detect plateaus.
4. **Log-linear.** Fit `log(payout/bet)` on features when the relationship is not additive.

Constraints and checks:

- Diamond premium is an estimated coefficient in `[1.167, 1.20]` times the bag value; reject
  fits outside that range or explain the discrepancy.
- If data spans game versions, add a version or time indicator so the "general gain increased"
  change is not smeared into the coefficients.
- Bet is bounded to `[100, 30000]`; any policy (fixed or Kelly) is clipped to these bounds.
  All-in is impossible, which caps hourly variance and growth.

Method: ordinary least squares for linear candidates; robust standard errors; check R², residual
plots, and held-out error; prefer the simplest model that is not rejected. Report coefficients
with CIs and flag extrapolation beyond observed bets. Never report a formula without the sample
size and fit statistics.

## Statistics

- Descriptive distributions with bootstrap CIs: mine count (8 vs 9), diamond rate, rewards per
  game, bet sizes, payouts, and perfect-clear frequency.
- Hypothesis tests for Q1, Q4, Q5, Q7, Q9, Q10 with stated null and alternative.
- Profitability: `EV_game = E[payout] - bet` under the fitted payout model; `EV_hour = EV_game
  * games_per_hour`. If payout semantics remain unknown, present both gross and net scenarios.
- Sensitivity: results across bet policies (fixed vs fractional Kelly, clipped to
  `[100, 30000]`), games/hour, mine priors, and the diamond premium within `[1.167, 1.20]`.

## Reports

`niko report` produces Markdown plus PNG/SVG charts under `data/reports/<run_id>/`:

- findings summary with assumptions and caveats;
- mine/reward distributions;
- payout fit (observed vs predicted, residuals);
- win rate and EV by strategy;
- profit per hour with CI and sensitivity table.

The desktop Analytics screen renders the same data interactively. A run manifest stores the
input dataset hash, config, seed, and package version.

## Testing

- Unit tests for each payout parser and candidate model on synthetic data with known
  coefficients.
- Simulator determinism with fixed seed; statistical sanity (empirical frequencies converge to
  analytic probabilities on toy boards).
- Report generation from a small committed fixture dataset; no video required.
