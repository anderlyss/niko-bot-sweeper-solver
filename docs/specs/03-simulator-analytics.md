# 03 — Simulator and analytics

## Purpose

Reconstruct the generator, estimate the payout function, and compute expected value and
profitability under explicit assumptions. Every output states its config and seed.

## Generator hypotheses

The board is generated on the first click; 8 or 9 mines; 3 cells are guaranteed clear. Candidate
models, fit against observed final boards:

- **H1 — random clear set.** Pick the first click uniformly from 28; the clear set is that cell
  plus 2 distinct cells chosen uniformly from the other 27; place `M` mines uniformly among the
  remaining 25.
- **H2 — local clear set.** The first click plus 2 of its orthogonal neighbours are clear
  (corners have exactly 2; edges/interiors choose 2 of 3–4); place mines uniformly among the
  rest.
- **H3 — mixed / weighted.** Clear cells and mines follow a non-uniform distribution (e.g.,
  corners favored); estimated from data.

Mine count prior: `P(M=8)`, `P(M=9)`, optionally conditioned on bet size. The prior is estimated
with Laplace smoothing and stored with the fitted model.

Fitting method: exact likelihood where feasible, otherwise approximate Bayesian computation
(ABC) or simulation-based comparison of summary statistics (mine-count distribution, degree
distribution, adjacency counts, corner frequencies). Report which hypotheses are rejected.

## Round flow

1. The player places a bet in `[100, 30000]` and makes the first click; the board is generated
   then and is always safe. Whether the first click opens one cell or the 3-cell clear area is
   configurable (Q13).
2. A safe click reveals the cell and adds its reward. If the cell number is 0, it flood-fills
   orthogonally: connected zero cells and their numbered border open automatically, and all
   auto-opened cells add rewards. After every click the player may cash out or continue.
3. **Cash-out:** the round ends and the accumulated rewards are paid; the stake is not returned.
4. **Bomb:** the round ends; the bet is lost and accumulated rewards are not paid.
5. **Perfect clear:** all safe cells are opened; accumulated rewards plus the perfect-clear
   bonus are paid. Flood-filled cells count as opened.
6. Net is `payout - bet`; cash-out pays accumulated only, bomb pays 0, perfect clear pays
   accumulated + bonus (Q2 resolved).

## Simulator

`simulate_game(generator, strategy, payout_model, seed)` returns: end reason (`bomb`,
`cash_out`, `perfect_clear`), opened cells, accumulated rewards, mines, payout, net, and whether
the round was a perfect clear. Every run is seeded and reproducible.

Strategies compose three independent policies:

- **First click:** `CornerFirst` (uniform corner) or `OptimalFirst` (chosen by simulation).
- **Continuation:** `BayesianGreedy` (highest safe probability, ties by expected reward then
  row-major), `EVGreedy` (highest immediate expected reward), or `RandomSafe` (sanity baseline).
- **Cash-out:** `NeverCashOut` (baseline), `CashOutAt(n)` (after `n` player-triggered safe
  clicks or opened cells, configurable), or `EVGreedy` (cash out when the current payout beats
  a one-step estimate of continuing). Cash-out is evaluated after each click and flood fill.

Monte Carlo runs are seeded. Use 1,000 games per configuration for fast tests and 20,000 for
reports; the count is configurable and every result records the seed and parameters. Report
end-reason rates, cash-out frequency, perfect-clear rate, mean opened cells, mean net, standard
error, and bootstrap CI.

KPI: expected net per game and per hour, using `games_per_hour` (default 20).

## Reward and payout model for simulation

The real payout function is fitted in stage 4. Until then, simulation uses an explicit,
configurable model:

- `cell_reward = fixed_component + bet_fraction * bet`, multiplied by the diamond premium for
  diamonds. Both components are configurable because the split is unresolved (Q14).
- Diamond probability is configurable and slightly below the bag rate; the diamond premium is
  constrained to `[1.167, 1.20]`.
- Accumulated rewards are the sum of revealed cell rewards (including flood fill).
- Cash-out pays accumulated; perfect clear adds a configurable fixed + bet-fraction bonus; a
  bomb pays 0.
- Every simulation result records the full reward/payout config so results are reproducible.

## Payout model

Inputs: `bet`, `mine_count`, `safe_opened`, `bags`, `diamonds`, `perfect_clear`, `end_reason`,
`accumulated`. Observed text may be gross or net (Q2).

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
  game, bet sizes, payouts, opened cells, end-reason rates (bomb/cash-out/perfect clear), and
  cash-out timing.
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
  analytic probabilities on toy boards); flood fill opens exactly the connected zero region and
  its numbered border; cash-out, bomb, and perfect-clear end reasons all reachable and correctly
  accounted.
- Report generation from a small committed fixture dataset; no video required.
