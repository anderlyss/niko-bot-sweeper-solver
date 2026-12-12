# 03 — Simulator and analytics

## Purpose

Reconstruct the generator, estimate the payout function, and compute expected value and
profitability under explicit assumptions. Every output states its config and seed.

## Generator hypotheses

The board is generated on the first click; 3 cells are guaranteed clear. Historical boards have
8 or 9 mines. The 2026-12-07/08 live version had exactly 8 mines, but the 2026-12-10 version
returns to mixed 8/9-mine generation. Candidate models, fit against observed final boards:

- **H1 — random clear set (legacy).** Pick the first click uniformly from 28; the clear set is
  that cell plus 2 distinct cells chosen uniformly from the other 27; place `M` mines uniformly
  among the remaining 25.
- **H2 — local clear set (confirmed current/recorded).** The first click plus 2 of its
  orthogonal neighbours are clear (corners have exactly 2; edges/interiors choose 2 of 3–4);
  place mines uniformly among the rest. Four live screenshots, including three with only the
  automatic 3 cells open, all show this L-shaped set.
- **H3 — mixed / weighted.** Clear cells and mines follow a non-uniform distribution (e.g.,
  corners favored); estimated from data.
- **H4 — no four-in-a-row.** H2 clear set, but uniform mine placement is rejection-sampled until
  no orthogonal run of four or more mines exists. This was added after the sample showed zero
  4+ runs in 131 final boards; 3-runs and 3-of-4 2x2 blocks are also less frequent than uniform.
- **H5 — hardened anti-cluster (hard baseline).** H2 clear set, then rejection-sample uniform
  mine placements until both constraints hold: no orthogonal run of four mines, and no non-mine
  cell with 3 or 4 orthogonal mine neighbours. The 131 recorded video boards and the current
  live version are the hardened version; both constraints are confirmed (2539 safe cells, only
  numbers 0/1/2, zero four-runs). H4 is only the no-four-run proxy. A much older version, long
  before the recording, could show number 3; keep an explicit era switch instead of assuming H5
  for every historical board.
- **H6 — soft three-run anti-cluster (legacy refinement).** Every H5 hard constraint, with
  H5-valid placements accepted with probability `exp(-lambda * n3)` where `n3` is the number of
  orthogonal three-in-a-row mine windows (default λ=1.0). H6 is a statistical refinement, not a
  confirmed rule; λ=0 reproduces H5. On the verified 131 legacy boards H6 has distance 0.067
  (p≈0.89) versus H5 0.438, and is selected for legacy simulation while H5 remains the hard
  baseline.
- **H7 — safe-cell connectivity baseline.** H2 clear set, then uniform mine placement,
  rejection-sampled until every non-mine cell (numbered-safe and zero cells) belongs to one
  orthogonally 4-connected component. This is not era-specific: all 723 observed final boards
  (48 + 33 2026-12-11 mixed, 156 2026-12-07/08 8-mine, 486 legacy 9-mine) are connected, while
  uniform, H5 and H6 placements are connected only about 40–59% of the time. H7 is therefore a
  real generator constraint, but it does not fit mine density alone.
- **H8 — new-era mixed model.** H7 connectivity hard constraint plus a soft mine-edge dispersion
  penalty: a uniform H7-valid placement is accepted with probability
  `exp(-lambda_edges * E)`, where `E` is the number of unordered orthogonal mine-mine edges. It
  has no hard no-four-run or no-3-adjacent rule, so three-adjacent safe cells and rare four-runs
  remain possible, as the new boards require. It is a one-parameter statistical model, not a
  confirmed original algorithm; `λ_edges=0` reproduces H7. On the 103 2026-12-07 boards H8 has
  distance 0.187 (p≈0.49) while H7 has 1.340 (p≈0.00); on the combined 156 all-8 boards
  (2026-12-07 + 2026-12-08) H8 has distance ≈0.21 (p≈0.30) with `λ_edges=0.48`.
  The 2026-12-10 version returns to mixed 8/9-mine generation. On the 81-board 2026-12-11
  sample (48 eights, 33 nines) H8 is selected with **`λ_edges=0.05`** (distance 0.210, p≈0.69;
  H7 0.252, p≈0.54; H1-H6 rejected). The new eight-mine boards are **not** identical to the
  previous all-8 sample: mine edges and zero-adjacent safe cells are higher and isolated mines
  and mine components lower. A single low λ fits both totals; a count-specific λ improves the
  summary distance only marginally (best pair λ8≈0.15, λ9≈0.00) and is not justified by 48/33
  boards. `H8_ALL8_EDGE_LAMBDA=0.48` (2026-12-07/08) and `H8_LEGACY_EDGE_LAMBDA=0.45` (original
  coarse fit) are kept for reproducing historical artifacts; use `mine_prior=(1.0, 0.0)` for
  all-8 work.

The **era switch** is explicit. `legacy` compares H1–H6 and keeps H5/H6 selection; `new`
compares H1–H8 and selects H8 only when it improves on the H7 connectivity baseline. Legacy
summary distances exclude the connectivity components so older H5/H6 fits stay comparable; the
new era includes them. H8 must not be applied to the hardened-era recordings without approval.

The 2026-12-07 audit is reproducible with the historical `λ_edges=0.45` fit:

```bash
uv run niko generator-audit --jsonl data/games_2026-12-07.jsonl \
  --old-jsonl data/games_verified_final_2026-11-29.jsonl \
  --old9-jsonl data/games_2026-12-05_corrected.jsonl \
  --out data/reports/generator_2026-12-07 --seed 0 \
  --simulations 1000 --legacy-simulations 300 --soft-mine-edge-lambda 0.45
```

It writes `results.json` and `report.md` with the per-dataset feature tables and uncertainty,
hypothesis distances/p-values, selected parameters, and warnings. The 2026-12-08 refit audit uses
`--jsonl data/games_2026-12-08.jsonl --old-jsonl data/games_2026-12-07.jsonl` and
`--soft-mine-edge-lambda 0.48`; its richer `finetune.md`/`finetune.json` also record the lambda
grid, the negative H9/clear-set checks, and a synthetic live-belief calibration check.

The 2026-12-11 mixed refit is reproducible with the analysis script kept beside its artifact:

```bash
uv run python data/reports/generator_2026-12-11/build_audit.py
```

It writes `results.json` and `report.md` with the mixed prior, new8-vs-old8 and
new8-vs-new9 feature comparisons, the λ grid (per-count and mixed), the count-specific λ check,
and the H1-H8 comparison on all 81 boards. The `niko generator-audit` command remains the
8-mine/new-era structural audit; it filters to eight mines and is not a mixed-audit command.

Mine count prior: `P(M=8)`, `P(M=9)`, optionally conditioned on bet size. The prior is estimated
with Laplace smoothing and stored with the fitted model. The verified legacy sample has 81
nine-mine and 50 eight-mine boards; the corrected 486-board sample is all nine-mine and the
2026-12-07/08 sample is all eight-mine. The current 2026-12-11 sample has 48 eights and 33 nines;
its Laplace prior is `(49/83, 34/83) ≈ (0.590, 0.410)` with a raw P(8) Wilson 95% interval of
about 0.48–0.69. Comparisons use a forced `(1,0)` or `(0,1)` prior where the mine count is part
of the comparison design.

Fitting method: exact likelihood where feasible, otherwise approximate Bayesian computation
(ABC) or simulation-based comparison of summary statistics. The summary includes mine-count
prior, mine rate by cell degree, mine degree distribution, three-run rate, 3-of-4 2x2 block rate,
four-run rate, safe-cell number distribution / three-adjacent rate, adjacency edges, safe-cell
4-connected component count and isolated-safe rate, mine component/isolated-mine rates, and
first-click statistics when known. Generator fitting uses **all final boards with bomb cells**,
wins and losses, because the bot shows the whole board. Report which hypotheses are rejected.

On the legacy 131 boards, with H2, H5 has distance 0.438 (H4 0.661, H1 0.523, H2 0.755, H3
0.716) and H6 improves it to 0.067 (p≈0.89); H6 is selected for legacy simulation as a soft
statistical refinement while H5 remains the confirmed hard baseline. On the 2026-12-07 all-8
sample, H1–H7 are rejected (p≈0.00) and H8 is consistent (distance 0.187, p≈0.49), so H8 is
selected for the new era. These are summary-distance checks, not exact likelihoods; the original
algorithm and the first click remain unidentified.

## Round flow

1. The player places a bet in `[100, 30000]` and makes the first click; the board is generated
   then and is always safe. The first click opens all **3 guaranteed-clear cells**: the click and
   two orthogonal neighbours (H2); `SINGLE` is a legacy hypothesis only. Neither mode opens
   neighbours beyond the confirmed clear set.
2. A safe click reveals **only that cell** and adds its reward. There is no flood fill: a zero
   does not open connected zeroes or their border; every other cell must be clicked separately.
   After every click the player may cash out or continue.
3. **Cash-out:** the round ends and the accumulated rewards are paid; the stake is not returned.
   If accumulated < bet, the round is still a net loss, smaller than a bomb loss.
4. **Bomb:** the round ends; the bet is lost and accumulated rewards are not paid.
5. **Perfect clear:** all safe cells are opened; accumulated rewards plus the perfect-clear
   bonus are paid. There are no auto-opened flood-fill cells.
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
  a one-step estimate of continuing). Cash-out is evaluated after each click; there is no flood
  fill.

Monte Carlo runs are seeded. Use 1,000 games per configuration for fast tests and 20,000 for
reports; the count is configurable and every result records the seed and parameters. Report
end-reason rates, cash-out frequency, perfect-clear rate, mean opened cells, mean net, standard
error, and bootstrap CI.

KPI: expected net per game and per hour, using `games_per_hour` (default 20).

### Belief sampling, H6-aware play, and the oracle (Stages 5.8A/5.8B)

- **`H6BeliefSampler`** (5.8A) draws up to N unique complete H6 boards (default N=50) from the
  player-visible `Board` only. It never accepts a generated round or true mine set. A candidate
  first click is an opened cell; the sampled H2 clear set must be a subset of opened cells. A
  candidate is rejected when an opened cell is a mine or a known opened number disagrees with
  the sampled placement. Sampling is deterministic for a fixed RNG/seed. When the attempt budget
  is exhausted it returns the accepted particles, or an empty tuple when none were accepted; it
  never guesses. This sampler is retained behind `niko strategy --no-mcmc`.
- **`H6MCMCSampler`** (5.8B) is the default belief. It seeds one chain per feasible total (8 or
  9 mines) from the solver's `build_constraints`/`propagate`/`RandomSampler` machinery, never
  from a generated board. A proposal swaps one variable hidden mine with one variable hidden
  safe cell, preserving the total. It is rejected unless every opened number still matches and
  the H5 hard constraints hold (no orthogonal four-run, no safe cell with three or more adjacent
  mines); otherwise it is accepted with probability `exp(-lambda * (n3_new - n3_old))`. The
  stationary target is therefore

      P(mines) proportional to exp(-lambda * n3(mines))

  over visible-consistent, H5-valid placements with a fixed 8/9 total. Chains run a burn-in and
  then return `sample_count` states. Samples are split across feasible totals in proportion to
  the player's 8/9 prior; the per-total normalizers are not estimated, so this is the prior
  mixture, not exact posterior mine-count mass. The H2 clear-set/first-click prior is **not**
  separately modelled in this approximation. If no total can be seeded, the sampler returns an
  empty tuple and the policy falls back; it never guesses.
- **`H8MCMCSampler`** (5.15, mixed totals since 2026-12-11) is the new-era belief. It receives
  only the visible `Board`, conditions on every opened number and known bomb, and builds
  independent chains for every total with positive prior weight (8 or 9). Chains are seeded from
  the same `build_constraints`/`propagate`/`RandomSampler` machinery, rejecting seeds whose
  non-mine cells are not one 4-connected component (H7). A proposal swaps one variable hidden
  mine with one variable hidden safe cell and is rejected unless the opened numbers and H7
  connectivity still hold; otherwise it is accepted with probability
  `exp(-lambda_edges * (E_new - E_old))`, where `E` is the number of unordered orthogonal
  mine-mine edges. The stationary target is

      P(mines) proportional to exp(-lambda_edges * E(mines))

  over visible-consistent, H7-connected placements with a fixed total. Samples are split across
  totals in proportion to `mine_prior` (default `(49/83, 34/83)`); the per-total normalizers are
  not estimated, so this is the prior mixture, not exact posterior mine-count mass. The legacy
  H5 no-four-run and no-3-adjacent rules are deliberately **not** enforced, so the sampler
  allows the three-adjacent safe cells and rare four-runs observed after 2026-12-07. It drops the
  H2 clear-set/first-click prior and returns an empty tuple when no H7 seed can be found.
  `lambda_edges=0` reproduces the H7 baseline. The default `lambda_edges` is **0.05**;
  `H8_ALL8_EDGE_LAMBDA=0.48` and `H8_LEGACY_EDGE_LAMBDA=0.45` are historical all-8 fits.
  `mine_prior=(1.0, 0.0)` reproduces the all-8 behavior. `H8MCMCSample` accepts either total.
  The H6 sampler keeps its existing H5 target and is unchanged.
- **Probability smoothing.** `smoothed_mine_probabilities` applies a Beta prior with mean equal
  to the sampled hidden mine density and default strength 4.0. A cell seen safe in every particle
  gets a small positive mine probability instead of an overconfident 0%; strength 0 reproduces
  the raw frequency. With the default strength 4.0 and 200 samples, a cell that is safe in every
  particle is still shown at about 99%, not 100%. That figure is **conditional on H8 being the
  real generator**; a synthetic check (reveal 55% of a true H8 board, run the live belief) puts
  the actual mine rate of "<1%" cells at ~0.3%, so the live belief is not internally overconfident
  under H8. The 2026-12-08 audit treats a real-generator difference as the remaining explanation,
  not a sampler bug. `H6AwareGreedy` (`h6_bayesian_greedy`) chooses the hidden cell with the
  lowest smoothed mine probability, breaking ties by expected reward and then row-major order.
  It only reads `state.to_solver_board()`, never `state.generated`.
- **`H6EVCashOut`** (`h6_ev_cash_out`) uses the same H6 belief for both the best-click survival
  and the chance that the click is the last safe hidden cell, so the perfect-clear bonus is part
  of the continuation value. `CashOutAtValue(x)` adds a banked-value threshold on
  `cash_out_value / bet`; `CashOutAt` (opened-cell count) is unchanged.
- **`FullInfoSafe`** is an explicitly cheating continuation that reads the true mine set and
  opens only safe hidden cells. It exists only for the upper bound, never as a real policy.
- **`oracle_summary`** runs H6 with `FullInfoSafe` + `NeverCashOut`, producing a summary named
  `oracle_full_information`. Every round ends in a perfect clear with zero bombs.
- **`RoundState.clone()` / `clone_with_world()`** (5.8C) support PIMC simulation. `clone()`
  copies opened cells, accumulated value, clicks, and end state into fresh containers while
  sharing the immutable generated world. `clone_with_world(mines, hidden_rewards, rng=...)`
  keeps the actual opened cells and their actual rewards, requires the sampled mines to be a
  subset of the currently hidden cells, and samples hidden safe rewards from the reward config's
  diamond probability unless an explicit mapping is supplied. The cloned clear set is
  synthesized only to satisfy `GeneratedRound`; it is not a generative posterior. The method is
  a PIMC hook, never a way for normal policies to read the true mines.
- **`PIMCPolicy`** (5.8C) implements both `ContinuationPolicy` and `CashOutPolicy`, so the
  simulator consults one decision per move. It draws H6 MCMC particles from the visible board,
  ranks hidden cells by smoothed mine probability, evaluates the top N, and compares cash-out
  with each click. A click that is a mine in a sampled world is terminal with payout zero; a safe
  click clones that world, reveals the cell, and rolls out to the end with
  `BayesianGreedy` + `EVGreedyCashOut` (no nested MCMC/PIMC). The action with the best mean final
  net wins; ties prefer the safer click, then cash, then row-major order. When the sampler
  returns more particles than the K rollout worlds, all particles rank candidates and K worlds
  are thinned evenly for rollouts, reducing MCMC autocorrelation. Options are `worlds` (K),
  `actions` (N), and `max_rollout_steps`; a rollout that hits the step cap cashes out. The policy
  owns a seeded RNG and never reads `state.generated`.
- **`niko strategy --pimc`** adds `--pimc-worlds`, `--pimc-actions`, and `--pimc-max-steps`,
  prints the PIMC row and both headrooms (oracle - H6-aware, oracle - PIMC), and a final verdict
  category: positive, negative, or inconclusive from the 95% CI. The verdict caveat states that
  PIMC with greedy rollouts is not the exact optimal POMDP.

On the verified sample with 300 baseline/aware/PIMC simulations, 2,000 oracle games, 200 MCMC
samples, 200 burn-in steps, 8 PIMC worlds, 6 candidate actions, 24 rollout steps, and seed 0:
baseline -8,640/game, H6-aware -6,066/game, PIMC -18,512/game (95% CI -20,370 to -16,594; bomb
0.873, cash-out 0.033, perfect 0.093), oracle +29,339/game, headroom versus H6-aware +35,405/game
and versus PIMC +47,851/game. The MCMC-aware policy is better than the exact uniform-prior
baseline, but still negative. Its end-reason mix is very different: it continues more often (bomb
0.580, cash-out 0.240, perfect 0.180) than the baseline (0.187/0.797/0.017), trading a higher
bomb rate for more perfect clears. PIMC is more aggressive still: under the fitted payout model
early cash-out is very negative, so risk-neutral lookahead chases perfect clears and bombs more.
The verdict is **negative** for every legitimate policy. The oracle remains a hard upper bound,
not an achievable result. A 1,000-game rerun with the same settings (2,000 oracle games, 26m16s)
confirms it: baseline -8,906/game, H6-aware -8,045/game (95% CI -9,464 to -6,617), PIMC
-18,453/game (95% CI -19,478 to -17,364; bomb 0.874, cash-out 0.026, perfect 0.100), oracle
+29,339/game.

Those 5.8 runs used `CornerFirst`. The 5.9 first-click tournament finds that an edge start is
better under the same H6-aware policy; the Session benchmark is therefore the edge-start
−3,200/game target, not the old corner-first −8,000 target.


### First-click tournament (5.9, historical H6, 25,000 bet)

Every first click is safe by rule, so a first-click tournament measures the H2 clear-set and
continuation value, not click safety. The 28 positions reduce to eight orbits under horizontal
and vertical reflection. `niko first-click-tournament` simulates one representative per orbit with
the H6 generator, H6AwareGreedy, H6EVCashOut, 200 MCMC samples/200 burn-in, and parallel shards;
it writes `results.json` and `report.md`.

Two independent 2,000-game blocks per orbit (32,000 games total, bet 25,000, 20 games/hour) gave:

- corner −6,106/game (95% CI −6,813 to −5,399);
- edge −3,220/game (95% CI −3,593 to −2,846);
- interior −4,537/game (95% CI −4,974 to −4,100);
- edge − corner +2,886/game (descriptive 95% CI +2,086 to +3,686).

The edge class is robustly better than the corner; a single best edge cell is not established
because edge-orbit confidence intervals overlap. `(1,6)` belongs to the `(1,0)` edge orbit.
A plausible mechanism is information: a corner first click always reveals number 0 because both
orthogonal neighbours are cleared, while an edge click can reveal a 1 and identify a mine. The
result is model- and policy-specific, not an optimality proof.

### H8-aware 2026-12-07 strategy benchmark (5.15, historical 25,000 bet)

`niko h8-pilot` compares four policies on the same paired boards: H8-aware greedy/cash-out with
200 and 1,000 particles, and H8 EV action with 200 and 1,000 particles. It generates each board
once with H8 (`mine_prior=(1.0, 0.0)`, `soft_mine_edge_lambda=0.48`) at first click `(3,3)`,
replays every policy on that board, and shards the 2,000 boards across all CPU cores. The payout
model is `NEW_ERA_ALL8_REWARD_CONFIG`; historical bet 25,000; 20 games/hour. The H8-aware variants reuse
`H6AwareGreedy`/`H6EVCashOut`/`H6EVAction` with the `H8MCMCSampler`; the legacy H6 classes
remain available for historical boards. The benchmark sampler uses 200/1,000 samples, burn-in
500, thinning 5, and four chains; the live default is now H8-aware 200 with the same burn-in,
thinning, and chains.

> **Target note (2026-12-11).** The tables below are historical all-8 benchmarks. The
> 2026-12-10 version returns to mixed 8/9-mine generation and the H8 live defaults moved to
> `lambda_edges=0.05` with the mixed prior. The mixed payout refit and the mixed-era first-click
> tournament are now done, but the Session `TARGET_MEAN_NET` constant still holds the historical
> all-8 value until a dedicated target update. The tables in this subsection remain provenance
> and must not be presented as the current expected value.

Reproduce:

```bash
uv run niko h8-pilot --boards 2000 --out data/reports/strategy_h8_2026-12-07
```

Full 2,000-board paired run (seed 20,261,207; 16 workers; wall time 14m56s):

| Policy | Particles | Mean net/game | 95% CI | Net/hour | Paired Δ vs 200 | Δ 95% CI | Bomb | Cash-out | Perfect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H8-aware | 200 | **+4,704** | +3,761…+5,644 | +94,086 | 0 | — | 0.271 | 0.449 | 0.281 |
| H8-aware | 1,000 | **+5,207** | +4,312…+6,055 | +104,141 | +503 | −412…+1,431 | 0.227 | 0.498 | 0.276 |
| H8 EV | 200 | **+4,495** | +3,540…+5,370 | +89,897 | −209 | −1,199…+774 | 0.280 | 0.435 | 0.286 |
| H8 EV | 1,000 | **+4,552** | +3,665…+5,385 | +91,034 | −153 | −1,101…+797 | 0.245 | 0.476 | 0.279 |

All four policies have a positive mean with a 95% CI entirely above zero on this synthetic
paired benchmark, and the simpler H8-aware 200-particle policy is not beaten significantly by
the larger or EV variants. This is a model-derived result, not a live profitability proof: H8
and the all-8 payout are fitted statistical models, `(3,3)` was selected from an earlier
candidate search, the payout diamond multiplier rests on few winning diamonds, and the sampler
drops the H2/first-click prior. At that stage the live Solver default used the H8-aware
200-particle belief and the all-8 payout; it now uses the mixed 8/9 payout from the refit below.
The legacy H6 belief remains injectable for historical boards. Results and
the paired-round dump are written to
`data/reports/strategy_h8_2026-12-07/results.json` and `report.md` (git-ignored).

### H8 λ=0.48 live-target rerun (5.17, historical 25,000 bet)

Because the live default moved to `λ_edges=0.48`, the live variant was re-run alone on 2,000 fresh
H8 boards with the historical 25,000 bet, first click, payout, and rate (seed 20,261,207; 16
workers; 140.1 s):

```bash
uv run niko h8-pilot --boards 2000 --variants h8_aware_200 --first-click 3,3 \
  --bet 25000 --games-per-hour 20 --seed 20261207 --soft-mine-edge-lambda 0.48 \
  --out data/reports/strategy_h8_2026-12-08
```

| Policy | Particles | Mean net/game | 95% CI | Net/hour | Bomb | Cash-out | Perfect |
|---|---:|---:|---:|---:|---:|---:|---:|
| H8-aware | 200 | **+4,423.21** | +3,528.01…+5,379.10 | +88,464.14 | 0.279 | 0.436 | 0.285 |

The 95% CI is entirely above zero. This 25,000-bet rerun is historical provenance: its
`+4,423.21/game` value was the target before the 30,000 first-click tournament and is no longer
the current `TARGET_MEAN_NET`. The λ=0.45 table above remains the historical benchmark and its
`+4,704.31` value is also retired. As before, this is model-derived and in-sample, not a live
profitability proof. The refit only re-ran the live variant, so the 1,000-particle and EV
comparisons are not available at λ=0.48.

### Mixed-era H8 first-click tournament (30,000, current)

`niko first-click-h8-tournament` now defaults to the 2026-12-11 mixed refit: H8 with the Laplace
mine prior `(49/83, 34/83)`, `soft_mine_edge_lambda=0.05`, `NEW_ERA_MIXED_REWARD_CONFIG`, a
30,000 bet, and 20 games/hour. It screens all 28 individual cells with 300 paired games per cell
per strategy (`h8_aware_200`, `h8_ev_200`), ranks by the mean of the two strategy means with a
worst-strategy tie-break, and re-runs the top six at 2,000 paired games per cell per strategy.
Historical all-8 runs stay reproducible with explicit
`--mine-prior 1.0,0.0 --soft-mine-edge-lambda 0.48 --payout-mode all8`; only the tournament
defaults changed, the `niko h8-pilot` benchmark defaults remain the historical all-8 settings.

Reproduce with (all values are also the current CLI defaults):

```bash
uv run niko first-click-h8-tournament --games 300 --finalist-games 2000 --finalists 6 \
  --variants h8_aware_200,h8_ev_200 --bet 30000 --seed 20261208 \
  --mine-prior 0.5903614457831325,0.40963855421686746 \
  --soft-mine-edge-lambda 0.05 --payout-mode mixed \
  --out data/reports/first_click_h8_2026-12-11
```

The run used 16 workers and 16 shards per cell (seed 20,261,208); wall time was **4,065.8 s**
(screening 1,580.3 s, finalists 2,484.7 s). Screening selected `(1,3)`, `(2,4)`, `(1,2)`,
`(2,3)`, `(2,2)`, and `(0,3)`; five are interior cells and `(0,3)` is the only edge.

| Rank | Cell | Kind | Screening rank mean | Screening worst mean |
|---:|---|---:|---:|---:|
| 1 | (1,3) | interior | 5,941.99 | 5,367.19 |
| 2 | (2,4) | interior | 5,312.56 | 4,195.92 |
| 3 | (1,2) | interior | 5,218.81 | 5,163.23 |
| 4 | (2,3) | interior | 4,659.41 | 4,480.13 |
| 5 | (2,2) | interior | 4,013.63 | 4,001.87 |
| 6 | (0,3) | edge | 3,987.53 | 3,634.93 |

Finalist results at 2,000 games per cell per strategy:

| Cell | Policy | Mean net/game | 95% CI | Net/hour | Bomb | Cash-out | Perfect |
|---|---|---:|---:|---:|---:|---:|---:|
| (1,3) | H8-aware 200 | **+4,856.27** | +3,899.11…+5,863.69 | +97,125.45 | 0.209 | 0.541 | 0.249 |
| (1,3) | H8 EV 200 | **+5,053.06** | +4,088.77…+6,083.40 | +101,061.14 | 0.212 | 0.536 | 0.251 |
| (2,4) | H8-aware 200 | +4,306.58 | +3,269.96…+5,267.56 | +86,131.66 | 0.209 | 0.544 | 0.247 |
| (2,4) | H8 EV 200 | +3,959.64 | +3,016.85…+5,010.01 | +79,192.89 | 0.215 | 0.545 | 0.239 |
| (1,2) | H8-aware 200 | +3,620.14 | +2,644.68…+4,580.86 | +72,402.79 | 0.214 | 0.548 | 0.237 |
| (1,2) | H8 EV 200 | +3,396.47 | +2,454.22…+4,380.81 | +67,929.38 | 0.216 | 0.549 | 0.235 |
| (2,3) | H8-aware 200 | +4,687.66 | +3,701.34…+5,680.05 | +93,753.14 | 0.213 | 0.539 | 0.247 |
| (2,3) | H8 EV 200 | +3,956.44 | +2,908.79…+4,930.89 | +79,128.76 | 0.233 | 0.531 | 0.236 |
| (2,2) | H8-aware 200 | +4,031.39 | +3,058.70…+5,008.19 | +80,627.74 | 0.221 | 0.542 | 0.237 |
| (2,2) | H8 EV 200 | +3,309.87 | +2,314.54…+4,243.53 | +66,197.39 | 0.231 | 0.542 | 0.227 |
| (0,3) | H8-aware 200 | +3,685.69 | +2,787.69…+4,653.12 | +73,713.80 | 0.185 | 0.615 | 0.200 |
| (0,3) | H8 EV 200 | +3,189.33 | +2,256.34…+4,150.96 | +63,786.53 | 0.193 | 0.616 | 0.192 |

Both strategies' best finalist cell is `(1,3)`: H8-aware 200 at +4,856.27/game and H8 EV 200 at
+5,053.06/game. All finalist means are positive, but the cell and strategy intervals overlap and
the screening leader did not necessarily win; this is a model-derived, in-sample ranking, not a
live profitability guarantee. The `TARGET_MEAN_NET` constant has **not** been switched yet; it
remains the historical all-8 value until a dedicated Session-target update. Results and the
full 28-cell table are in
`data/reports/first_click_h8_2026-12-11/{results.json,report.md}` (git-ignored).

### Historical all-8 first-click target (30,000, stale after 2026-12-10)

The old `TARGET_MEAN_NET` value still in `ui/live_session.py` comes from the 2026-12-08
`first-click-h8-tournament`, which screened all 28 cells with 300 games per cell per strategy
(`h8_aware_200`, `h8_ev_200`) and re-ran the top six finalists at 2,000 games per cell per
strategy. It uses H8 with `soft_mine_edge_lambda=0.48`, the all-8 payout, a 30,000 bet, and 20
games/hour. The best finalist cell was `(3,3)` for both strategies; the H8-aware 200 result sets
the **stale** `TARGET_MEAN_NET = 6,375.3740156525633160`:

| Policy | Cell | Mean net/game | 95% CI | Net/hour |
|---|---:|---:|---:|---:|
| H8-aware 200 | (3,3) | **+6,375.37** | +5,308.80…+7,556.13 | +127,507.48 |
| H8 EV 200 | (3,3) | +6,908.82 | +5,901.19…+8,041.21 | +138,176.44 |

This is model-derived and in-sample, not a live profitability proof; the screening leader
`(2,4)` did not win the finalist round and the finalist intervals overlap. Reproduce with:

```bash
uv run niko first-click-h8-tournament --games 300 --finalist-games 2000 --finalists 6 \
  --variants h8_aware_200,h8_ev_200 --bet 30000 --seed 20261208 \
  --mine-prior 1.0,0.0 --soft-mine-edge-lambda 0.48 --payout-mode all8 \
  --out data/reports/first_click_h8_2026-12-08
```

## Reward and payout model for simulation

The real payout function is fitted in stage 4. Until then, simulation uses an explicit,
configurable model:

- `cell_reward = fixed_component + bet_fraction * bet`, multiplied by the diamond premium for
  diamonds. Both components are configurable because the split is unresolved (Q14).
- Diamond probability is configurable and slightly below the bag rate; the diamond premium is
  constrained to `[1.167, 1.20]`.
- Accumulated rewards are the sum of revealed cell rewards; there is no flood fill.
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

1. **Interaction (primary diagnostic).** `payout ~ bet + bags + diamonds + perfect_clear +
   bet:bags + bet:diamonds + bet:perfect_clear`. This maps directly to fixed-plus-bet-fraction
   cell values and a fixed-plus-bet-fraction perfect-clear bonus.
2. **Base.** `payout ~ bet + bags + diamonds + perfect_clear`; misspecified when rewards scale
   with the bet, so it is a diagnostic only.
3. **Mine-adjusted.** Base plus `C(mine_count)`.
4. **Reduced.** `payout ~ bet + opened_safe + diamonds + perfect_clear`; bag baseline plus a
   diamond premium.
5. **Per-bet.** `payout/bet ~ bags + diamonds + perfect_clear`; reported as a diagnostic because
   its response variable is not comparable by BIC with payout models.

The **fitted per-bet model** from `fit_reward_config` is the model used for simulation. It has
two explicit **feature modes**; the mode is part of the fit result and the report manifest:

```
payout = bet * max(0, base + bag_fraction * (bags + diamond_multiplier * diamonds)
                      + perfect_bonus * perfect_clear
                      + mine9_bonus * [mine_count == 9])   # legacy and mixed modes
```

- **`legacy` (default).** Includes the `[mine_count == 9]` term and fixes
  `diamond_multiplier = 1.18` within `[1.167, 1.20]`. This reproduces the old hardened-era fits
  exactly, including the legacy all-9 datasets. The unconstrained per-bet bags/diamonds ratio is
  still reported as a diagnostic and warned when it leaves the band.
- **`all8`.** For the 2026-12-07 version, which always has eight mines. The nine-mine indicator
  is omitted because an all-zero column makes the design singular, and `mine9_bonus` is zero.
  The diamond multiplier is estimated as the ratio of the unconstrained diamond and bag
  coefficients because the new-era data reject 1.18. The constrained 1.18 alternative is still
  fitted and reported in `diamond_comparison`; the fit warns when the estimated multiplier
  conflicts with the developer's 16.7%–20% prior.
- **`mixed`.** For the 2026-12-10 era that again generates both eight- and nine-mine boards. It
  keeps the estimable `[mine_count == 9]` column and estimates the diamond multiplier from the
  data. The nine-mine term is support-gated: the fit keeps it only when its coefficient is
  positive, its robust (HC1) 95% interval excludes zero, and adding it does not worsen the
  payout-space RMSE relative to the nested model. Otherwise the selected config zeroes
  `mine9_bonus` and the `mine_nine` diagnostic still reports the raw coefficient, interval, and
  both RMSEs. If the column is constant (an all-8 or all-9 sample) the term is unidentifiable
  and is omitted with a warning. The `diamond_comparison`, diamond warning, and conditional
  1.18 alternative are the same as in `all8`, with the nine-mine column added when it is kept.

`base` may be negative because an early cash-out can pay less than the bet; it is paid on a
cash-out or perfect clear, never on a bomb. The nine-mine bonus is paid on a cash-out or perfect
clear; a bomb pays 0. The config also stores the observed diamond probability, estimated over
opened safe cells (the existing convention; the all-safe final-board rate is reported as a
caveat).

**All-8 fit (2026-12-07).** 103 games, exactly 8 mines: 53 non-bomb wins (39 cash-outs, 14
perfect clears) and 50 excluded bombs. Fitted with `feature_mode=all8`:

| Term | Value |
|---|---:|
| base bet fraction | −0.05030675 |
| bag bet fraction | 0.09356727 |
| diamond multiplier | **3.92293272** |
| diamond probability (all safe cells) | 0.01747573 = 36/2060 |
| diamond probability (opened, audit) | 0.01342282 = 16/1192 |
| perfect-clear bonus bet fraction | 0.13167075 |
| mine9 bonus | 0 (not modelled) |

The config uses the unconditional final-board safe-cell rate because the simulator samples every
safe cell when it assigns rewards (`generator.py`). The opened-cell rate is kept as a secondary
audit only: it is biased by the player's opening choices. Verified from the 103-game DB: 824
mines, 2884 total cells, 1192 revealed + 868 post-loss = 2060 safe cells, 36 diamonds; opened
safe cells are 1192 with 16 diamonds.

Fit statistics in payout space: R² 0.99983, RMSE 321.32, MAE 181.61. The unconstrained
diamond/bag ratio is 3.9229 with a seeded bootstrap 95% CI of 3.769–4.154; the constrained 1.18
alternative has R² 0.99146 and RMSE 2261.11. Only 13 diamonds occur in the winning rows, so the
multiplier is a small-sample estimate. The conflict with the documented 1.167–1.20 premium is a
real data finding, not hidden: the all-9 new-era fit is also near 4.0, while the legacy hardened
era was 1.18. The fitted all-8 config is stored separately as `NEW_ERA_ALL8_REWARD_CONFIG`;
`NEW_ERA_REWARD_CONFIG` (all-9) and the default legacy fit remain available and unchanged. The
all-8 config was the live default until the mixed-era refit below.

**Mixed 8/9 fit (2026-12-11).** 81 games, 48 eight-mine and 33 nine-mine: 44 non-bomb wins (31
eights, 13 nines; 17 perfect clears; 15 opened diamonds) and 37 excluded bombs. Fitted with
`feature_mode=mixed` and the all-safe diamond probability supplied:

| Term | Full model | Selected config |
|---|---:|---:|
| base bet fraction | −0.14890 | −0.08557 |
| bag bet fraction | 0.09488 | 0.09250 |
| diamond multiplier | 4.862 (unconstrained) | **4.9096** |
| diamond probability (all safe cells) | — | 0.01827347 = 29/1587 |
| diamond probability (opened, audit) | — | 0.02040816 = 15/735 |
| perfect-clear bonus bet fraction | 0.11988 | 0.10923 |
| nine-mine bet fraction | 0.06041 | **0 (omitted)** |

The full model's nine-mine coefficient is positive but not supported: its robust (HC1) 95% CI is
−0.00013 to 0.12094 (it includes zero), and adding the term worsens payout-space RMSE (349.84
versus 345.26 for the nested model). A bet-squared-weighted fit moves the coefficient to ≈0.003 (bet-weighted ≈0.022), so the
small unweighted signal is driven by low-bet rounding rather than a robust bonus. The selected
mixed config therefore zeroes `mine9_bonus`; the raw coefficient and interval remain in the
`mine_nine` diagnostic and the report. Diamond probability is the unconditional final-board
safe-cell rate, 29/1587 (1.8273%), because the simulator samples every safe cell; the opened
rate is a biased secondary audit. The mixed fit has R² 0.98905, RMSE 345.26, MAE 171.73; the
unconstrained diamond/bag ratio is 4.9096 with a seeded bootstrap 95% CI of 4.301–5.572, versus
the constrained 1.18 alternative R² 0.97175 and RMSE 554.43. Only 15 diamonds occur in the 44
winning rows, so the multiplier remains a small-sample estimate and conflicts with the
developer's 16.7%–20% premium (as the all-8 fit did). The selected config is stored separately
as `NEW_ERA_MIXED_REWARD_CONFIG` and is now the live Solver default; the legacy, all-8, and all-9
configs remain reproducible and unchanged.

Bomb rows are excluded from all fits because a bomb payout is zero by rule, not a cell-reward
formula; they are counted in `excluded_bomb_rows`. OLS candidates below are exploratory
diagnostics, not the simulation model. The report uses the observed modal bet when `--bet` is not
provided; the resolved bet is written to the manifest.

Constraints and checks:

- Diamond premium is estimated separately for the fixed and bet-scaled components; report both
  and warn when they disagree. In legacy mode reject values outside `[1.167, 1.20]` or explain
  the discrepancy; in all-8 and mixed modes report the constrained and unconstrained
  multipliers side by side and warn when the fitted value conflicts with the documented prior.
- In mixed mode, report the nine-mine coefficient and its robust CI even when it is omitted, and
  warn when it is unsupported or unidentifiable. Never present a forced non-zero mine9 bonus as
  a supported effect.
- If data spans game versions, add a version or time indicator so the "general gain increased"
  change is not smeared into the coefficients.
- Bet is bounded to `[100, 30000]`; any policy (fixed or Kelly) is clipped to these bounds.
  All-in is impossible, which caps hourly variance and growth.
- Warn when the sample is small relative to the number of estimated parameters; do not present
  unstable coefficients as conclusions.

Method: ordinary least squares for linear candidates; robust standard errors; check R², residual
plots, and held-out error; prefer the simplest model that is not rejected. Report coefficients
with CIs and flag extrapolation beyond observed bets. Never report a formula without the sample
size and fit statistics.

## Statistics

- Descriptive distributions with bootstrap CIs: mine count (8 vs 9), diamond rate, rewards per
  game, bet sizes, payouts, opened cells, end-reason rates (bomb/cash-out/perfect clear), and
  cash-out timing.
- Hypothesis tests for Q1, Q4, Q5, Q7, Q9, Q10 with stated null and alternative.
- Profitability: `EV_game = E[payout] - bet` under the fitted reward config; `EV_hour = EV_game
  * games_per_hour`. Observed profitability includes bomb rows; the fitted payout formula does
  not. If payout semantics remain unknown, present both gross and net scenarios.
- Fixed-bet simulation is the primary scenario. If no bet is supplied, the report uses the
  observed modal bet (ties use the median) and records it in the manifest. A continuous-Kelly
  helper exists, but dynamic Kelly sizing is not yet integrated into the report (see
  `IMPROVEMENTS.md`).
- On the 131-game sample with the modal 25,000 bet and 20 games/hour, observed play averages
  -12,481/game (-249,626/hour). After reward correction, manual verification, and the H6 soft
  generator, the best of the three seeded strategies is EVGreedyCashOut at about
  -8,906/game (-178,126/hour); all three remain negative. Treat this as a sample/model estimate,
  not a proof.
- Sensitivity: results across games/hour, mine priors, generator hypotheses, and the diamond
  premium within `[1.167, 1.20]`.

## Reports

`niko report` loads a JSONL or SQLite dataset and writes a Markdown report, PNG charts, and a
manifest under the requested output directory:

- executive summary with dataset size, reward-config fit, observed net/hour, and best strategy;
- dataset fingerprint, bet range, end-reason counts;
- fitted reward config (primary) and OLS diagnostics (exploratory), with warnings;
- generator hypothesis comparison (or an explicit "not enough data" note);
- observed profitability with bootstrap CI, simulated strategies with CI and net/hour;
- assumptions, caveats, and warnings.

Charts: observed net distribution, end-reason counts, observed-vs-predicted payout for the best
OLS diagnostic, and net/hour by simulated strategy. The manifest stores the dataset fingerprint,
config, seed, version, warnings, and files. Generator simulations use the selected hypothesis
unless the user explicitly overrides it. `niko report --generator-era new` switches the generator
comparison and simulation to H7/H8; the default remains `legacy` so old datasets keep H5/H6
selection and comparable distances. The desktop Analytics screen still calls the legacy
comparison. The dedicated `niko generator-audit` command writes the fuller structural audit
described above.

`niko report --payout-mode all8` fits the eight-mine reward model (and prints the constrained
vs unconstrained diamond diagnostic). `--payout-mode mixed` fits the mixed 8/9 model with the
support-gated nine-mine term and prints both the diamond and nine-mine diagnostics. The default
remains `legacy`, so old datasets and the desktop Analytics screen keep the old fit. The
reproducible 2026-12-07 payout artifact is:

```bash
uv run niko report --jsonl data/games_2026-12-07.jsonl \
  --out data/reports/payout_2026-12-07 --payout-mode all8 --generator-era new \
  --simulations 500 --seed 0
```

It writes `report.md`, `manifest.json`, and charts under `data/reports/payout_2026-12-07/`
(git-ignored). The reproducible mixed-era artifact uses a 30,000 bet, all-safe diamond
probability, the `new` generator era (H7/H8 comparison), and seed 0:

```bash
uv run niko report --jsonl data/games_2026-12-11.jsonl \
  --out data/reports/payout_2026-12-11 --payout-mode mixed --generator-era new \
  --bet 30000 --simulations 300 --seed 0
```

It writes `report.md`, `manifest.json`, and charts under `data/reports/payout_2026-12-11/`
(git-ignored). The Session target is **not** updated by this fit; it remains stale until the
mixed-era first-click tournament is run.

## Testing

- Unit tests for each payout parser and candidate model on synthetic data with known
  coefficients; physically valid feature rows (`bags + diamonds == opened_safe`; perfect clear
  only at a full clear). Synthetic all-8 rows must be singular in legacy mode but recover the
  known base/bag/perfect coefficients in all-8 mode without a nine-mine column; the legacy
  all-9 constants are a regression test. Synthetic mixed rows with a known nine-mine bonus must
  recover it in mixed mode when it is supported, and a no-effect sample must leave the config's
  nine-mine bonus at zero with an unsupported diagnostic. The legacy and all-8 fits are
  regression-tested as unchanged.
- Simulator determinism with fixed seed; statistical sanity (empirical frequencies converge to
  analytic probabilities on toy boards); a zero opens only itself, and `CLEAR_SET` opens exactly
  the 3 clear cells without neighbours; cash-out, bomb, and perfect-clear end reasons all
  reachable and correctly accounted.
- Report generation from a small synthetic fixture dataset (including no-payout and small-sample
  paths); no video required.
- CLI tests for analyze/report/solve on temporary JSONL/board files.
