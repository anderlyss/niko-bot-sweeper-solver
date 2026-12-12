# Plan

Small, reviewable stages. Each stage ends with a commit after user approval. Stages 1–4 do not
touch the video; stage 5 is blocked until the user provides the crop profile.

## Goals

Answer four questions with evidence:

1. Can a player be profitable in the long run, and at what currency/hour rate?
2. What is the mine spawn algorithm (8/9 mines, 3 clear cells, first-click generation)?
3. How is the payout computed from bet, opened cells, mines, and reward types?
4. What is the best strategy (first click and subsequent choices), and how much better is it
   than the "start from a corner" meta?

## Stage 0 — Bootstrap (current)

Repo skeleton, `AGENTS.md`, `PLAN.md`, specs, `README`, `IMPROVEMENTS`, license, `pyproject`,
lint/type/test config, pre-commit, CI (lint + types + tests). Git initialized locally.

**Acceptance:** `uv sync`, `ruff`, `mypy`, `pytest` pass; scaffold matches specs.

## Stage 1 — Domain and storage

Pydantic domain models (board, cell, game, payout observation), invariants, SQLAlchemy models,
Alembic initial migration, repository, decimal money serialization, provenance fields.

**Acceptance:** schema round-trips games without loss; unit tests cover validation, bet limits,
mine-count derivation, win/loss encoding, and decimal serialization.

## Stage 2 — Solver

Constraint propagation, frontier decomposition, exact probability counting with the global mine
total, per-cell safety/mine probabilities, EV ranking, recommendation API. Exact by default;
bounded Monte Carlo fallback.

**Acceptance:** matches brute force on small boards (property tests); golden boards; typical
solve under 200 ms; deterministic output.

## Stage 3 — Simulator

Generator sampling hypotheses (clear-cell placement, mine prior, first-click reveal mode), round
simulator with **single-cell reveals and no flood fill**, first click opening the 3 clear cells
(the click plus two orthogonal neighbours, H2), safe clicks, cash-out at any time, bomb loss,
and perfect-clear bonus. Strategy policies
(corner-first baseline, optimal Bayesian, EV-greedy) composed with cash-out rules (never, after
`n` safe cells, EV-based). Seeded Monte Carlo with end-reason rates, opened cells, net, and
confidence intervals.

**Acceptance:** reproducibility test with fixed seed; exact no-flood behavior on toy boards and
exactly 3 clear cells on `CLEAR_SET` with the H2 local shape; corner-first baseline reproduced;
cash-out, bomb, and perfect-clear paths all reachable and accounted correctly.

## Stage 4 — Generator fitting, analytics, and CLI reports

Fit generator hypotheses against observed boards (likelihood/ABC or summary statistics), payout
model candidates and regression, bootstrap CIs, mine-count/reward distributions, profitability
(EV/game, EV/hour at a configurable games-per-hour, default 20), Markdown + chart report, CLI
commands (`niko analyze`, `niko report`, `niko solve`). Fitting consumes parsed/observed boards;
until stage 5 it is validated on synthetic and fixture data.

**Acceptance:** synthetic recovery of the correct hypothesis; end-to-end report from
fixture/parsed data; every number traceable to a config and seed; CI runs fast fixtures.

## Stage 5 — Vision and ingest

Frame extraction/cropping via PyAV, board localization, cell/reward parsing, chat OCR for
header/wallet/player, association, deduplication, confidence scoring, calibration tooling, and
JSONL/DB persistence. Cell numbers are not OCR'd; final-board analytics do not need them.

**Status:** implemented and calibrated on the sample recording (crop confirmed; 131 validated
games; formal pipeline matches the exploratory dataset). A second, production-style
2026-12-07 recording is ingested with a distinct crop profile and 1.25x board geometry (103
validated games: 53 non-BOOM + 50 BOOM, all 8 mines); non-BOOM bets come from a local user
sidecar because the cumulative Wallet does not expose them. The manual-review queue/editor is
part of Stage 6.

**Acceptance:** calibration overlay on a real frame; parsed games match manual ground truth on a
small annotated subset; ambiguous cells flagged, not guessed. Met on the sample; see
`docs/specs/04-vision-ingest.md`.

## Stage 5.5 — Payout model correction (Stage 4 follow-up)

Real-data finding: the simulator's fixed-plus-bet-fraction reward config is misspecified. Replace
it with the per-bet model `payout/bet ~ base + bag_frac*(bags+1.18*diamonds) + perfect_bonus +
mine9_bonus`, derived from the 31 non-bomb wins, and use the observed modal bet for reports.
Update the simulator/report/CLI and add synthetic recovery tests. Do this before the desktop UI so
the Analytics screen does not present a known-wrong EV.

**Status:** implemented. The simulator supports per-bet base/mine9/perfect payouts; the report
fits the constrained per-bet model and uses the observed modal bet. On the sample, even the best
simulated cash-out policy remains negative.

**Acceptance:** per-bet model recovers a known synthetic config; real report uses the observed
bet; observed/simulated EV/hour is reproducible and caveated.

## Stage 5.6 — Generator pattern H4

Real-data finding: no final board has 4+ orthogonal consecutive mines; 3-run and 3-of-4 2x2
patterns are less frequent than uniform. Add H4 (H2 clear set + no-four-in-a-row rejection
sampling), extend generator fitting with line/block/adjacency statistics, use all final boards
with bombs (wins and losses), and let the report/simulation use the closed hypothesis.

**Status:** implemented. H4 was the best fit before H5 in the old H1-clear model; after H2 it is
0.661 and is not selected. Residual 3-run/2x2 suppression pointed to H5.

**Acceptance:** H4 invariant tests; H4 best on the sample before H5; real report/EV rerun with H4.

## Stage 5.7 — Current game rules correction and H5

User-confirmed corrections:
- No flood fill in any recorded/live round; opening a zero reveals only itself.
- The first click opens all 3 guaranteed-clear cells: the click plus two orthogonal neighbours
  (H2), confirmed by four live screenshots.
- The 131 recorded boards and current live version forbid any safe cell with 3+ adjacent mines
  (H5); an older version long before the recording could show 3. The no-4-run pattern (H4) is
  also present, so H5 is modeled as the H4 no-four-run rule plus no-3-adjacent.
- Live and recorded numbers: 0 none, 1 blue, 2 purple, 3 red; 3 is unused in the current version.

**Status:** implemented. No-flood and `CLEAR_SET` are in the simulator; H5 is implemented and
selected for the real report/EV; live and Analytics screens use the current rules. H5 is also
the closest summary fit after the H2 correction (0.438 vs H4 0.661); the residual
3-run/adjacency overproduction is documented, not hidden.

**Acceptance:** no-flood/CLEAR_SET/H5 invariant tests; H5 reproduces zero safe cells with 3+
adjacent and zero four-runs; report/simulation rerun with the current rules; docs consistent.

## Stage 5.7.1 — Clear-set H2 correction

Four live screenshots, three with only the automatic 3 open cells, show the clear set is the
first click plus two orthogonal neighbours. Replace the legacy H1 clear set with H2 in H4/H5,
make the current H5 config the default, and rerun the generator fit, report, and EV.

**Status:** committed in `a73d7a6`: H4/H5 use H2; H5 is closest (0.438) and selected. After the
reward-classification fix and manual verification of all 131 boards, the best H5 policy is
-7,619/game (-152,387/hour) at 25k/20 games/hour, still negative. Fast tests and mypy pass; the
H2 evidence is in `docs/specs/04`.

**Acceptance:** H4/H5 clear-set invariants; H2 screenshots reproduced as a rule; real report/EV
rerun; no H1 left in current generator docs.

## Stage 5.7.2 — Soft anti-cluster generator

H5 with H2 still produced too many 3-runs/2x2 triple-mine blocks and too few isolated pairs.
Add H6: every H5 hard constraint plus a soft acceptance penalty `exp(-lambda * n3)` for
orthogonal three-run mine windows. H6 is a statistical refinement, not a confirmed rule; H5
remains the hard baseline.

**Status:** implemented. With λ=1.0 and the observed mine prior on the verified 131 boards, H6
has summary distance **0.067** (p≈0.89) versus H5 **0.438**; H6 is selected for simulation.
Best H6 EVGreedy is -8,906/game (-178,126/hour) at 25k/20 games/hour, still negative. H5 stays
the hard rule; H6 is not claimed as the original algorithm.

**Acceptance:** H6 invariants; H6 only selected when it improves H5; λ=0 reproduces H5; report
and EV rerun; residual and data caveats visible.

## Stage 5.8 — Profitability under better play

Find a better non-cheating strategy and bound it: H5-aware belief, cash-out/lookahead policy
search, limited PIMC, full-information upper bound, and a clear positive/negative/inconclusive
verdict. This is the next analysis stage after the generator is as good as the data supports.

**5.8A status:** implemented an H6-aware particle belief (`H6BeliefSampler`,
`H6AwareGreedy`) that uses only the visible board, a full-information oracle (`FullInfoSafe`,
`oracle_summary`, `oracle_full_information`), and `niko strategy`. On the 131-board sample the
baseline is about -8,640/game, H6-aware -11,688/game, and the oracle +29,339/game (headroom
+41,026/game at 25k/20 games/hour, 300 baseline/aware sims, 2,000 oracle games, 50 particles,
seed 0). Naive rejection PIMC exhausts late in a round; the belief policy is legitimate but
weak.

**5.8B status:** replaced the default belief with `H6MCMCSampler`, a Metropolis-Hastings chain
over visible-consistent H5 placements weighted by `exp(-lambda * n3)`, seeded from the solver's
constraint machinery. Added Beta-smoothed probabilities, `H6EVCashOut` (belief-based survival
plus perfect-clear chance), `CashOutAtValue`, and `niko strategy --mcmc-samples/--mcmc-burn-in/
--no-mcmc/--cash-out-value`. With 300 baseline/aware sims, 2,000 oracle games, 200 samples,
200 burn-in, seed 0: baseline -8,640/game, H6-aware -6,066/game, oracle +29,339/game, headroom
**5.8C status:** implemented `RoundState.clone()`/`clone_with_world()` and `PIMCPolicy`, a
literal PIMC/lookahead policy that compares cash-out with the top-N clicks over K thinned H6
MCMC worlds, rolling out safe clicks with `BayesianGreedy` + `EVGreedyCashOut`. Added
`niko strategy --pimc/--pimc-worlds/--pimc-actions/--pimc-max-steps` and a final verdict
category. Final 300-game run (8 worlds, 6 actions, 24 rollout steps, 200 samples, 200 burn-in,
2,000 oracle games, seed 0, 8m40s): observed -12,481/game, baseline -8,640, H6-aware -6,066,
PIMC -18,512 (95% CI -20,370 to -16,594; bomb 0.873, cash-out 0.033, perfect 0.093), oracle
+29,339, headroom vs H6-aware +35,405, vs PIMC +47,851. Verdict: **negative** for every
legitimate policy with a 95% CI; PIMC is not the exact optimal POMDP, and its risk-neutral
lookahead is more aggressive under the fitted payout model than the H6-aware one-step heuristic.
A 1,000-game rerun (same settings, 26m16s) confirms the verdict: baseline -8,906/game, H6-aware
-8,045 (95% CI -9,464 to -6,617), PIMC -18,453 (95% CI -19,478 to -17,364; bomb 0.874,
cash-out 0.026, perfect 0.100), oracle +29,339.


## Stage 5.9 — First-click tournament

All 28 first clicks are safe; the H2 clear-set location still changes expected net. Implemented
`niko first-click-tournament`: eight symmetry orbits, sharded across all cores, H6 generator,
H6AwareGreedy/H6EVCashOut, 200 MCMC samples/200 burn-in, JSON/Markdown output.

Two independent 2,000-game blocks per orbit (32,000 games total, bet 25,000, 20/hour):
corner −6,106, edge −3,220, interior −4,537 per game; edge − corner +2,886 (descriptive 95% CI
+2,086 to +3,686). Edge is better; the exact best edge cell is not established. `(1,6)` is in the
edge class. The Session target changes from the corner-first −8,000 to the edge-start −3,200.

## Stage 5.10 — POMCP research prototype

Implemented a minimal Python POMCP policy (`simulator/pomcp.py`) as a testable research hook:
particle belief from the visible board, UCT over click/cash-out, BayesianGreedy/EVGreedyCashOut
rollouts, fixed-seed determinism, no access to the true generated mines or rewards, and a
BayesianGreedy/EVGreedyCashOut fallback when no particles are available. Particles whose mine
total would change the visible cash-out value are filtered out. It implements both continuation
and cash-out protocols so `simulate_round` can evaluate it.

Tests cover cash-out dominance, perfect-clear preference, no-leak through a proxy state,
determinism, and a smoke round. `analytics/pomcp_pilot.py` and `niko pomcp-pilot` implement the
paired harness: one generated board is replayed by H6-aware and every POMCP budget, using the same
post-generation RNG state.

Pilot (300 boards, edge representative `(1,0)`, H6-aware 200/200 MCMC, POMCP 200 worlds):
H6-aware `−4,218/game`; POMCP 100 `−19,798`; POMCP 500 `−17,640`; POMCP 2,000 `−16,535`.
POMCP improved only 30/43/47 of 300 boards, never reached a perfect clear in this run, and was
slower (2.9/14.3/53.8 s per round). Paired deltas were about `−15.6k`, `−13.4k`, and `−12.3k`
against H6-aware. The go/no-go gate failed: no Numba rewrite or larger POMCP run is justified by
this prototype.

A follow-up 100-board micro-pilot added root action pruning to the 6 best H6 cells plus cash-out.
It improved POMCP 500 from about `−17.6k` to `−14.3k`, but H6-aware was `−2.68k`; the paired delta
was still `−11.6k` (95% CI `−17.0k` to `−6.2k`). This is also a no-go.

A 300-board run with top-N pruning and an H6-aware rollout (20 particles/20 burn-in) also failed:
H6-aware `−4,218`; POMCP 100 `−16,065` (paired `−11,847`); POMCP 500 `−16,610` (paired
`−12,393`). POMCP improved 65/52 of 300 boards, never reached a perfect clear, and still bombed
in 61–63% of rounds. The H6 rollout improved the cheap-rollout result but left a gap far above
the 5k stop line. No Numba rewrite is justified.

## Stage 5.11 — H6-aware EV v2

Implemented `H6EVAction`: one particle set per decision, per-cell one-step EV including the fitted
mean safe reward and perfect-clear bonus, and perfect-probability tie-breaking. Added
`particle_quality` diagnostics (unique mine sets, unanimous cells, mean mine probability).

Two paired 300-board blocks, edge `(1,0)`, 200-sample baseline vs EV with 200/1,000 particles:

| Block | H6-aware | EV 200 | EV 1,000 |
|---|---:|---:|---:|
| seed A | −4,218 | −1,940 | +536 |
| seed B | −5,572 | −3,060 | −2,582 |

Initial EV improved 75–86 of 300 boards and had paired deltas of roughly +2.3k to +4.8k, but the
absolute mean was positive only in the first block and the second block's paired CI crossed zero.

Sampler v2 added thinning=5, four chains, burn-in=500, and ESS/unique diagnostics. A reproducible
`niko h6-pilot` harness compares `h6_v2_200`, `h6_v2_1000`, `ev_200`, and `ev_1000` on the same
paired boards. Four 300-board blocks produced:

| Block | H6 v2 200 | H6 v2 1000 | EV 200 | EV 1000 |
|---|---:|---:|---:|---:|
| A | +2,551 | +2,264 | +2,036 | +2,611 |
| B | +1,779 | +1,305 | +841 | +1,445 |
| C | +777 | +1,550 | +1,726 | +2,216 |
| D | +1,370 | +106 | −209 | −733 |

H6-aware v2 at 200 particles was positive on all four blocks and is the simplest robust candidate.
EV was positive on three of four blocks at 1,000 particles and mixed at 200; it did not show a
stable advantage over H6-aware v2. Note that the H6-aware pair requests two particle sets per
decision (cash-out then continuation), while EV uses one; the comparison is therefore not
budget-equal. The sampler-improvement ablation used old-vs-new H6-aware on blocks A/B only.

Particle quality rose to ~187 unique / ESS 175 at 200 samples and ~928 unique / ESS 859 at 1,000;
the old sampler had ~85/447 unique. This is a strong research signal, but still not a live-policy
switch: all block-level absolute CIs include zero, the payout model is approximate, and the
candidate needs holdout/review. ## Stage 5.12 — H6 sampler holdout

Holdout blocks E/F/G used new 300-board seeds and the frozen candidate `h6_v2_200` plus the old
sampler as the paired baseline. No settings were changed after seeing the blocks.

| Block | old H6 | H6 v2 200 |
|---|---:|---:|
| E | −3,883 | −430 |
| F | −3,688 | +1,831 |
| G | −3,587 | +7 |

Pooled 900 boards: H6 v2 `+469/game`, 95% CI `−845…+1,752`; paired improvement vs old H6
`+4,189/game`, 95% CI `+2,620…+5,787`, 301/900 boards improved.

The sampler improvement is robust across all three holdout blocks, but the pre-registered
absolute-positive criterion failed: pooled mean is positive but its CI includes zero. H6 v2 is
not validated as a profitable/live policy. Next would be new real-game data and model-uncertainty
checks, not more tuning on these seeds.

POMCP remains no-go.


## Stage 5.13 — 2026-12-07-era generator (H7/H8)

The night-time live generator changed: safe cells with 3 adjacent mines returned, four-runs are
no longer absolutely forbidden (3 of 103 boards), and mine placement is more dispersed. Re-audit
the 103 all-8 production boards against the legacy 8-mine subset and the 486 all-9 sample, test
the H7 safe-cell connectivity hypothesis, and fit a new-era model without weakening the legacy
selection.

**Status:** implemented. H7 is universal in all 639 observed boards (safe cells always form one
4-connected component) while uniform/H5/H6 simulations violate it 41–59% of the time. H1–H7 are
rejected on the 103 new boards (p≈0.00); H8 (H7 connectivity + soft orthogonal mine-edge penalty
`exp(-0.45·E)`) is consistent (distance 0.187, p≈0.49) and selected. H8 allows the observed
three-adjacent safe cells and rare four-runs. Legacy datasets keep H1–H6 selection and their
comparison distances; the era is explicit (`--generator-era legacy|new`). `niko
generator-audit` writes `data/reports/generator_2026-12-07/results.json` and `report.md` with the
feature tables, hypothesis distances, parameters, and warnings. H8 is a one-parameter
statistical model, not a confirmed original algorithm.

**Acceptance:** H7/H8 invariant, determinism, observed-board-validity and era-selection tests;
legacy H5/H6 selection unchanged; audit artifact reproducible from fixed seeds; ruff, mypy and
the fast suite pass.

## Stage 5.14 — All-8 payout model (2026-12-07)

The live version always has eight mines, so the all-9 per-bet reward fit does not apply. Add an
explicit `legacy|all8` reward feature mode that omits the unidentifiable nine-mine column on
all-8 data, keep both old configs as legacy, fit the new all-8 config, and make the fit
reproducible from the report/CLI. Do not switch the live default in this stage.

**Status:** implemented. 103 games, 53 non-bomb wins (39 cash-outs, 14 perfect clears), 50 bombs
excluded. `fit_reward_config(..., feature_mode=all8)` gives base −0.05031, bag fraction 0.09357,
diamond multiplier 3.92293, diamond probability 0.01747573 (36/2060 all safe cells; opened
16/1192 is the secondary audit), perfect bonus 0.13167, mine9 bonus 0; R² 0.99983, RMSE 321.32,
MAE 181.61. The unconstrained diamond/bag ratio is 3.9229 (seeded bootstrap 95% CI 3.769–4.154)
versus constrained 1.18 with R² 0.99146 and RMSE 2261.11. Only 13 diamonds occur in the winning
rows, so the multiplier is a small-sample estimate that conflicts with the documented 1.167–1.20
premium but agrees with the all-9 new-era estimate near 4.0. `NEW_ERA_ALL8_REWARD_CONFIG` is
separate from `NEW_ERA_REWARD_CONFIG`; legacy and all-9 fits are unchanged. `niko report
--payout-mode all8` writes `data/reports/payout_2026-12-07/`.

**Acceptance:** synthetic all-8 recovery without a singular mine9 column; zero all-8 mine9 bonus
with Decimal money; legacy fit regression; diamond diagnostic and small-sample warnings; report
artifact reproducible; ruff, mypy, and the fast suite pass.

## Stage 5.15 — H8-aware belief and all-8 strategy benchmark (2026-12-07)

Implement an `H8MCMCSampler` belief for the new era and a paired benchmark. The sampler receives
only the visible `Board`, samples exactly eight mines, enforces H7 safe-cell connectivity, and
weights placements by `exp(-0.45·E)` over orthogonal mine-mine edges. It deliberately does not
apply the legacy H5 no-four-run/no-3-adjacent rules, reuses the solver constraint machinery and
shared pattern helpers, is deterministic with a seed, and returns empty rather than guessing.
The H6 sampler and live defaults are untouched. The benchmark reuses `H6AwareGreedy`,
`H6EVCashOut`, and `H6EVAction` with the H8 sampler and labels the results H8-aware.

`niko h8-pilot` generates each H8 board once (`mine_prior=(1.0, 0.0)`,
`soft_mine_edge_lambda=0.45`) at first click `(3,3)` and replays four policies on the same
boards: H8-aware 200/1,000 particles and H8 EV 200/1,000 particles. It uses
`NEW_ERA_ALL8_REWARD_CONFIG`, bet 25,000, 20 games/hour, shards across all CPU cores, and writes
`data/reports/strategy_h8_2026-12-07/results.json` and `report.md`.

**Status:** implemented and run (2,000 boards, seed 20,261,207, 16 workers, 14m56s wall). Mean
net/game: H8-aware 200 **+4,704** (95% CI +3,761…+5,644), H8-aware 1,000 **+5,207**
(+4,312…+6,055), H8 EV 200 **+4,495** (+3,540…+5,370), H8 EV 1,000 **+4,552**
(+3,665…+5,385). All CIs are above zero, but the 1,000-particle and EV variants are not
significantly better than H8-aware 200 (paired CIs include zero). This is a model-derived,
in-sample result: H8 and the all-8 payout are fitted, `(3,3)` was selected earlier, and the
sampler drops the H2/first-click prior. The live Solver is not switched.

**Acceptance:** H8 sampler no-leak/determinism/exactly-8/H7/3-safe-and-four-run/edge-direction/
empty-seed tests; H8-aware policy and benchmark tests; H6 tests unchanged; reproducible paired
artifact; ruff, mypy, and the fast suite pass.

## Stage 5.16 — Live H8-aware switch (2026-12-07)

Promote the H8-aware 200-particle policy to the live Solver now that the all-8 payout and
generator models exist. The live default must use `H8MCMCSampler` (200 samples, burn-in 500,
thinning 5, four chains, soft mine-edge λ=0.45) and `NEW_ERA_ALL8_REWARD_CONFIG`, report
`h8_mcmc`/`H8 MCMC`, and keep the exact 8-mine fallback. The H6 sampler, all-9 config, and legacy
1.18 fit stay available for historical boards and tests. The Session target moves to the
H8-aware 200 result from the paired benchmark.

**Status:** implemented. `ui.live_analysis` defaults to H8-aware 200 and the all-8 payout; the
Solver screen says `H8 MCMC`. The Session target was the exact λ=0.45 benchmark value
`+4,704.3126326490389600/game` at `(3,3)`, 25,000 bet, 20 games/hour; Stage 5.17 re-ran the live
variant at λ=0.48 and replaced it with `+4,423.2070112731222200/game`. Both remain model-derived
and in-sample.

**Acceptance:** H8 live defaults and all-8 payout tests; H8-aware probability/cash-out smoke and
exact-fallback regression; Session target/copy tests; ruff, format check, mypy, and the fast
suite pass.

## Stage 5.17 — H8 finetune on the 2026-12-08 sample

A new production sample (53 games in the first 32 seconds, all exactly 8 mines) arrived after
the developer said they "made some small changes to board generation again" and "just made every
opening more or less equal". The user reports live losses on cells the solver labels ~99% safe.
Re-audit the new sample against the previous 103 all-8 boards and the legacy eras, refit the H8
edge penalty, and test whether a new rule is warranted. This is generator/belief calibration, not
a payout/strategy run.

**Status:** implemented. The 53 new boards are consistent with H8: H7 holds 53/53; H1–H7 are
rejected and H8 is consistent on the new sample and on the combined 156 all-8 boards. The safe
cell, mine-edge, run, block, component, and row/column features are statistically
indistinguishable from the previous sample; the only near-significant shift is the safe-cell
adjacency profile, which moves *toward* H8, not away. A hard or soft five-run rule is not
supported (zero five-runs in 156 boards is not surprising under H8), and clear-set variants (H1,
uniform random 3, no clear set) fit worse. A finer λ grid on the combined sample puts the flat
minimum at 0.48–0.50; `soft_mine_edge_lambda` moves from 0.45 to **0.48**, with
`H8_LEGACY_EDGE_LAMBDA=0.45` kept for reproducing historical results. A synthetic check shows the
live H8 belief is not internally overconfident under H8 (actual mine rate of "<1%" cells is
~0.3%): the 99% label is model-conditional, so the live misses point to real-generator/model
uncertainty that final boards cannot identify, not to a detected new rule. The λ=0.45
`+4,704.31/game` Session target became stale; the live variant was then re-run alone at λ=0.48
(2,000 H8 boards, `(3,3)`, bet 25,000, 20/hour, seed 20,261,207, 16 workers, 140.1 s) and gives
**+4,423.21/game** (95% CI +3,528.01…+5,379.10; net/hour +88,464.14; bomb 0.279, cash-out 0.436,
perfect 0.285). `TARGET_MEAN_NET` and the Session copy/tests now use that value. The audit
artifacts are `data/reports/generator_2026-12-08/{results.json,report.md,finetune.md,
finetune.json}` and the benchmark is
`data/reports/strategy_h8_2026-12-08/{results.json,report.md}` (git-ignored). 53 boards is a small
sample; this is a minor refit, not a recovery of the original algorithm.

**Acceptance:** H8 default and live sampler default agree at λ=0.48; legacy λ=0.45 is retained and
tests cover both; H7/three-adjacent/four-run behavior is unchanged; the λ=0.48 live benchmark
sets `TARGET_MEAN_NET` and the Session copy/tests; focused and fast suites, ruff, format check,
and mypy pass; docs record the uncertainty and both benchmark artifacts.

## Stage 5.18 — Mixed 8/9-mine H8 generator/belief refit (2026-12-11)

The 2026-12-10 live version returns to mixed 8/9-mine generation. Re-audit the new 81-board
sample (48 eights, 33 nines), refit the H8 mine prior and edge penalty, and make the H8 belief
sample both totals without adding unjustified free parameters. This stage is generator/belief
only; payout fitting, first-click benchmarks, and the README overhaul are out of scope.

**Status:** implemented. H7 is universal (723/723 observed boards). The new eight-mine boards are
not identical to the previous all-8 sample on H8 features (higher mine edges and zero-adjacent
safe cells, fewer isolated mines and mine components), so the old `lambda_edges=0.48` is a
historical artifact. On the mixed sample H8 is selected with a single **`lambda_edges=0.05`**
(distance 0.210, p≈0.69; H7 0.252, p≈0.54; H1-H6 rejected). A count-specific lambda improves the
summary distance only marginally (best λ8≈0.15, λ9≈0.00) and is not adopted. The Laplace prior is
`(49/83, 34/83) ≈ (0.590, 0.410)`; raw P(8) is 48/81 with a Wilson 95% interval of about
0.48-0.69. `H8MCMCSampler` now samples both totals according to `mine_prior`, keeps
`(1.0, 0.0)` reproducible for legacy all-8 work, enforces visible numbers/bombs, H7, and the
soft edge target, and returns empty when no seed exists. `H8MCMCSample` accepts 8 or 9.
`H8_ALL8_EDGE_LAMBDA=0.48` and `H8_LEGACY_EDGE_LAMBDA=0.45` are preserved as legacy constants.
The live belief defaults to the mixed prior and λ=0.05; the exact fallback also considers both
totals. The all-8 payout config remains live for now and the old Session target is stale; both
are to be revisited in the next stages. Audit artifacts:
`data/reports/generator_2026-12-11/{results.json,report.md,build_audit.py}` (git-ignored).

**Acceptance:** mixed H8 sample/belief tests, prior/all-8 legacy tests, H7/edge/visibility/
empty-seed/determinism tests; H6 tests unchanged; ruff, format check, mypy, focused and fast
suites pass; docs record the mixed prior, λ=0.05, legacy constants, and the stale target.

## Stage 5.19 — Mixed 8/9 payout refit (2026-12-11)

The 2026-12-10 generator returns to mixed 8/9-mine boards, so the all-8 payout fit no longer
matches the live era. Refit the per-bet payout model on the 81-game 2026-12-11 sample, restore
the nine-mine term only if the mixed data support it, keep the legacy/all-8/all-9 models
reproducible, and switch the live Solver default to the new mixed config. This stage does not
rerun the first-click tournament or update the stale Session target.

**Status:** implemented. The 81 games contain 44 non-bomb wins (31 eights, 13 nines; 17 perfect
clears; 15 opened diamonds) and 37 bombs. A new `mixed` feature mode keeps the estimable
`[mine_count == 9]` column and the unconstrained diamond multiplier. The full model gives a
nine-mine bet fraction of 0.06041 with a robust (HC1) 95% CI of −0.00013 to 0.12094, but the
term worsens payout-space RMSE (349.84 vs 345.26) and a bet-squared-weighted fit gives ≈0.003 (bet-weighted ≈0.022), so the
fit does **not** support a non-zero bonus. The selected config zeroes `mine9_bonus` and keeps
the raw coefficient/CI in the `mine_nine` diagnostic. `NEW_ERA_MIXED_REWARD_CONFIG` (era="new")
is base −0.08557, bag fraction 0.09250, diamond multiplier 4.9096 (bootstrap 95% CI 4.301–5.572),
all-safe diamond probability 29/1587, perfect bonus 0.10923, mine9 0. Fit: R² 0.98905, RMSE
345.26, MAE 171.73; the constrained 1.18 alternative has R² 0.97175 and RMSE 554.43. The live
Solver default now uses the mixed config; `NEW_ERA_ALL8_REWARD_CONFIG`, `NEW_ERA_REWARD_CONFIG`,
and the legacy 1.18 fit are unchanged. `niko report --payout-mode mixed` reproduces the artifact
at `data/reports/payout_2026-12-11/` (30,000 bet, H8 era, seed 0; git-ignored). The Session
target remains the stale all-8 tournament value until the mixed-era first-click tournament.

**Acceptance:** mixed fit includes and, when supported, recovers the nine-mine column; a
no-effect sample returns a zero config bonus with an unsupported warning; legacy and all-8 fits
are unchanged; the live default uses the mixed config; diamond and nine-mine diagnostics are
reported; the mixed report artifact is reproducible; ruff, format check, mypy, focused tests,
and the fast suite pass.

## Stage 5.20 — Mixed 8/9 first-click tournament (2026-12-11)

Re-run the two-phase H8 first-click tournament for the current mixed 8/9-mine generator: all 28
individual cells at 300 paired games per cell per strategy, then the top six at 2,000 games per
cell per strategy, with bet 30,000, 20 games/hour, the `(49/83, 34/83)` prior, λ_edges=0.05, the
mixed H8 sampler, and `NEW_ERA_MIXED_REWARD_CONFIG`. Switch the tournament CLI/default config
from `(1,0)/0.48/all8` to the mixed values while keeping all-8 runs reproducible through explicit
`--mine-prior`, `--soft-mine-edge-lambda`, and `--payout-mode all8` options.

**Status:** implemented and run. The screened cells were ranked by the mean of the two strategy
means with the documented worst-strategy tie-break; the selected six were `(1,3)`, `(2,4)`,
`(1,2)`, `(2,3)`, `(2,2)`, and `(0,3)`. Both strategies' best finalist cell was `(1,3)`:
H8-aware 200 **+4,856.27/game** (95% CI +3,899.11…+5,863.69; +97,125.45/hour) and H8 EV 200
**+5,053.06/game** (+4,088.77…+6,083.40; +101,061.14/hour). The run used 16 workers, 16 shards
per cell, seed 20,261,208, and completed in **4,065.8 s** (screening 1,580.3 s, finalists
2,484.7 s). All finalist means are positive but the cell and strategy intervals overlap; this is
model-derived and in-sample. The Session target is deliberately unchanged in this stage and
remains the stale historical all-8 value. Artifacts:
`data/reports/first_click_h8_2026-12-11/{results.json,report.md}` (git-ignored). The 28-cell
screening table and full finalist dump are in the artifact.

**Acceptance:** mixed tournament defaults and historical all-8 overrides are tested; ranking and
seeded reproducibility behavior is unchanged; the 28-cell screening and 2,000-game finalist run
is reproducible from the documented command; ruff, format check, mypy, focused tests, and the
fast suite pass; docs record the results, caveats, and the still-stale Session target.

## Stage 6 — Desktop application

Sub-stages:

- **6A — shell and Import.** PySide6 window, navigation, theme, AppContext/DB wiring, video/crop/cuts
  import form, preview overlay, background ingest with progress/cancel, job history.
- **6B — Review, Verify, and Games.** Low-confidence review queue, editable board/fields,
  corrections audit, side-by-side source-frame/board Verify screen with verified marks, and a
  games table/filter/detail/export.
- **6C — Solver and Analytics.** Live screenshot/clipboard import and manual-number solver with
  probabilities/EV; the live/current rules (no flood, 3-clear first click, 0/1/2 digits,
  1 blue / 2 purple / 3 red for the old version); analytics charts with the H5/per-bet model.
- **6D — Settings and polish.** Data paths, crop profiles, theme, games/hour, simulation size,
  headless Qt tests.
- **6E — Live belief solver.** Use the then-current H6 MCMC belief for live probabilities and
  the best click, paint safe/bomb percentages and the best-click highlight on the board, add a
  debounced auto-solve option, and add manual bet/current-reward cash-out hints. Stage 5.16
  later promotes the H8-aware 200-particle belief to this default.
- **6F — Live session tracker.** Manual JSONL log of live rounds (bet, payout, action, advice,
  followed), a session summary with the sample 95% CI, net/hour from preferences, and the delta
  versus the H6-aware edge-start -3.2k/game target; persisted outside the verified game database.
- **6G — Live solver overlay.** Hide the main window and open a frameless always-on-top overlay
  at 60% opacity that captures the active screen, detects all live boards at the reference and
  1.25x scales, selects the lowest board, ignores its own painted board, OCRs Bet/Current Reward,
  auto-solves off the UI thread with backpressure, and positions right/left/clamped. An
  **Auto-position** toggle (default on) can be unchecked to drag the overlay freely while scans
  continue; re-checking snaps it back on the next board. Exit restores the main window.
- **6H — Live strategy selector.** Add a Solver dropdown for H8-aware 200/1,000 and H8 EV
  200/1,000, make the selected strategy drive manual solve, auto-solve, and the overlay, and
  show it in the overlay. H8 EV is the one-step `H6EVAction` value, not a POMDP; the default
  stays H8-aware 200 - implemented.

**Status:** 6A/6B implemented: PySide6 shell, navigation, themes, AppContext/DB wiring, Import
with preview/background ingest/job history, Review queue with source frame and editable board +
audit trail, Verify screen with side-by-side source/board comparison and verified marks, and a
Games table with filters/detail/JSONL export. 6C implemented: live screenshot/clipboard
detection, editable numbers, exact solver hints, and Analytics with the H5/H6/per-bet model.
6D implemented: local JSON preferences (atomic, tolerant of corruption), live theme
application to QSS and custom-painted boards, configurable Analytics/Review defaults, a
read-only Settings screen for data paths and crop profiles, and headless Qt tests. 6E
implemented: the live Solver paints `S`/`B` percentages on hidden cells with a distinct
best-click ring, debounces auto-solve after detection and edits, and shows an approximate
cash-out hint from manual bet/current-reward fields. Its belief is now the H8-aware 200-particle
MCMC default from stage 5.16 (the H6 belief remains injectable), with the exact fallback. The
manual E2E/packaging pass remains for stage 7. 6F implemented: a Qt-free live-session JSONL store
and summary (sample stderr, normal 95% CI, net/hour, delta vs the stage 5.16 H8-aware 200 all-8
target), a Session screen for manual logging/clearing, eight-screen navigation, and tests. The
target is model-derived, not a guarantee, and the session log is manual. 6G implemented: an
isolated `ui/live_scan.py` (Qt-free selection/geometry) and `ui/live_overlay.py` (frameless
always-on-top overlay plus one background scan worker) reuse the live-board detector and
`analyze_live_board`; multi-board and 1.25x detection were added without changing the
single-board API, the Bet/Current Reward OCR parser is conservative, and an Auto-position
checkbox lets the user drag the overlay freely when unchecked. 6H implemented: a
typed `LiveStrategy` selector (default H8-aware 200) drives manual solve, auto-solve, and the
overlay; H8 EV uses the one-step `H6EVAction` formula and the all-8 reward config, with a
highest-survival fallback when bet or current reward is missing; the overlay shows the selected
strategy and applies it on entry. Live QoL implemented: a single-entry, thread-safe
`LiveAnalysisCache` in `ui/live_analysis.py` reuses the H8 result only when the full visible
board (state, number, reward), Bet, Current Reward, and strategy match; capture/detection/OCR
still run every scan, unreadable `None` amounts cannot hit a numeric entry, and the cache is
cleared on enter/exit and strategy changes. The status appends `(cached)` to reused results.

**Acceptance:** full workflow possible in the app; headless Qt smoke tests; manual E2E checklist
passes.

## Backlog (after UI)

- **Old-era generator switch.** An older version allowed number 3; keep the version/era as an
  explicit config instead of assuming current H5 forever.
- **Soft anti-cluster model.** Promoted to Stage 5.7.2; see there.
- **Compare/verification tool.** Add a fast side-by-side source-frame vs board verifier for the 131 records, with next/previous and a verified marker.

## Stage 7 — Packaging and release

PyInstaller spec, Windows build on GitHub Actions, artifact upload, optional tag-based release,
version metadata, final docs and README screenshots.

**Status:** implemented: one-dir `packaging/NikoSweeper.spec`, Windows `package.yml` with
`--version`/`--smoke`, artifact zip and tag release, per-user `%LOCALAPPDATA%` runtime data,
committed icon, and `CHANGELOG.md` release notes. The Linux local build is heavy; the clean
Windows acceptance run is still pending.

**Acceptance:** `NikoSweeper.exe` runs on a clean Windows machine; release workflow documented.

## Stage 7.1 — Release/UI polish

Small follow-ups before the clean-machine pass:

- Enlarge the Review source-frame preview: a minimum height plus an expanding size policy so the
  evidence frame is readable at 1220x820 while the detail panel stays scrollable.
- Add a compact **Completed game** card to the Solver: final payout, outcome (cash out / perfect
  clear / bomb), explicit followed-advice dropdown (Not set / Followed / Not followed),
  `Set bomb`, and `Send to session`. Sending
  writes a `LiveSessionEntry` to `data/live_session.jsonl` with advice from the current solve
  (`Cash out`, `Click (c,r)`, or `No analysis`); the Solver never navigates away.
- Use the committed `packaging/app_icon.ico` (source PNG `packaging/app_icon.png`) for the
  executable and bundle the PNG for the Qt window/taskbar icon. Keep a default fallback when
  the binary icon is absent.
- Add `CHANGELOG.md` release notes and attach them to the tag release from the Windows workflow.

**Status:** implemented. Tests cover the Review frame construction, every Solver→Session path
(bomb, cash-out, invalid input, advice, followed flag, Session screen reload), and the spec
builds without an icon.

**Acceptance:** ruff/format/mypy and the fast (non-slow, non-vision) suite pass; the Review
layout remains usable at 1220x820; Solver logging is validated at the UI boundary.

## Known blockers and open questions

- Only final boards are visible; per-click historical decisions cannot be evaluated. The solver
  is used interactively and in simulation.
- Payout semantics are confirmed for the test environment (balance reset to the bet; cash-out
  pays accumulated only; bomb pays 0). Production semantics may differ.
- The clear set is H2 (first click + two orthogonal neighbours) from live screenshots; the
  exact mine placement distribution remains approximate. The first click opening all 3 is
  confirmed.
- Gray cells show reward icons (confirmed). Cell numbers are not read by the ingest pipeline.
- Current/live rules are no flood, first click opens 3, mixed 8/9-mine generation, and H8
  (H7 connectivity plus a soft mine-edge penalty, λ=0.05); an older version allowed number 3.

## Pending after the 2026-12-11 mixed 8/9-mine refit

The mixed-era ingest, H8 generator/belief refit, mixed 8/9 payout refit, and mixed-era
first-click tournament are done (Stages 5.18, 5.19, and 5.20). The nine-mine payout term is not
supported by the 44-win sample and is omitted from the live config. The remaining work:

- **Session target update.** Stage 5.20 found `(1,3)` best for both strategies; the H8-aware 200
  result is +4,856.27/game and the H8 EV 200 result is +5,053.06/game at a 30,000 bet. The live
  `TARGET_MEAN_NET` still holds the stale historical all-8 value `6,375.3740156525633160`; a
  dedicated stage should choose the target strategy, update the constant and Session copy/tests,
  and decide whether to keep the EV or H8-aware variant as the reference.
- **README overhaul again.** Replace the all-8/30k H8 tournament narrative and charts with the
  mixed 8/9-era fit, the mixed payout (nine-mine term reported but omitted), the Stage 5.20
  mixed tournament results, and the updated Session target once it is chosen. Keep old artifacts
  local as provenance, not current claims.
