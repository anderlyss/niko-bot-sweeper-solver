# Improvements and known shortcomings

Tracked in version control. Non-critical items found during work are recorded here and
prioritized by the user later.

## Known limitations

- **Final-only boards.** The recordings show final layouts, not per-click states. Historical
  player decisions cannot be evaluated; the solver is used interactively and in simulation.
- **Small sample.** ~100 rounds means wide confidence intervals, especially for tail outcomes
  and rarer reward patterns. The sample produced 131 validated games.
- **Rule uncertainty.** Payout semantics are confirmed for the test environment (balance reset
  to the bet; cash-out pays accumulated only; bomb pays 0). Production semantics may differ.
  Clear-cell placement remains open; gray cells do show reward icons (confirmed).
- **OCR risk.** Small Discord text and icon classes can be ambiguous; manual review is required
  and confidence must be stored.
- **Windows packaging.** The `.exe` is built on GitHub Actions; no local cross-compile from
  Linux. PyInstaller bundles can be large; evaluate Nuitka in stage 7 if size/latency hurts.

## Solver
- **Mixed 8/9 live defaults and payout are implemented; validation remains open.** The live rule
  returned to mixed 8/9-mine generation on 2026-12-10. `DEFAULT_LIVE_MINE_PRIOR` is the
  Laplace-smoothed 2026-12-11 prior `(49/83, 34/83)`, both the H8 belief and the exact fallback
  consider both totals, and the live Solver defaults to `H8MCMCSampler` 200 (burn-in 500,
  thinning 5, four chains, soft mine-edge λ=0.05). The live payout config is now
  `NEW_ERA_MIXED_REWARD_CONFIG` (Stage 5.19): base −0.08557, bag fraction 0.09250, diamond
  multiplier 4.9096, all-safe diamond probability 29/1587, perfect bonus 0.10923, and a
  nine-mine bonus of 0. The mixed sample's nine-mine coefficient (0.0604, robust 95% CI −0.0001
  to 0.1209) worsens payout-space RMSE and is not robust to bet weighting, so it is reported but
  not used. `TARGET_MEAN_NET = 6,375.3740156525633160` is the old all-8 λ=0.48 first-click
  tournament value at `(3,3)`, 30,000 bet, 20 games/hour; it is **stale** and flagged as such in
  the Session UI. The mixed-era first-click tournament (Stage 5.20) is now done and found
  `(1,3)` best for both strategies, but the target constant was deliberately left unchanged;
  choosing and applying the new target remains open. Historical λ=0.48/0.45 results remain
  provenance only. The H8 belief and the payout fit are model-derived and in-sample; live
  validation and the Session-target update remain open. Historical recordings and
  stored games still contain both 8 and 9 mines, so the H6 belief and old payout configs remain
  available.

- **Fully revealed boards.** A board with zero hidden cells currently raises
  `UnsatisfiableBoardError` because there is nothing to solve. Final boards should be analyzed
  through `Game` mine-count derivation; the UI should not call the solver on them. Consider a
  no-op result for this case.
- **Approximate fallback.** Monte Carlo uses seeded randomized DFS sampling, which is not a
  uniform sample of all consistent assignments. It is always labelled `monte_carlo`; improve
  with MCMC or a CP solver if fallback accuracy becomes important.
- **Duplicated mine-count constant.** `8/9` is defined in both `domain.game` and `solver.types`;
  consolidate into one domain constant.
- **EV from float probabilities.** Expected rewards convert `P(safe)` from a float; integer-count
  EV would be exact. Not material at current precision.

## Simulator

- **Per-bet model is constrained (legacy only).** The simulator supports base/mine9/perfect
  per-bet terms. The legacy fit still uses the developer's 1.18 diamond multiplier; the all-8
  and mixed fits estimate an unconstrained multiplier near 3.9–4.9, so the legacy constrained
  model is an approximation and the new-era multipliers are small-sample estimates. Residuals
  and bootstrap CIs are reported.
- **Mixed nine-mine payout term is not supported.** The 2026-12-11 mixed fit estimates a
  nine-mine bet fraction of 0.0604, but the robust 95% CI includes zero, the term worsens
  payout-space RMSE, and a bet-squared-weighted fit gives ≈0.003 (bet-weighted ≈0.022), so the mixed config stores 0. Revisit
  with a larger mixed sample or a better-identified model before restoring a live bonus.
- **Monte Carlo throughput.** 500 games take a few seconds; 20,000 games take minutes because
  the exact solver runs on every decision. Parallelize across processes or cache solver results
  before large reports. `EVGreedyCashOut` also solves twice per move when paired with a solver
  continuation policy.
- **Belief prior is tied to the generator prior.** `simulate_round` aligns the player's prior
  with the generator's prior; a separate belief prior would allow robustness analysis.
- **H3 weights are a placeholder.** Corner/edge/interior weights are a hypothesis to fit, not an
  observed rule.
- **Reward classifier counted digits as rewards.** The final-board detector counted cyan/purple
  over the whole cell, so a bag with a blue/cyan 1 or a purple diamond with a 2 was wrong. It now
  reads the bag/diamond icon on the left, uses full-cell cyan only when no gold is present, and
  treats purple as a diamond when no gold is present. The 131 verified boards contain 2483 bags
  and 56 diamonds; 15 manual corrections are audited. The corrected report gives best H5
  EVGreedyCashOut -7,619/game (-152,387/hour), still negative. All pre-fix diamond/EV figures
  are invalid; the live detector was fixed the same way.
- **Auto-detection now matches all 2539 verified cell rewards.** The two apparent residual
  mismatches in game `aaaaa7c3…` were cyan diamonds with a purple 2 that were missed during the
  manual pass; the detector was right and the user confirmed both. The visual review/template
  path is still required for a fresh ingest.
- **H2 clear set is confirmed.** Four live screenshots, three with only the automatic 3 cells
  open, show the first click plus two orthogonal neighbours. H1 (arbitrary cells) is legacy. The
  131 final boards still cannot identify the clear set on their own; the live screenshots are the
  evidence.
- **H6 soft anti-cluster fits far better.** With H2 and the observed mine prior, H6 (H5 hard
  constraints plus λ=1 soft 3-run penalty) has distance 0.067 and p≈0.89, versus H5 0.438. H6 is
  selected for simulation, but it is a one-parameter statistical refinement, not a confirmed
  rule; H5 remains the hard baseline. Best H6 EVGreedy is -8,906/game (-178,126/hour), still
  negative.
- **H6 λ=0.95 candidate for the legacy era.** On the 486-game 2026-12-05 sample, λ=0.95 had the
  lowest mean summary distance across 5 seeds; λ=1.0 had a higher mean p but was unstable
  (`p` range 0.005–0.450). The new era is modelled by H8 instead; H6 remains the legacy
  statistical refinement.
- **H7 is resolved: safe-cell connectivity is universal in the observed data.** Across all 723
  final boards (48 + 33 2026-12-11 mixed, 156 2026-12-07/08 all-8, 486 legacy all-9), the
  non-mine cells form one orthogonally 4-connected component; the one-sided 95% upper bound on
  violations is ~0.42%.
  Uniform/H5/H6 simulations violate connectivity 41–59% of the time, so H7 is a real constraint
  and is hard inside H8. It is still not a mathematical proof of the live rule.
- **H8 is the mixed-era generator, with residual uncertainty.** H7 connectivity plus a soft
  orthogonal mine-edge penalty `exp(-λ·E)` fits the 103 2026-12-07 boards (distance 0.187,
  p≈0.49) while H1–H7 are rejected (p≈0.00); the 156 all-8 sample kept H8 with λ=0.48. The
  2026-12-10 version returns to mixed 8/9-mine generation. On the 81-board 2026-12-11 sample H8
  is selected with a single **λ=0.05** (distance 0.210, p≈0.69; H7 0.252, p≈0.54; H1-H6
  rejected). The new eight-mine boards are not identical to the previous all-8 sample: mine
  edges and zero-adjacent safe cells are higher, isolated mines and mine components lower. A
  count-specific λ (best pair λ8≈0.15, λ9≈0.00) improves the summary distance only marginally
  and is not justified by 48/33 boards. The Laplace prior is `(49/83, 34/83)`. `0.48` and `0.45`
  are retained only as `H8_ALL8_EDGE_LAMBDA`/`H8_LEGACY_EDGE_LAMBDA` for historical artifacts.
  H8 remains a statistical model, not the confirmed original algorithm. The live payout model
  and the Session target remain open; the mixed-era first-click tournament is done (Stage 5.20).
- **Mixed-era first-click tournament is model-derived and the target is not switched.** Stage
  5.20 screened all 28 cells at 300 paired games per cell per strategy and re-ran the top six at
  2,000 games, with the mixed prior, λ=0.05, and the mixed payout. Both strategies preferred
  `(1,3)` (H8-aware 200 +4,856.27/game, H8 EV 200 +5,053.06/game at 30,000 bet), but all
  finalist intervals overlap and the result inherits the H8/payout model uncertainty. The
  tournament CLI defaults now use the mixed settings; all-8 runs remain reproducible with
  explicit `--mine-prior 1.0,0.0 --soft-mine-edge-lambda 0.48 --payout-mode all8`. The Session
  target still points at the old all-8 value until a dedicated target decision.
- **The "99% safe" live complaint is not explained by H8 misfit alone.** A synthetic check that
  reveals 55% of true H8 boards and runs the live belief finds the actual mine rate of cells
  shown below 1% is ~0.3%, so the MCMC/smoothing is not internally overconfident under H8. The
  ~99% figure is model-conditional (any cell safe in all 200 particles gets ~99%, not 100%); the
  live misses therefore point to real-generator/model uncertainty that final boards cannot
  identify. Do not present 99% as a real-world guarantee. A calibrated live-P&L study is the
  next evidence source.
- **Candidate H9 (five-run cap) is tested and not adopted.** No observed board (642 total)
  contains a five-in-a-row mine run, but zero five-runs in 156 all-8 boards is not surprising
  under H8 (about 0.5%/board; P(0) ~ 0.46). A hard or soft five-run rule improves the summary
  distance only marginally and adds a parameter; it is not selected. Four-runs are observed, so
  the candidate would be `5+`, not `4+`. Revisit only with a much larger sample.
- **H6 is a one-parameter fit, not proof of the original.** The 3-run penalty was chosen from
  a small grid; the posterior-predictive p is strong but the exact generator remains unknown.
  Keep H5 as the hard baseline and expose H6 as a statistical model in reports/EV.
- **H5 is the legacy hardened rule.** The 131 recorded video boards and the pre-2026-12-07 live
  version are the hardened version and forbid any safe cell with 3+ adjacent mines and any
  four-run. The 2026-12-07 night-time live version changed and is modelled by H8; H5/H6 must not
  be applied to the new era without approval. A much older version, long before the recording,
  could show number 3. The generator prior is era-aware.
- **Live numbers are color-coded.** 0 = no digit, 1 = blue, 2 = purple, 3 = red; 3 is unused in
  the hardened version and expected again in the new era; 4 is unknown. Screenshot OCR/template
  matching must handle these colors; manual numbers remain the fallback.
- **Live H2 rules are resolved; the number-3 rule is era-dependent.** The first click opens the
  click plus two orthogonal neighbours (H2) and there is no flood fill; four screenshots confirm
  H2. The hardened/pre-2026-12-07 version had no number 3, but the new era allows 3, so the live
  solver must not assume H5 forever. The live default now uses the era-aware H8 belief; the H6
  belief stays available for historical boards.
- **Live solver has no perfect-clear count from the exact fallback.** `ui.live_analysis` uses
  the MCMC particles for survival and the perfect-clear chance, but when no chain can be
  seeded it falls back to exact visible-number probabilities and assumes a zero perfect-clear
  chance. The fallback hint therefore ignores the bonus upside and can over-recommend cashing
  out. A future exact-world count could restore it.
- **Live cash-out hint uses a fixed fitted config.** The hint reads `DEFAULT_LIVE_REWARD_CONFIG`
  (now the all-8 fit) rather than a report supplied at runtime. Bet and current reward are manual
  text fields; OCR of the game header remains future work. Reading the live fit from the report
  would make the hint data-driven.
- **Live solve runs on the UI thread.** H8 MCMC at the default 200 samples, burn-in 500,
  thinning 5, and four chains is fast on the sample boards, but a larger sample count or many
  hidden cells could block the UI. Move it to a worker thread if interactive latency grows.
- **Nine-mine prior is era-confounded.** The newest time bucket is all nine-mine; the prior may
  reflect a version/player mix, not a stable rule.
- **Greedy policies are not optimal.** `BayesianGreedy`, `EVGreedy`, and `EVGreedyCashOut` are
  one-step heuristics; a dynamic program or MCTS could improve the strategy comparison.
- **H6 MCMC is better but still approximate.** `H6MCMCSampler` seeds chains from the solver's
  constraint machinery instead of regenerating boards, and Beta smoothing removes the
  overconfident 0% from finite particles. It beats the exact uniform-prior baseline on the
  verified sample (-6,066 vs -8,640/game at 25k, 300 sims, 200 samples, 200 burn-in, seed 0)
  but is still negative. Samples are split across mine totals by the 8/9 prior without
  estimating the per-total normalizers, and the H2 clear-set/first-click prior is not modelled.
- **PIMC is implemented but still approximate and negative.** `PIMCPolicy` uses K thinned H6
  worlds and greedy `BayesianGreedy`/`EVGreedyCashOut` rollouts. On the final 300-game run it
  scores -18,512/game (95% CI -20,370 to -16,594), worse than H6-aware (-6,066) and still far
  from the +29,339 oracle. Candidate risk is estimated from the full MCMC particle set but the
  action mean is averaged over only K rollout worlds, so rare mines remain under-sampled. The
  fitted payout model makes early cash-out very negative, pushing the risk-neutral lookahead to
  chase perfect clears and bomb 0.873 of games. This is a concrete negative verdict, not proof
  that no better non-cheating policy exists; exact POMDP/offline policy iteration is still open.
- **PIMC rollout base is expensive and weak.** Each decision runs N x K rollouts, each with
  exact-solver `BayesianGreedy` and `EVGreedyCashOut`. A cheaper learned/value-function rollout
  would allow more worlds at the same budget and reduce the selection bias from sparse particles.
- **PIMC cash/click tie-break is conservative.** Ties on mean net prefer a zero-risk click, then
  cash, then row-major order. This is deterministic but not EV-optimal; tune only with a
  pre-registered evaluation.
- **H6-aware policy continues aggressively.** The MCMC + `H6EVCashOut` policy bombs 0.580 of
  games and perfect-clears 0.180, versus the baseline's 0.187/0.017. The net improves, but the
  one-step cash-out heuristic ignores the value of future information; tune or replace it with a
  multi-step lookahead before reading the end-reason mix as a strategy property.
- **Belief imports generator-private H5 helpers.** `simulator/belief.py` reuses
  `generator._has_four_run`, `_has_three_adjacent_safe_cell`, and `_count_three_runs` so the MCMC
  checks cannot drift from the generator rules. Promote those helpers to a small public module
  when the generator API is next touched.
- **Oracle is deliberately cheating.** `FullInfoSafe`/`oracle_summary` reads the true mine set
  and always perfect-clears. It is an absolute upper bound only and must never be presented as
  achievable play.
- **Two cash-out estimators remain.** `EVGreedyCashOut` still uses the exact uniform-prior
  solver; `H6EVCashOut` uses the active H6 belief and the perfect-clear chance. The H6-aware CLI
  path uses the latter, while the baseline keeps the former. The H6 cash-out samples the belief
  a second time per move instead of sharing the continuation particles; cache them if throughput
  becomes a problem.
- **Flood fill is not part of the game.** The old simulator assumption was wrong; opening a zero
  reveals only that cell. Any remaining flood-fill language in code/docs is stale and must be
  removed. The first click opens the 3 clear cells.

## Vision and ingest

- **Final-board detector geometry is calibrated to one resolution/crop.** Cell origins, pitch,
  and color thresholds target the 1920x1080 sample with `left=360, right=1245, top=290,
  bottom=130`. Other resolutions/layouts need a versioned calibration profile.
- **Debug overlays do not show the per-board X shift.** Final-board detection retries an
  indented/forwarded board horizontally (`-8..32 px`) when reward icons are clipped, but
  `annotate_detections` still draws boxes with the unshifted profile geometry. Production games
  are unaffected; debug images for indented boards can be offset.
- **Live detector is calibrated to two UI scales and two skins.** It finds 60x32 cells at 68x40
  pitch and 1.25x 75x40 cells, accepts both the old neutral hidden fill (68,69,76) and the darker
  2026-12 skin (hidden ~50,50,55 / 43,42,47 with a 36,36,41 gap, plus the brighter hover fill
  ~54..58,53..57,58..64 and a dim green/teal reveal fade), and requires all 28 cells. The dark
  hover fill overlaps the old page background, so the two skins are segmented separately to keep
  old boards working. A different scale or a third theme still needs a calibration profile. It
  rejects a post-bomb red board and a finished board with no hidden cells instead of guessing.
- **1 s sampling, no stable-scroll detector.** The fixed stride plus grid/wallet dedup worked on
  the sample; fast scrolling could miss boards. Add frame-difference/scroll-stop selection later.
- **Cell numbers are not OCR'd in final-board ingest.** The live solver uses colour-coded digit
  detection (blue 1, purple 2, red 3; no digit = 0) with manual correction. A cyan-tinted 1 can
  be read as 0, so template/OCR refinement is still needed; manual input is the fallback.
- **Diamond+digit separation is only synthetically validated.** The live diamond glyph is
  centred and can cross into the digit half, so the digit reader now removes the cyan glyph
  component before counting (a no-digit diamond reads 0 without hiding real 1/2/3 digits). The
  rule assumes a colour-coded number to the right of the glyph; no real screenshot with a
  diamond *and* a digit has been captured yet. Confirm on a live diamond-with-number cell and
  widen the position test if the layout differs.
- **Player OCR is noisy on the calibrated crop.** Names are extracted only when evidence exists,
  but badge fragments and OCR substitutions still leak into some records. Treat `player` as
  low-trust until a review queue or a wider player crop is calibrated.
- **Out-of-range OCR bets are reported as missing wallets.** `parse_wallet` returns `None` for an
  implausible bet, so the pipeline cannot distinguish "no wallet text" from "wallet text with a
  bad number"; injected `WalletInfo` values still produce an explicit `invalid bet` rejection.
- **Production non-BOOM bets need an external sidecar.** The cumulative Wallet shows `balance
  after` and net, not the round's bet. The 2026-12-07 ingest therefore requires a local
  per-appearance bet sidecar; a future version could OCR a wider bet field if the bot exposes one.
- **Edge-clipped duplicate sightings are rejected as missing wallet.** Boards near the crop
  boundary can be seen with a clipped Wallet; these duplicates are dropped while the round is
  retained from a clearer sighting. The job counter reports them, so the raw rejection count is
  higher than the number of lost rounds.
- **OCR dedup can drop a whole round on fast scroll.** `--ocr-dedup-window` keys on the normalized
  grid and skips later frames of that grid within the window. When a round is first sighted
  edge-clipped (header or Wallet outside the crop) and the usable middle sightings arrive inside
  the window, every OCR attempt is skipped and the round never reaches the pending set. The
  2026-12-08 ingest lost 5 non-BOOM rounds with `--ocr-dedup-window 2.0` (33 vs 38, caught by the
  bet-map count check) and recovered them at window 0. Dedup should key on `(top, grid)` or
  re-OCR after a failed attempt.
- **Review confidence calibration is manual.** The Review queue exists, but the threshold is a
  fixed default rather than calibrated against reviewed outcomes.
- **DB idempotency has an edge.** A completed `(video_sha256, profile_id)` job is skipped, but a
  failed/running job can be re-added; no atomic replacement of partially written games yet.

## Analytics

- **H8-aware benchmark is positive but in-sample.** The 2,000-board all-8 paired run at `(3,3)`
  gives +4,704 to +5,207/game at λ=0.45 and **+4,423.21/game** (95% CI +3,528.01…+5,379.10) for
  the live `h8_aware_200` variant at λ=0.48, with every CI above zero. But H8 and
  `NEW_ERA_ALL8_REWARD_CONFIG` are fitted models, `(3,3)` came from an earlier candidate search,
  and the diamond multiplier rests on few winning rows. Validate on fresh live rounds before
  treating it as profitability. The λ=0.48 rerun covers only the live variant; the 1,000-particle
  and EV comparisons still date from λ=0.45.
- **H8 sampler drops the first-click prior and assumes eight mines.** Like the H6 sampler it
  conditions only on opened numbers/bombs, so the H2 clear-set history is not modelled; it is
  hard-coded to the all-8 era. A version-aware sampler with an explicit mine-count prior would be
  needed if both eras must be supported by one belief.
- **H8 sampler duplicates the MCMC harness.** `H8MCMCSampler` mirrors `H6MCMCSampler` (seeding,
  swap proposal, thinning, allocation) instead of sharing a parameterized core. Consolidate when
  a third sampler or another target distribution is added; the duplication is deliberate now to
  keep the legacy H6 target untouched.
- **H8 benchmark uses one first click and two policy families.** Only `(3,3)` and the H6-derived
  greedy/EV policies are covered. A first-click tournament and a multi-step cash-out policy under
  H8 are still untested.
- **Real data is local, not in the repo.** Payout/generator fits are unstable on 31 non-bomb
  wins; the report warnings matter. The public repo has no dataset.
- **Per-bet fit is constrained and approximate.** The legacy model uses a fixed 1.18 diamond
  multiplier; the old sample diagnostic ratio is ~1.32. The new all-8 mode estimates the
  multiplier (3.92, bootstrap 95% CI 3.77–4.15) from only 13 winning-row diamonds, and the all-9
  new-era sample independently gives ~4.0. This conflicts with the developer's 16.7%–20%
  statement and needs more independent data before live use. Small-sample warnings and the
  negative base are real and must be read before treating EV/hour as final. The all-8 config now
  stores the unconditional final-board safe-cell diamond rate, 36/2060 (1.7476%), because the
  simulator samples every safe cell. The opened-cell rate, 16/1192 (1.3422%), is biased by
  opening choices and remains only a secondary audit diagnostic. Legacy mode still uses its
  opened-cell convention so old fits stay unchanged.
- **Sample EV is negative.** Observed mean net is about -12.5k/game at ~22k average bet. On the
  verified 131 boards, the best H5 EVGreedyCashOut is about -7.6k/game (-152k/hour at 20/h);
  the payout fit still has a small-sample warning. This is a sample estimate, not a proof about
  future versions.
- **Generator fitting is limited by final boards.** Generator fitting now uses all final boards
  with bombs (wins and losses), but the first click is still unknown on those boards, so the
  clear set is taken from the live H2 evidence rather than fitted. H5 is the confirmed
  current/recorded rule; Q13/Q17 are resolved.
- **Generator pattern statistics are descriptive.** Three-run/block/adjacency rates are compared
  by summary distance, not a full likelihood; the posterior-predictive p is approximate.
- **OLS diagnostics can be unstable.** The interaction model is the primary reward-fit diagnostic,
  but small samples trigger warnings. Do not read coefficients without the sample-size warning.
- **Kelly sizing is not integrated.** `kelly_bet` exists as a helper, but the report uses a fixed
  bet. Dynamic bankroll simulation would require re-running EV at each sizing decision.
- **Charts are listed, not embedded.** The Markdown report references chart filenames; embed
  relative image links for a more portable GitHub-style report.
- **Payout text parser is conservative by design.** The OCR format is unknown; labeled values
  are parsed, bare numbers are not guessed. The Wallet parser is calibrated on the test
  environment and needs production validation.
- **No bankroll trajectory.** EV/hour uses a fixed bet and games/hour; no path-dependent
  bankroll, ruin probability, or stop-loss analysis yet.

## Desktop UI

- **Preview is synchronous.** One frame is decoded and annotated on the UI thread; a slow or
  network-mounted video can briefly block. Move preview decoding to a worker if it hurts.
- **Review threshold changes need a refresh.** Settings persists the threshold and new Review
  screens use it, but an already open Review selection is not reloaded to avoid discarding
  unsaved edits. Apply it on the next refresh. Player/source filters are still absent.
- **JSONL export only.** Parquet needs `pyarrow` (not installed); JSONL is the current export.
- **Charts keep their construction palette.** `apply_theme_to_app` recolors QSS and
  `BoardEditor` widgets, but pyqtgraph charts and the analytics bandwidth cache dark tokens until
  the screen is rebuilt. Rebuild or recolor chart items on theme change if a full live switch is
  needed.
- **Preferences update only live analytics defaults.** Saving Settings updates the running
  Analytics spin values and the theme; the Review queue threshold takes effect on its next
  refresh. Other screens read preferences at construction.
- **Source frame is a separate preview.** The Review screen shows the frame and the editable board
  side by side vertically, not an overlay; a future overlay could speed comparisons.
- **No bulk review/undo UI.** Corrections are audited, but bulk accept and undo actions are not
  implemented.
- **No mid-frame cancel.** Ingest cancellation is cooperative between sampled frames; a single
  frame's OCR/detection cannot be interrupted.
- **No app icon/window branding.** Packaging/branding is part of 6D/7.
- **Manual Solver amounts stay manual.** The Solver screen still takes bet/current reward by
  hand. The live overlay OCRs the unfinished-game Bet/Current Reward line, but non-zero cell
  numbers and rewards still need manual correction in the main Solver flow before the
  probabilities are trustworthy.
- **Live session is manual and single-target.** The Session screen depends on hand-entered bets,
  payouts, and actions, stores one global log, and compares only against the -8k H6-aware target.
  The normal 95% CI covers sampling noise, not generator/payout-model uncertainty. Add per-action
  breakdowns, export, and a configurable target if the workflow proves useful.

- **Live overlay searches one screen at a time.** It captures the screen under the overlay or
  cursor and clamps to that screen's available geometry. Multi-monitor users must move the
  overlay to the monitor they want scanned; there is no combined virtual-desktop capture.
- **Live overlay OCR is best-effort.** The Bet/Current Reward band below the board can include
  the Cash Out button or other chat text. The parser is label-driven and never guesses, but a
  skin/layout change can make the amounts unreadable; they then show a dash.
- **Overlay may overlap on very narrow screens.** Placement prefers right, then left; when
  neither side fits it clamps to the screen and may cover part of the board, which makes that
  board get ignored by the self-detection guard until the window is moved.
- **Live overlay board is render-only.** It does not offer the manual cell corrections of the
  Solver screen; an unreadable digit/reward must be fixed in the main Solver flow.
- **Live overlay Auto-position is session-only.** The checkbox defaults to checked each time the
  app starts, and the user's chosen manual placement is not persisted in preferences. Persist it
  if users routinely prefer a fixed spot.
- **Live strategy choice is session-only.** The Solver applies the selected H8-aware/EV strategy
  to manual solve, auto-solve, and the overlay, but the choice is not persisted in preferences
  and resets to H8-aware 200 on restart. The overlay only applies it at enter time because the
  main window is hidden while live mode is active.
- **H8 EV is one-step, not a POMDP.** It reuses the `H6EVAction` one-step formula and the all-8
  reward fit; it does not plan over future clicks and can behave like the H8-aware click on
  ordinary all-8 particles. Use it as a comparison, not a proven improvement.
- **Live analysis cache is single-entry and session-only.** It holds only the most recent
  board/money/strategy, so alternating between two boards recomputes on every switch; the entry
  is in-memory and cleared on enter/exit and strategy change. Board bounds and per-cell confidence
  are deliberately excluded (neither changes the H8 result), so a moved but otherwise identical
  board reuses the solve. A multi-entry cache would need an eviction policy and was not worth the
  state for the idle-repeat case.
- **Live overlay worker deletion is low-level.** `LiveScanWorker.dispose()` calls
  `shiboken6.delete` because `QThreadPool` does not delete a runnable with auto-delete disabled
  and the C++-owned Python wrapper (plus its full-screen frame) would otherwise survive. If the
  worker/signal lifecycle is refactored, prefer an auto-deleted runnable with a separately owned
  signal object and remove the direct Shiboken dependency.
- **Original live detector scoring is heuristic.** Multi-board/scale detection groups
  cell-sized components into 4×7 bands; components inside the caller's overlay rectangle are
  dropped before grouping, but unusual skins, heavy overlap, or partial boards are still
  rejected rather than guessed.

## Ideas (not scheduled)

- Annotated ground-truth subset to measure OCR precision/recall per cell type.
- Export a shareable HTML report with all charts and methodology.
- Strategy comparison mode with bankroll plots for fixed bet vs fractional Kelly.
- Configurable crop profiles per screen resolution to support more recordings.
- Optional model calibration for reward-icon classification if template matching is brittle.
