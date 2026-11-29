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

- **Per-bet model is constrained.** The simulator now supports base/mine9/perfect per-bet terms,
  and the fit uses the developer's 1.18 diamond multiplier. The unconstrained sample diagnostic
  ratio is ~1.32, so the constrained model is an approximation; residuals are reported.
- **Monte Carlo throughput.** 500 games take a few seconds; 20,000 games take minutes because
  the exact solver runs on every decision. Parallelize across processes or cache solver results
  before large reports. `EVGreedyCashOut` also solves twice per move when paired with a solver
  continuation policy.
- **Belief prior is tied to the generator prior.** `simulate_round` aligns the player's prior
  with the generator's prior; a separate belief prior would allow robustness analysis.
- **H3 weights are a placeholder.** Corner/edge/interior weights are a hypothesis to fit, not an
  observed rule.
- **H4 residual anti-cluster.** H4 forbids 4+ orthogonal runs and is the best fit on the sample,
  but 3-run and 3-of-4 2x2 rates remain lower than H4 predicts (p≈0.03). A soft anti-cluster
  model (H5) or a weighted sampler is the next refinement.
- **Solver uses a uniform mine prior.** The interactive solver enumerates uniform mine
  assignments; it does not condition on the H4 no-four-run rule or residual anti-cluster. Live
  probabilities are therefore an approximation until a pattern-aware prior is added.
- **Nine-mine prior is era-confounded.** The newest time bucket is all nine-mine; the prior may
  reflect a version/player mix, not a stable rule.
- **Greedy policies are not optimal.** `BayesianGreedy`, `EVGreedy`, and `EVGreedyCashOut` are
  one-step heuristics; a dynamic program or MCTS could improve the strategy comparison.
- **Flood-fill reward assumption.** The simulator assumes flood-filled cells award their
  rewards and count as opened; Q15 must be validated from frames and payouts.

## Vision and ingest

- **Detector geometry is calibrated to one resolution/crop.** Cell origins, pitch, and color
  thresholds target the 1920x1080 sample with `left=360, right=1245, top=290, bottom=130`.
  Other resolutions/layouts need a versioned calibration profile.
- **1 s sampling, no stable-scroll detector.** The fixed stride plus grid/wallet dedup worked on
  the sample; fast scrolling could miss boards. Add frame-difference/scroll-stop selection later.
- **Cell numbers are not OCR'd.** Final-board analytics do not need them, but the interactive
  solver needs a screenshot/manual path (`adjacent_mines=None` is allowed in the domain).
- **Player OCR is noisy on the calibrated crop.** Names are extracted only when evidence exists,
  but badge fragments and OCR substitutions still leak into some records. Treat `player` as
  low-trust until a review queue or a wider player crop is calibrated.
- **Out-of-range OCR bets are reported as missing wallets.** `parse_wallet` returns `None` for an
  implausible bet, so the pipeline cannot distinguish "no wallet text" from "wallet text with a
  bad number"; injected `WalletInfo` values still produce an explicit `invalid bet` rejection.
- **No confidence threshold or review queue yet.** Every structurally valid game is written with
  its confidence; low-confidence records are not isolated until the Stage 6 review UI.
- **DB idempotency has an edge.** A completed `(video_sha256, profile_id)` job is skipped, but a
  failed/running job can be re-added; no atomic replacement of partially written games yet.

## Analytics

- **Real data is local, not in the repo.** Payout/generator fits are unstable on 31 non-bomb
  wins; the report warnings matter. The public repo has no dataset.
- **Per-bet fit is constrained and approximate.** The model uses a fixed 1.18 diamond multiplier;
  the sample diagnostic ratio is ~1.32. Small-sample warnings and the negative base are real and
  must be read before treating EV/hour as final.
- **Sample EV is negative.** Observed mean net is about -12.5k/game at ~22k average bet; the
  best simulated cash-out policy is still negative. This is a sample estimate, not a proof about
  future versions.
- **Generator fitting is limited by final boards.** Generator fitting now uses all final boards
  with bombs (wins and losses), but the first click is still unknown, so H1/H2/H3/H4 clear-set
  details are partly unidentifiable. H4 is best but not fully consistent; Q13 remains open.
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
- **Review queue threshold is fixed.** Games below 0.85 confidence are queued; the Settings
  screen (6D) should expose the threshold and player/source filters.
- **JSONL export only.** Parquet needs `pyarrow` (not installed); JSONL is the current export.
- **Board editor uses dark tokens.** Theme switching is applied to screens, but the board editor
  needs explicit theme-token injection in 6D.
- **Source frame is a separate preview.** The Review screen shows the frame and the editable board
  side by side vertically, not an overlay; a future overlay could speed comparisons.
- **No bulk review/undo UI.** Corrections are audited, but bulk accept and undo actions are not
  implemented.
- **No mid-frame cancel.** Ingest cancellation is cooperative between sampled frames; a single
  frame's OCR/detection cannot be interrupted.
- **No app icon/window branding.** Packaging/branding is part of 6D/7.
- **Solver prior is uniform.** The future Solver screen will auto-detect colors/rewards and take
  manual numbers, but probabilities still use a uniform mine prior; H4-aware solver prior is
  backlog.

## Ideas (not scheduled)

- Annotated ground-truth subset to measure OCR precision/recall per cell type.
- Export a shareable HTML report with all charts and methodology.
- Strategy comparison mode with bankroll plots for fixed bet vs fractional Kelly.
- Configurable crop profiles per screen resolution to support more recordings.
- Optional model calibration for reward-icon classification if template matching is brittle.
