# Improvements and known shortcomings

Tracked in version control. Non-critical items found during work are recorded here and
prioritized by the user later.

## Known limitations

- **Final-only boards.** The recordings show final layouts, not per-click states. Historical
  player decisions cannot be evaluated; the solver is used interactively and in simulation.
- **Small sample.** ~100 rounds means wide confidence intervals, especially for tail outcomes
  and rarer reward patterns.
- **Rule uncertainty.** Payout semantics (gross/net, cash-out), clear-cell placement, and
  whether gray post-loss cells reveal reward icons must be validated from data.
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

- **Placeholder payout model.** Cell rewards and the perfect-clear bonus use configurable
  fixed-plus-bet fractions; the real values must be fitted in stage 4. Do not present simulated
  net as the final profitability answer.
- **Monte Carlo throughput.** 500 games take a few seconds; 20,000 games take minutes because
  the exact solver runs on every decision. Parallelize across processes or cache solver results
  before large reports. `EVGreedyCashOut` also solves twice per move when paired with a solver
  continuation policy.
- **Belief prior is tied to the generator prior.** `simulate_round` aligns the player's prior
  with the generator's prior; a separate belief prior would allow robustness analysis.
- **H3 weights are a placeholder.** Corner/edge/interior weights are a hypothesis to fit, not an
  observed rule.
- **Greedy policies are not optimal.** `BayesianGreedy`, `EVGreedy`, and `EVGreedyCashOut` are
  one-step heuristics; a dynamic program or MCTS could improve the strategy comparison.
- **Flood-fill reward assumption.** The simulator assumes flood-filled cells award their
  rewards and count as opened; Q15 must be validated from frames and payouts.

## Analytics

- **Real data still missing.** Payout and generator fits are validated on synthetic and fixture
  data. Re-run the report on parsed games before treating any profitability figure as final.
- **Generator fitting is limited by final boards.** Loss boards reveal mines, but the first click
  is unknown, so H1/H2/H3 may be indistinguishable. The report says so explicitly; Q13 remains
  open.
- **OLS diagnostics can be unstable.** The interaction model is the primary reward-fit diagnostic,
  but small samples trigger warnings. Do not read coefficients without the sample-size warning.
- **Kelly sizing is not integrated.** `kelly_bet` exists as a helper, but the report uses a fixed
  bet. Dynamic bankroll simulation would require re-running EV at each sizing decision.
- **Charts are listed, not embedded.** The Markdown report references chart filenames; embed
  relative image links for a more portable GitHub-style report.
- **Payout text parser is conservative by design.** The OCR format is unknown; labeled values
  are parsed, bare numbers are not guessed. Calibrate on real chat text in stage 5.
- **No bankroll trajectory.** EV/hour uses a fixed bet and games/hour; no path-dependent
  bankroll, ruin probability, or stop-loss analysis yet.

## Ideas (not scheduled)

- Annotated ground-truth subset to measure OCR precision/recall per cell type.
- Export a shareable HTML report with all charts and methodology.
- Strategy comparison mode with bankroll plots for fixed bet vs fractional Kelly.
- Configurable crop profiles per screen resolution to support more recordings.
- Optional model calibration for reward-icon classification if template matching is brittle.
