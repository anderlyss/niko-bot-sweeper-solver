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

## Ideas (not scheduled)

- Annotated ground-truth subset to measure OCR precision/recall per cell type.
- Export a shareable HTML report with all charts and methodology.
- Strategy comparison mode with bankroll plots for fixed bet vs fractional Kelly.
- Configurable crop profiles per screen resolution to support more recordings.
- Optional model calibration for reward-icon classification if template matching is brittle.
