# Changelog

## Unreleased

### Changed

- Live Solver now assumes exactly 8 mines per round, matching the 2026-12-07 game change.
  Historical recordings and stored games still support both 8 and 9. The payout fit, generator
  prior, and Session benchmark remain pending a new all-8 sample.

## 0.2.1 — 2026-12-07

Patch release for the re-enabled 8-mine boards.

### Fixed

- The live Solver uses the provisional 8/9 prior `(0.383, 0.617)` again, so it does not reject
  valid 8-mine boards while the new 8/9 ratio is being collected.
- The 8/9 ratio and new-era payout remain provisional; the Session benchmark is based on the
  all-9 sample and will be recalibrated after new data.

## 0.2.0 — 2026-12-06

Second public release. This is a data/model/strategy release, not a profitability claim.

### Added

- Corrected 486-game new-era sample from the 2026-12-05 recording; all are 9-mine.
- Versioned new-era payout model with unconstrained diamond multiplier 4.0, separate from the
  legacy 1.18 model.
- 28-cell first-click tournament at 500 games/cell, plus 2,000 games/cell on the positive
  candidates.
- H6-aware v2/200, H6-aware v2/1000, EV/200, and EV/1000 comparisons on the new-era payout.
- Live Solver defaults updated to sampler v2, new-era payout, and H6 λ=1.0. The 8/9 prior is
  provisional while the developer re-enables 8-mine boards.
- Random-first-click baseline added; Session benchmark updated to the H6-aware v2/200
  random-start value of about -1,919/game at 25,000 bet.
- README charts: first-click heatmap, strategy comparison, observed-net distribution, generator
  fit.

### Fixed

- Ingest card consistency: require a readable header and minimum confidence for dense
  recordings.
- OCR dedup for fast scrolling recordings.

### Known results

- The game remains negative for every tested legitimate policy.
- `(3,3)` is the best first-click candidate, but no cell has a CI strictly above zero.
- New-era payout and generator fits are provisional; the old 1.18 model remains legacy.

## 0.1.1 — 2026-12-01

Patch release for the live Solver layout.

### Fixed

- The cash-out hint now reserves three text lines. The "Cash out now" message including its
  approximate-model disclaimer is no longer clipped at the top and bottom.

### Changed

- No model, data, payout, or game-rule changes.

## 0.1.0 — 2026-12-01

First local Windows release of Niko Sweeper Solver.

### Included

- PySide6 desktop application with Import, Review, Verify, Games, live Solver, Analytics,
  Session, and Settings screens.
- Video ingest and final-board reconstruction calibrated on the sample recording; 131 manually
  verified rounds stay local and are not part of the public repository.
- Exact visible-number solver plus the H6 MCMC live belief, safe/bomb board overlay, best-click
  highlight, debounced auto-solve, and approximate cash-out hint.
- H2 local clear set, H5 hardened generator, and H6 soft three-run refinement.
- Per-bet payout fit, generator comparison, observed/simulated EV, confidence intervals, and
  Markdown/PNG/CLI reports.
- Manual live-session JSONL log with running mean net, sample 95% CI, net/hour, and comparison
  against the H6-aware edge-start target. Completed rounds can be sent from Solver.
- Parallel first-click tournament: edge starts beat corners under the H6-aware policy
  (−3,220 vs −6,106/game), and the Session benchmark now uses the edge result.
- Persisted dark/light theme and analysis defaults; committed application icon; one-dir Windows
  PyInstaller build with GitHub Actions artifact and tag release.

### Known limitations

- The game is not profitable under the observed or best simulated non-cheating policy. The
  full-information oracle is an upper bound, not achievable play.
- The sample is 131 rounds and 31 non-bomb wins; payout and generator estimates have material
  uncertainty.
- Live number/amount entry is manual; OCR of the game header and nonzero digits remains future
  work. Live cash-out advice is approximate, and the exact fallback has no perfect-clear estimate.
- The exact original generator is unknown: H2/H5 are confirmed rules, H6 is a one-parameter
  statistical fit, and the live version is the hardened version.
- No installer and no code signing. The artifact is a one-dir ZIP; SmartScreen may warn.
