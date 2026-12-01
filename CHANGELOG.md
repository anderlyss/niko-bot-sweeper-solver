# Changelog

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
