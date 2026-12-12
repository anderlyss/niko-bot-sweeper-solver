# Changelog

## 0.3.1 — 2026-12-12

### Added

- **Mixed 8/9-mine era refit.** The 2026-12-11 sample has 48 eight-mine and 33 nine-mine
  boards. H8 now uses the Laplace prior `(49/83, 34/83)` and `lambda_edges=0.05`; the new mixed
  payout config fits base -0.08556893, bag 0.09249661, diamond 4.9096, and zero mine9 bonus
  (the raw mine9 coefficient was not supported). The all-8/all-9/1.18 models remain legacy.
- **Mixed first-click tournament at a 30,000 bet.** All 28 individual cells were screened with
  300 games per cell for H8-aware 200 and H8 EV 200; the six finalists were re-run with 2,000
  games per cell per strategy. `(1,3)` won both finalist tables: H8-aware 200 +4,856.27/game and
  H8 EV 200 +5,053.06/game. The Session target now uses the 30,000 mixed H8-aware 200 result;
  the earlier all-8 `(3,3)` tournament is historical.
- A **Strategy** dropdown on the Solver with the four tested live variants: H8-aware 200
  (default), H8-aware 1,000, H8 EV 200, and H8 EV 1,000. H8 EV chooses the click with the
  highest one-step `survival * (current_reward + mean_safe_reward) +
  perfect_probability * perfect_bonus` and recommends cash-out when the current reward is at
  least that value. It uses the all-8 reward config and is one-step lookahead, not a POMDP.
  Without a positive bet and current reward it falls back to the highest-survival click without
  inventing money. The selected strategy drives manual solve, auto-solve, and the live overlay;
  the overlay shows its name and applies the selection on entry.
- **Live solver mode**: the Solver screen can hide the main window and open a compact frameless
  always-on-top overlay at 60% opacity. It captures the active screen, detects every 4x7 board
  at the reference and 1.25x UI scales, selects the lowest board, ignores its own painted board,
  conservatively OCRs the Bet/Current Reward text, and auto-solves in one background worker with
  backpressure. The overlay positions right, falls back left, and clamps to the screen; a
  "Searching for board..." state clears stale board/probabilities/amounts. Exiting restores the
  main window.
- An **Auto-position** checkbox, checked by default. Unchecking it stops snapping so the
  frameless overlay can be dragged by its header or background while scanning/solving continues;
  re-checking resumes auto-placement on the next detected board.
- A single-entry **live analysis cache**. Identical visible board, Bet, Current Reward, and
  strategy reuse the previous H8 solve; capture/detection/OCR still refresh the board, amounts,
  and position, and the status marks the reused result `(cached)`.

### Changed

- The current benchmarks and examples use a **30,000 bet** instead of the historical 25,000.
  `niko h8-pilot` and `niko first-click-h8-tournament` default to 30,000; historical 25k
  artifacts remain local provenance.
- Live defaults now use the mixed 8/9 prior and payout, and the first-click tournament defaults
  to the mixed prior/lambda/payout. Historical all-8 configurations remain available through
  explicit options.
- `analyze_live_board` now takes a typed `LiveStrategy` whose particle count is the default
  sample budget; an explicit `sample_count` still overrides it for tests and callers. The H8
  sampler target itself is unchanged.
- Live board recognition now supports the current dark skin, the 1.25x UI, highlighted
  diamond cells, diamond digits 0/1/2/3, OCR `O`→`0` amounts, and multi-board detection while
  retaining the legacy light skin and single-board API.

### Fixed

- Live overlay mode no longer retains one full-screen scan frame per tick. With
  `QRunnable.setAutoDelete(False)`, PySide kept the worker wrapper and its `CapturedScreen`
  image alive, so a 1920x1080 capture leaked about 5.9 MiB per scan (~5 MiB/s at the 1.2 s
  interval). `LiveScanWorker.dispose()` now explicitly deletes the runnable after the final
  signal is delivered, releasing the frame and signals.
- Live overlay detection no longer oscillates between a solution and "Searching for board..."
  when hover/reveal animation colours or the overlay's own painted board transiently break the
  cell grid; overlay components are excluded before grouping and hover/dim-green/reveal colours
  are handled explicitly.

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
