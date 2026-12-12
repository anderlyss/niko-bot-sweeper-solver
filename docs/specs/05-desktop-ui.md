# 05 — Desktop application (PySide6)

## Status

6A implemented: shell, sidebar navigation, dark/light tokens, AppContext/SQLite wiring, Import
form with preview, background ingest, cooperative cancel, and job history. 6B implemented:
low-confidence Review queue, source-frame preview, editable board/fields, corrections audit,
side-by-side Verify screen, and Games table/filter/detail/JSONL export. 6C implemented: live
Solver and Analytics. 6D implemented: persisted local preferences, live theme application
(including custom-painted boards), Analytics/Review defaults, read-only data/crop-profile
inspection, and headless Qt tests. 6E implemented: the live Solver uses the H8-aware MCMC belief
with the current mixed 8/9 sampler defaults (200 requested samples, burn-in 500, thinning 5,
four chains, mixed prior P(8)=49/83, P(9)=34/83, soft mine-edge λ=0.05) and the mixed payout,
paints probabilities and the best click on the board, auto-solves after detection/edits, and
shows an approximate cash-out hint. 6F implemented: a Qt-free live-session store
(`ui/live_session.py`) with sample stderr, a normal 95% CI, net/hour, and delta versus the mixed
H8-aware 200-particle target, plus a Session screen for manual logging and clearing. 6G implemented: an isolated `ui/live_overlay.py` frameless
always-on-top overlay at 60% opacity that captures the active screen, detects every live board
at the reference and 1.25x UI scales, selects the lowest board, reads Bet/Current Reward with a
conservative label parser, auto-solves in a single background worker with backpressure, and
positions itself beside the board (right, then left, clamped). An **Auto-position** checkbox,
checked by default, controls that board-relative placement; unchecking it stops snapping so the
frameless overlay can be dragged by its header or background while scans continue, and
re-checking resumes auto-placement on the next detected board. The main window is hidden, not
destroyed, and restored on exit. 6H implemented: the Solver has a live strategy selector
(H8-aware 200/1,000 and H8 EV 200/1,000) that drives manual solve, auto-solve, and the overlay,
which shows the selected strategy and applies it on entry. Live QoL implemented: the overlay
reuses the previous H8 analysis when the visible board, Bet, Current Reward, and strategy are
identical, skips only the solve (capture/detection/OCR still run), marks the status `(cached)`,
and clears the cache on enter/exit and strategy changes. Packaging is stage 7.

## Goals

A local Windows `.exe` where the user can import recordings, review parsed rounds, solve boards,
and read analytics without touching a terminal. English UI. No network.

## Screens

1. **Import**
   - Pick a video, choose/create a crop profile, preview the crop and time range.
   - Start ingest in a background worker with progress, cancel, and per-stage counters.
   - Show job history and errors.
2. **Review**
   - Cropped source-frame preview with the detected 4×7 overlay. The frame card is the largest
     part of the scrollable detail panel: the preview has a minimum height of 440 px plus an
     expanding size policy, so it stays readable at 1220×820 without a fixed layout size.
   - Editable board grid and text fields (player, bet, payout, outcome).
   - Keyboard-driven: arrow keys move, number keys set values, `Enter` confirms, `Esc` reverts.
   - Confidence indicators; only low-confidence items are queued by default, with an option to
     review all.
   - Saves corrections to the audit log.
3. **Verify**
   - Source frame and detected 4×7 board side by side.
   - Defaults to unverified boards; progress `verified / total`.
   - Previous/next, keyboard left/right, `Matches — verify` (sets provenance reviewed), and
     `Needs fix` (opens the same game in Review).
   - Optional show-all view for re-checking already verified boards.
4. **Games**
   - Sortable/filterable table: player, bet, payout, outcome, mines, confidence, date.
   - Row opens a detail panel with board and provenance.
   - Export to JSONL/Parquet.
5. **Solver**
   - Paste a screenshot from clipboard (`Ctrl+V`) or drop an image; auto-detect the board; fall
     back to a manual editor.
   - Analyze the visible board with the H8-aware MCMC belief from `simulator.belief`
     (`H8MCMCSampler`, `smoothed_mine_probabilities`) using the current mixed 8/9 live rule.
     Live defaults are 200 samples, burn-in 500, thinning 5, four chains, mixed prior
     P(8)=49/83, P(9)=34/83, and soft mine-edge λ=0.05; the sampler receives only the visible
     `Board` and never the true generated mines. The live payout model is the mixed 8/9 fit
     (`NEW_ERA_MIXED_REWARD_CONFIG`: diamond multiplier 4.9096, nine-mine bonus omitted because
     it is not supported); the legacy 1.18, all-8, and all-9 configs remain available. If the
     sampler cannot seed a chain, fall back to the exact visible-number solver with the mixed
     prior across feasible totals and label the method `Exact fallback`. The method label is
     `H8 MCMC`.
   - A compact **Strategy** dropdown selects one of four tested live variants: **H8-aware
     (200 particles)** (the default), **H8-aware (1,000 particles)**, **H8 EV (200 particles)**,
     and **H8 EV (1,000 particles)**. The particle count comes from the strategy unless a test
     passes an explicit `sample_count` override. H8-aware clicks the hidden cell with the
     lowest smoothed mine probability. H8 EV chooses the click with the highest one-step value
     `survival * (current_reward + mean_safe_reward) + perfect_probability * perfect_bonus`
     (the same formula as `H6EVAction`, using the mixed 8/9 reward config), and recommends cash-out
     when the current reward is at least that value. EV is one-step lookahead, **not a POMDP**;
     without a positive bet and current reward it falls back to the highest-survival click
     without inventing money. The selection drives manual solve, auto-solve, and the live
     overlay, which displays the strategy name and applies it on entry.
   - Paint compact `S xx%` (safe) and `B xx%` (bomb) lines on hidden cells and ring the best
     click. Percentages are approximate posterior estimates, not guarantees.
   - Sort the hidden-cell table by H8 mine probability and report the best survival, likely-safe
     and likely-mine counts, method, sample count, and elapsed time.
   - Optional **Auto-solve** checkbox (default off) with a ~200 ms single-shot debounce. It
     re-solves after a successful detection, after `Set opened`/`Set hidden`, and when toggled
     on; it never runs without a usable board. Manual `Solve` remains available.
   - Optional manual **Bet** and **Current reward** decimal fields. When both are positive, show
     an approximate cash-out hint that compares cashing out with the best click using
     `survival * (current + mean_reward) + perfect_probability * perfect_bonus`, where
     the mixed 8/9 fitted per-bet reward config is used for the live hint; the current reward is
     treated as the bot's cash-out amount. Exact fallback cannot estimate
     perfect-clear probability, so it is labelled and should not be trusted as a parity result.
     The hint is explicit decision support, not a guarantee. OCR of these amounts is future work.
   - Editing a cell or clearing the screen removes the previous percentages and best-click
     highlight so no stale overlay survives a board change.
   - The screen uses the mixed 8/9 live rule and prior directly; it does not expose a
     per-board mine-count selector, and the earlier expected-reward column is replaced by H8
     survival and the cash-out comparison. The current rules allow safe numbers 0/1/2/3 (3 is
     possible again), keep the H2 three-cell clear set, and have no flood fill. Historical
     recordings also contain 8- and 9-mine boards.
    - **Enter live solver mode** hides the main window (it stays alive) and opens a compact
      frameless always-on-top overlay at 60% opacity. The overlay periodically captures the
      screen, detects all 4×7 boards (reference 60×32 and 1.25x 75×40 cells, on both the old
      neutral skin and the darker 2026-12 skin, including its brighter hover fill and dim
      reveal fade), drops cell-sized components that fall inside its own window before grid
      grouping so its painted board can never poison detection, ignores any board that
      intersects its own window, and always chooses the lowest visible board. With no board it
      shows a "Searching for board…"
      placeholder with no stale board, probabilities, amounts, or hint; it keeps the last window
      position rather than jumping. Detection, OCR, and solving run in one background worker at a
      time; ticks during a scan are dropped (backpressure) so the UI never freezes. A
      single-entry, thread-safe analysis cache reuses the previous solve only when the full
      visible board (cell state, number, reward), Bet, Current Reward, and strategy all match;
      capture, detection, and OCR always run, so the board, amounts, and position still refresh.
      Unreadable (`None`) OCR amounts never match a numeric key, and the status shows `(cached)`
      without changing the recommendation. The overlay
      paints opened/hidden cells, numbers (zero as no digit), bag/diamond glyphs, `S`/`B`
      probabilities, the best-click ring, Bet and Current Reward (a dash when unreadable), the
      selected strategy name, method, survival, safe/mine counts, and the cash-out hint. It
      positions to the right of the board
      with a small gap, falls back to the left when the right edge would overflow, centres
      vertically, and clamps to the available screen geometry. An **Auto-position** checkbox
      (default checked) keeps the overlay attached to the board; unchecking it stops
      repositioning so the user can drag the frameless window by its header or background while
      scanning, solving, and display updates continue. Buttons, the checkbox, and the board keep
      their own mouse handling, and re-checking the box resumes auto-placement on the next
      detected board. A drag made while the box stays checked is temporary: the next detected
      board repositions the window again. **Exit live solver mode** closes the overlay and
      restores the main window.
    - Live Bet/Current Reward OCR is conservative and label-driven (`Bet: … | Current
      Reward: …`); it never guesses a missing or out-of-range amount. The scan text is read from
      the band below the board and capped to the board's horizontal span so the overlay's own
      panel cannot be mistaken for game text. Screen capture is local only; the app still makes
      no network or Discord-automation calls.
    - A compact **Completed game** card records the outcome of the round without leaving the
      screen: final `Payout`, an `Outcome` combo (cash out / perfect clear / bomb), and an
     optional tri-state **Followed advice** checkbox. **Set bomb** fills Bomb and payout `0`
     but does not log. **Send to session** validates the existing Bet field (100..30,000) and
     the payout (>= 0), derives `net = payout - bet`, takes advice from the latest solve
     (`Cash out`, `Click (col, row)`, or `No analysis`), and appends a `LiveSessionEntry` to
     `data/live_session.jsonl` via `LiveSessionStore`. Errors are inline; amounts are never
     silently corrected. The screen does not navigate away, and the Session screen reloads on
     show.
6. **Analytics**
   - Mine/reward distributions, payout fit, win rate and EV by strategy, profit/hour with CI.
   - Charts via pyqtgraph; numeric summaries with plain language.
   - Assumption panel: games/hour, bet policy, mine prior, dataset hash, seed.
7. **Live session**
   - Manual log of live rounds: bet, payout, action, optional advice text, and an explicit
     followed-advice checkbox.
   - Money is parsed as `Decimal` at the UI boundary; bet is 100..30,000, payout is >= 0, and
     net is derived as payout minus bet without silent correction.
   - Summary cards show games, mean net/game, the sample 95% CI, net/hour from
     `preferences.games_per_hour`, and the delta versus the H8-aware 200-particle mixed 8/9
     target (`+4,856.27/game` at first click `(1,3)`, 30,000 bet, and 20 games/hour;
     model-derived and in-sample).
   - Entries persist to `data/live_session.jsonl`, separate from the verified database. Corrupt
     lines are skipped with a warning. The UI clear action asks for confirmation; tests call
     `clear_session()` directly.
   - Caveat: the target is model-derived and approximate, not a guarantee of future results.
8. **Settings**
   - Persisted to `data/preferences.json` (atomic writes; missing/corrupt files fall back to
     defaults without touching the verified database).
   - Theme (dark/light) with live preview; analysis defaults for games/hour, simulations, and
     the Review confidence threshold.
   - Read-only data directory, database path/state/size, stored game count, and saved crop
     profiles. "Open data folder" uses the desktop file manager. Environment-variable changes
     require a restart; the screen never edits or moves the verified DB.

## Design system

Apply these design principles proportionally (the original prompt notes are local-only):

- Human, outcome-oriented labels; errors inline and immediate; no jargon in the UI.
- 60-30-10 palette; no pure black/white; dark mode reduces contrast and saturates accents.
- Status colors: green success, red error, amber warning; disabled elements grayed.
- One readable font; spacing rhythm with intentional grouping; avoid uniform spacing.
- Skeleton/progress indicators for long work; no blocking modals.
- One primary button per action; icons with familiar meanings.
- Implemented with Qt Style Sheets (QSS), theme tokens in one module; light and dark.

## Architecture

- `ui/app.py` — application bootstrap and dependency wiring.
- `ui/main_window.py` — navigation shell.
- `ui/screens/*` — one module per screen.
- `ui/live_session.py` — Qt-free live-session JSONL store and summary statistics.
- `ui/live_scan.py` — Qt-free board selection, scan orchestration, DPI mapping, and overlay
  placement used by the live overlay.
- `ui/live_overlay.py` — frameless always-on-top overlay widget and its single background scan
  worker; all capture/detector/OCR/analyzer dependencies are injected.
- `ui/widgets/board_view.py` — custom painted 4×7 board; handles mouse and keyboard.
- `ui/theme/` — tokens, QSS, icon assets.
- Services (ingest, solver, analytics) are plain Python and testable without Qt; the UI calls
  them through a thin adapter. No business logic in widgets.
- Long work runs in `QThreadPool`; results return via signals; cancellation is cooperative.
- Persistence through the repository; no direct SQL in the UI.

## Packaging

- Entry point `niko_sweeper.ui.app:main`; `--version` exits without Qt and `--smoke` constructs the
  window with `QT_QPA_PLATFORM=offscreen`.
- One-dir PyInstaller spec `packaging/NikoSweeper.spec`; collects PySide6, pyqtgraph, SciPy,
  matplotlib, PyAV/OpenCV, RapidOCR and ONNX Runtime; excludes tests and unused OpenGL/numba.
- Optional icon: the spec uses `packaging/app_icon.ico` when it exists and otherwise passes
  `icon=None`, so it never fails without an icon. Both `packaging/app_icon.ico` and
  `packaging/app_icon.png` are git-ignored; a user-supplied local `.ico` is picked up by local
  builds, while the GitHub CI artifact uses the default icon unless the icon is committed or
  supplied separately.
- GitHub Actions `windows-latest` (`.github/workflows/package.yml`) builds `NikoSweeper.exe`,
  runs both smoke flags, uploads `NikoSweeper-windows-x64.zip`, and attaches it to tag releases.
- Packaged runtime data lives under `%LOCALAPPDATA%\NikoSweeper` unless environment overrides
  are supplied. The app is offline; no auto-update or code signing.

## Testing

- Headless smoke tests with `QT_QPA_PLATFORM=offscreen`: window constructs, navigation switches,
  board widget renders, solver screen updates from a fixture request, Verify navigation and
  verification mark work, and the Session screen logs/loads/clears entries. Live-overlay tests
  inject a fake capture, detector, OCR reader, and analyzer so no real screenshot is taken; they
  cover searching/no-board, auto-solve rendering, scan failure, the default-on Auto-position
  checkbox, manual dragging that survives later scans, snapping after re-checking, controls
  still responding, entering/exiting live mode restoring the hidden main window and its
  auto-solve state, the `(cached)` status marker, and cache clearing on enter/exit and strategy
  changes.
- Pure tests cover lowest-board selection, ignoring the overlay footprint, right/left/clamped
  placement, DPI pixel mapping, multi-board and 1.25x detection, Bet/Reward text variants, and
  the analysis cache key (board state/number/reward, Bet, Current Reward, strategy, with `None`
  distinct from numeric) plus hit/miss/clear behavior.
- Service-level tests cover behavior; do not test Qt internals.
- Manual E2E checklist in stage 6: import → review → games → solver → analytics → export.
