# Niko Sweeper Solver 0.3.0

Local desktop analytics for the "sweeper" mini-game in a Discord bot. It reconstructs 4x7
boards from recordings, fits the current generator and payout rules, solves live boards, and
compares first-click and continuation strategies against seeded simulations.

> Analysis and decision support only. This project does not automate Discord, does not use
> tokens or self-bots, and makes no network calls to Discord. It is not affiliated with the bot
> or Discord.

## The short answer

The current live era is an all-8-mine, H8-era game. On the 2026-12-08 first-click tournament at
a **30,000 bet**, the best finalist cell was `(3,3)` for both tested 200-particle strategies:

| Strategy | First click | Mean net/game | 95% CI | Net/hour |
|---|---:|---:|---:|---:|
| H8-aware 200 | `(3,3)` | **+6,375.37** | +5,308.80 to +7,556.13 | +127,507.48 |
| H8 EV 200 | `(3,3)` | **+6,908.82** | +5,901.19 to +8,041.21 | +138,176.44 |

These are model-derived, in-sample, synthetic results: both the H8 generator and the all-8
payout are fitted statistical models, and `(3,3)` was selected using the same screening data
that chose the finalists. The screening leader `(2,4)` did not win the 2,000-game finalist
round, and the finalist confidence intervals overlap. This is not a live profitability proof.

The earlier hardened-era (H5/H6, mostly all-9) samples were negative for random starts and
their best-cell intervals included zero. Those results are historical and do not describe the
current all-8 era.

## What's new in 0.3.0

- **Live solver overlay**: hide the main window and use a compact 60%-opacity, always-on-top
  panel that scans the screen, selects the lowest visible board, ignores its own painted board,
  OCRs the Bet/Current Reward text, and auto-solves.
- **Strategy dropdown**: H8-aware 200 (default), H8-aware 1,000, H8 EV 200, and H8 EV 1,000.
  The selected strategy drives manual solve, auto-solve, and the overlay.
- **H8-era defaults**: `H8MCMCSampler` with 200 samples, burn-in 500, thinning 5, four chains,
  and soft mine-edge `lambda=0.48`; all-8 payout `NEW_ERA_ALL8_REWARD_CONFIG`; exact-8 live
  rule. The legacy H6 belief and older payout configs remain available for historical boards.
- **H8 refit**: the 2026-12-08 audit keeps H8 and moves the edge penalty from the earlier 0.45
  fit to 0.48 (0.45 is kept as `H8_LEGACY_EDGE_LAMBDA`).
- **First-click tournament at 30,000**: 28 cells, 300 screening games per cell per strategy,
  six finalists re-run at 2,000 games per cell per strategy.
- **Overlay quality of life**: auto-position (right, then left, clamped), manual drag while
  auto-position is off, a one-entry analysis cache for identical scans, single-worker
  backpressure, and a fix for a full-screen frame leak per scan.
- **Session target** moved to the all-8 H8-aware 200 benchmark at 30,000: `+6,375.37/game` at
  `(3,3)`.

## Current game rules

- Board is **4 columns x 7 rows = 28 cells**; coordinates are `(col, row)`, both 0-based.
- Adjacency is orthogonal only, so a number is `0..4`.
- The current live version has **exactly 8 mines**. Historical recordings still contain 8 or
  9, and the stored data/model code accepts both.
- The board is generated on the first click, which is always safe. The first click opens the
  **H2 clear set**: the clicked cell plus two orthogonal neighbours, three cells total.
- There is **no flood fill**. Opening a zero reveals only that cell; every other cell must be
  opened separately.
- Safe cells with **3 adjacent mines are allowed again** in the current era; the legacy
  hardened version forbade them. Four-in-a-row mine runs are no longer absolutely forbidden:
  3 of the 103 2026-12-07 boards and 2 four-runs across the 53 2026-12-08 boards appear.
- The player may cash out after any safe click. Cash-out pays accumulated rewards only; a bomb
  loses the bet and does not pay accumulated rewards. A perfect clear pays accumulated rewards
  plus a bonus.
- Every non-mine cell carries a money bag or a diamond; diamonds are rarer and pay more.
- Bets are bounded to `100..30,000`; all-in is impossible.

## Observed 2026-12-08 sample

The current-era recording contributes 53 games: 38 wins and 15 bombs, all with exactly 8
mines. Bets range from 100 to 20,000, so the raw mean net of -306.64/game is driven by the
mixed stakes and is not directly comparable to the 30,000-bet synthetic benchmark below.

![Observed net distribution for 53 games](docs/images/observed_net_53.png)

*Observed net per game (`payout - bet`) for the 53 current-era games. Red bars are net losses,
green bars are net wins, and the dotted line is the raw sample mean.*

## Current generator: H8

The current era is modelled by **H8**:

- **H7 connectivity is a hard constraint**: every non-mine cell must belong to one orthogonally
  4-connected component. This holds in **642/642** observed boards across both eras; the
  one-sided 95% upper bound on the violation rate is 0.4655%.
- **Soft mine-edge dispersion**: an H7-valid uniform placement is accepted with probability
  `exp(-0.48 * E)`, where `E` is the number of unordered orthogonal mine-mine edges.
- H8 deliberately has no hard no-four-run or no-3-adjacent rule, so the new-era safe
  three-adjacent cells and rare four-runs remain possible.

On the 2026-12-08 audit, H8 is selected (summary distance 0.221, posterior-predictive
p≈0.58) while H1-H7 are rejected. The finer refit on the combined 156 all-8 boards keeps H8
and moves `lambda` from 0.45 to 0.48; the 0.48-0.50 region is flat. H8 is a one-parameter
**statistical** model, not the confirmed original algorithm.

![H8 generator audit summary distances](docs/images/h8_generator_fit.png)

*H1-H8 summary distance on the 53-board 2026-12-08 audit (lower is better). H8 is selected
with posterior-predictive p=0.575; H1-H7 are rejected at p<=0.005. The audit is a summary
check, not an exact likelihood.*

The legacy hardened version is modelled by **H5** (no safe cell with 3 or 4 adjacent mines, no
four-in-a-row) and **H6** (H5 hard rules plus a soft three-run penalty `exp(-lambda * n3)`,
`lambda=1.0`). H1-H6 remain in the code for historical data; H8 must not be applied to
hardened-era recordings without approval.

## Current all-8 payout model

The live payout model is `NEW_ERA_ALL8_REWARD_CONFIG`, fitted on the 103 all-8 2026-12-07
games; all current examples and benchmarks use a 30,000 bet:

```text
payout = bet * max(0,
    base
  + bag_fraction * (bags + diamond_multiplier * diamonds)
  + perfect_bonus * perfect_clear)
```

| Term | Value |
|---|---:|
| base bet fraction | -0.05030675 |
| bag bet fraction | 0.09356727 |
| diamond multiplier | **3.9229** (bootstrap 95% CI 3.769 to 4.154) |
| diamond probability, all safe cells | 0.01748 = 36/2060 |
| diamond probability, opened cells (audit) | 0.01342 = 16/1192 |
| perfect-clear bonus bet fraction | 0.13167075 |
| mine9 bonus | 0 (not modelled) |

The fit uses 53 non-bomb wins (39 cash-outs, 14 perfect clears) and excludes 50 bombs. Fit
statistics are R² 0.99983, RMSE 321.32, and MAE 181.61. The constrained 1.18 premium model has
R² 0.9915 and RMSE 2261.11. Only 13 diamonds appear in the winning rows, so the 3.9229
multiplier is a small-sample estimate and conflicts with the developer's 1.167-1.20 statement.
The all-safe-cell diamond rate is used because the simulator samples every safe cell; the
opened-cell rate is biased by opening choices and is kept only as an audit.

![All-8 payout fit, observed versus predicted](docs/images/payout_all8_fit.png)

*Observed versus predicted payout for the 53 non-bomb wins in the 2026-12-07 all-8 sample.
The dashed line is parity; R² is 0.99983 and RMSE is 321.32. Bombs are excluded because a bomb
pays zero by rule. The fit is model-derived and has only 13 winning-row diamonds.*

Legacy configs are retained: the hardened-era model uses the constrained 1.18 diamond
multiplier, and the all-9 new-era config remains available. Live Solver defaults to all-8.

## Live solver

- **Default belief**: `H8MCMCSampler` with 200 samples, burn-in 500, thinning 5, four chains,
  and soft mine-edge `lambda=0.48`. The sampler receives only the visible board, never the true
  generated mines. If it cannot seed an H8 chain, the solver falls back to exact
  visible-number counting with `mine_count=8` and labels the result `Exact fallback`.
- **Strategy dropdown**: H8-aware 200 (default), H8-aware 1,000, H8 EV 200, and H8 EV 1,000.
  H8-aware clicks the hidden cell with the lowest smoothed mine probability. H8 EV chooses the
  click with the highest one-step value

  ```text
  survival * (current_reward + mean_safe_reward) + perfect_probability * perfect_bonus
  ```

  and recommends cash-out when the current reward is at least that value. EV is one-step
  lookahead, not a POMDP; without a positive bet and current reward it falls back to the
  highest-survival click. The selected strategy drives manual solve, auto-solve, and the
  overlay, which displays its name.
- **Live solver mode**: the Solver screen hides the main window and opens a compact frameless
  always-on-top overlay at **60% opacity**. It captures the active screen, detects every 4x7
  board at the reference and 1.25x UI scales, selects the **lowest** visible board, and drops
  components inside its own window so its painted board cannot poison detection. It OCRs the
  unfinished-game `Bet: ... | Current Reward: ...` text conservatively and auto-solves without
  a Solve button.
- **Placement**: the overlay sits to the right of the board, falls back to the left when there
  is no room, and clamps to the available screen geometry. An **Auto-position** checkbox is on
  by default; unchecking it stops snapping so the frameless panel can be dragged manually
  while scanning continues. Re-checking resumes placement on the next detected board.
- **Cache**: a single-entry, thread-safe cache reuses the previous H8 analysis when the visible
  board, Bet, Current Reward, and strategy are identical. Capture, detection, and OCR still
  run every tick; only the solve is skipped, and the status shows `(cached)`. The cache is
  cleared on enter/exit and on strategy changes.
- **Background work**: capture, OCR, and solving run in one worker at a time; ticks during a
  scan are dropped (backpressure), so the UI does not freeze. The overlay explicitly releases
  each full-screen capture, fixing a leak of roughly 5.9 MiB per scan on a 1920x1080 display.
- **Numbers and amounts**: opened/hidden cells, numbers, reward glyphs, safe/bomb percentages,
  the best-click ring, Bet/Current Reward (a dash when unreadable), the selected strategy, and
  the cash-out hint are painted on the overlay. Live cell corrections are not available in the
  overlay; they remain on the main Solver screen.

## First-click tournament 2026-12-08

All 28 first clicks are safe by rule, so the tournament measures the H2 clear set and the
continuation value, not click safety. It ran at a **30,000 bet**, 20 games/hour, H8 generator
`lambda=0.48`, seed 20261208, and 16 workers:

- screening: 28 cells x 300 games x two strategies (`h8_aware_200`, `h8_ev_200`);
- finalists: the top six cells re-run at 2,000 games per cell per strategy, paired and sharded;
- ranking: mean of the two strategies' screening means, then the better worst-strategy mean.

![H8 first-click screening heatmaps](docs/images/h8_first_click_heatmaps.png)

*Screening mean net per game for all 28 cells under H8-aware 200 (left) and H8 EV 200 (right),
300 games per cell per strategy at a 30,000 bet. These are screening means only; the confidence
intervals are wide and the finalist rerun below is the higher-budget result.*

Selected six from screening:

| Rank | Cell | Kind | Ranking mean | Worst-strategy mean |
|---:|---|---:|---:|---:|
| 1 | `(2,4)` | interior | 7,372.31 | 5,324.71 |
| 2 | `(1,3)` | interior | 7,317.84 | 7,230.46 |
| 3 | `(1,5)` | interior | 6,303.31 | 6,226.47 |
| 4 | `(3,3)` | edge | 6,108.19 | 4,832.40 |
| 5 | `(3,1)` | edge | 6,063.43 | 4,901.87 |
| 6 | `(2,3)` | interior | 5,339.37 | 4,935.88 |

2,000-game finalist results:

| Cell | H8-aware 200 mean (95% CI) | H8 EV 200 mean (95% CI) |
|---|---:|---:|
| `(2,4)` | 5,631.16 (4,475.55 to 6,768.18) | 4,691.85 (3,538.56 to 5,872.03) |
| `(1,3)` | 6,251.65 (5,089.13 to 7,336.99) | 5,500.87 (4,345.20 to 6,668.71) |
| `(1,5)` | 4,166.34 (3,095.36 to 5,312.65) | 4,184.23 (3,101.02 to 5,271.98) |
| `(3,3)` | **6,375.37** (5,308.80 to 7,556.13) | **6,908.82** (5,901.19 to 8,041.21) |
| `(3,1)` | 4,141.65 (3,121.25 to 5,116.44) | 4,137.12 (3,163.24 to 5,113.08) |
| `(2,3)` | 4,764.44 (3,608.56 to 5,893.58) | 4,959.38 (3,824.91 to 6,141.29) |

![H8 finalist comparison](docs/images/h8_finalists.png)

*2,000-game finalists with 95% confidence intervals at a 30,000 bet. `(3,3)` (highlighted) is
the best point estimate for both strategies, but the intervals overlap and this is an in-sample,
model-derived result.*

![Screening-to-finalist rank change](docs/images/h8_screening_vs_finalist.png)

*Descriptive ranking shift from the 300-game screening to the 2,000-game finalist rerun, using
the mean of both strategies. The screening leader `(2,4)` drops to third while `(3,3)` moves
from fourth to first. No confidence intervals are shown in this rank view.*

`(3,3)` wins the finalist round for both strategies (net/hour +127,507.48 for H8-aware 200 and
+138,176.44 for H8 EV 200), but the screening leader `(2,4)` did not. The finalist confidence
intervals overlap, and the whole result is model-derived and in-sample; `(3,3)` is a candidate,
not a proven optimal first click.

## Session target

The Session screen compares the live log against the H8-aware 200-particle all-8 benchmark at
first click `(3,3)`, **30,000 bet**, and 20 games/hour: **+6,375.37/game** (95% CI +5,308.80 to
+7,556.13, +127,507.48/hour). `TARGET_MEAN_NET` in the code carries this value. It is
model-derived and in-sample, not a guarantee.

## Install and run

1. Download `NikoSweeper-windows-x64.zip` from GitHub Releases.
2. Extract it and run `NikoSweeper.exe`.
3. If SmartScreen warns, choose "More info" -> "Run anyway". There is no installer and no code
   signing.
4. Runtime data lives under `%LOCALAPPDATA%\NikoSweeper` unless `NIKO_DATA_DIR` or
   `NIKO_DATABASE_URL` overrides it.

The public repository does not include the recordings, databases, or verified exports. A fresh
install starts empty.

## Use

1. Import a recording or open a live board.
2. Review and verify parsed rounds; only verified games feed analytics.
3. In the live Solver, enter bet/current reward/payout and solve manually, or choose
   **Enter live solver mode** to scan the screen with the always-on-top overlay.
4. In live mode, keep the game board visible; the overlay auto-detects, OCRs the amounts, and
   auto-solves the lowest board. Press **Exit live solver mode** to restore the main window.
5. Log completed rounds in Session or send them from Solver.
6. Treat every recommendation as decision support, not a promise.

## Limitations

- The all-8 evidence is small: 103 games in the 2026-12-07 fit and 53 games in the 2026-12-08
  audit; the payout model has only 53 non-bomb wins and 13 winning-row diamonds.
- H8 is a fitted one-parameter statistical model, not the confirmed generator. H5/H6 remain the
  legacy models for hardened-era data.
- The first-click tournament is synthetic and in-sample. Screening and finalist confidence
  intervals overlap, and `(3,3)` came from the same data used to select finalists.
- The diamond multiplier 3.9229 is a small-sample estimate that conflicts with the developer's
  1.167-1.20 statement; the all-9 and legacy configs give different values.
- The live sampler assumes exactly eight mines and drops the H2 first-click prior.
- Live number entry and cell corrections remain manual on the main Solver screen; the overlay
  only auto-reads Bet/Current Reward and does not accept manual cell corrections.
- OCR and board detection are conservative: unreadable amounts show a dash, and ambiguous
  boards are flagged. Multi-monitor and Windows DPI scaling are handled by mapping captured
  pixels to logical coordinates, but unusual skins, scaling, or overlapping windows can still
  defeat detection.
- The selected strategy is not persisted across application restarts.
- The overlay cache holds only one analysis entry.
- Session confidence intervals show sampling noise, not model uncertainty.

## Reproduce

```bash
uv sync --all-extras

# Generator audit: 2026-12-08 sample with the H8 lambda-0.48 refit.
uv run niko generator-audit --jsonl data/games_2026-12-08.jsonl \
  --old-jsonl data/games_2026-12-07.jsonl \
  --old9-jsonl data/games_2026-12-05_corrected.jsonl \
  --out data/reports/generator_2026-12-08 --seed 0 \
  --simulations 1000 --legacy-simulations 300 --soft-mine-edge-lambda 0.48

# All-8 payout fit and report at a 30,000 bet.
uv run niko report --jsonl data/games_2026-12-07.jsonl \
  --out data/reports/payout_2026-12-07 --payout-mode all8 --generator-era new \
  --simulations 500 --seed 0 --bet 30000

# First-click tournament at a 30,000 bet.
uv run niko first-click-h8-tournament --games 300 --finalist-games 2000 --finalists 6 \
  --variants h8_aware_200,h8_ev_200 --bet 30000 --seed 20261208 \
  --soft-mine-edge-lambda 0.48 --out data/reports/first_click_h8_2026-12-08

# Desktop app and live solver.
uv run niko-sweeper
```

Local verified data and experiment chunks stay in `data/` and are not committed. The reports
above are local artifacts; exact reproduction requires the local verified dataset.

## Development

Python 3.12, uv, Pydantic v2, SQLAlchemy + SQLite, NumPy/pandas/SciPy/statsmodels/DuckDB,
PyAV/OpenCV/RapidOCR, PySide6 + pyqtgraph, Typer/Rich, pytest/Hypothesis, ruff/mypy, and GitHub
Actions.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -m "not slow and not vision and not ui"
QT_QPA_PLATFORM=offscreen uv run pytest -m ui
```

Windows packaging builds a one-dir PyInstaller ZIP in CI:

```bash
uv run pyinstaller packaging/NikoSweeper.spec --noconfirm --clean
```

See [`docs/RELEASING.md`](docs/RELEASING.md) for maintainer release steps.

## Roadmap

- [x] 0.3.0 H8-era generator, all-8 payout, live overlay, and first-click tournament
- [x] 0.2.0 data/model/strategy update and README overhaul
- [x] 0.1.x first public release
- [ ] OCR of the game header and nonzero digits
- [ ] Session filters/export
- [ ] More real current-era games and payout validation
- [ ] Exact POMDP study only as research

## Credits

Niko Discord bot originally created by DUDerino. Niko character originally created by Future Cat
Games for OneShot. Character images remain copyright their respective owners. This project is
not affiliated with the Niko Discord bot or OneShot.

## License

MIT. See [`LICENSE`](LICENSE).
