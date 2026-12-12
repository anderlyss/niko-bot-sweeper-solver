# Niko Sweeper Solver 0.3.0

Local desktop analytics for the "sweeper" mini-game in a Discord bot. It reconstructs 4x7
boards from recordings, fits the current generator and payout rules, solves live boards, and
compares first-click and continuation strategies against seeded simulations.

> Analysis and decision support only. This project does not automate Discord, does not use
> tokens or self-bots, and makes no network calls to Discord. It is not affiliated with the bot
> or Discord.

## The short answer

The current live era is the **mixed 8/9-mine H8 era** (restored on 2026-12-10). On the
2026-12-11 first-click tournament at a **30,000 bet**, the best finalist cell was `(1,3)` for
both tested 200-particle strategies:

| Strategy | First click | Mean net/game | 95% CI | Net/hour |
|---|---:|---:|---:|---:|
| H8-aware 200 | `(1,3)` | **+4,856.27** | +3,899.11 to +5,863.69 | +97,125.45 |
| H8 EV 200 | `(1,3)` | **+5,053.06** | +4,088.77 to +6,083.40 | +101,061.14 |

These are model-derived, in-sample, synthetic results: the H8 generator and the mixed 8/9
payout are fitted statistical models, and `(1,3)` was selected using the same screening data
that chose the finalists. The finalist confidence intervals overlap. This is not a live
profitability proof.

The old all-8 tournament from 2026-12-08 selected `(3,3)`; it is historical provenance only and
does not describe current play. The earlier hardened-era H5/H6 samples are also historical.

## What's new in 0.3.0

- **Mixed 8/9 live defaults**: `H8MCMCSampler` with 200 samples, burn-in 500, thinning 5, four
  chains, mixed prior `P(8)=49/83`, `P(9)=34/83`, and soft mine-edge `lambda=0.05`; mixed payout
  `NEW_ERA_MIXED_REWARD_CONFIG`; exact visible-number fallback also uses the mixed prior.
- **Live solver overlay**: hide the main window and use a compact 60%-opacity, always-on-top
  panel that scans the screen, selects the lowest visible board, ignores its own painted board,
  OCRs the Bet/Current Reward text, and auto-solves.
- **Strategy dropdown**: H8-aware 200 (default), H8-aware 1,000, H8 EV 200, and H8 EV 1,000.
  The selected strategy drives manual solve, auto-solve, and the overlay.
- **Mixed first-click tournament at 30,000**: 28 cells, 300 screening games per cell per
  strategy, six finalists re-run at 2,000 games per cell per strategy; `(1,3)` wins for both
  strategies.
- **Mixed payout refit**: diamond multiplier 4.9096; the nine-mine coefficient is not supported
  and is stored as zero.
- **Overlay quality of life**: auto-position (right, then left, clamped), manual drag while
  auto-position is off, a one-entry analysis cache for identical scans, single-worker
  backpressure, and the full-screen frame leak fix.
- **Session target** moved to the mixed H8-aware 200 benchmark at 30,000: `+4,856.27/game` at
  `(1,3)`.

## Current game rules

- Board is **4 columns x 7 rows = 28 cells**; coordinates are `(col, row)`, both 0-based.
- Adjacency is orthogonal only, so a number is `0..4`.
- The current live version generates **both 8- and 9-mine boards**. The 2026-12-11 sample has
  48 eight-mine and 33 nine-mine boards; the Laplace prior is `P(8)=49/83`, `P(9)=34/83`.
- The board is generated on the first click, which is always safe. The first click opens the
  **H2 clear set**: the clicked cell plus two orthogonal neighbours, three cells total.
- There is **no flood fill**. Opening a zero reveals only that cell; every other cell must be
  opened separately.
- Safe cells with **3 adjacent mines are allowed** in the current era; four-in-a-row mine runs
  are no longer absolutely forbidden. H8 permits the rare three-adjacent safe cells and four-runs
  seen in the mixed sample.
- The player may cash out after any safe click. Cash-out pays accumulated rewards only; a bomb
  loses the bet and does not pay accumulated rewards. A perfect clear pays accumulated rewards
  plus a bonus.
- Every non-mine cell carries a money bag or a diamond; diamonds are rarer and pay more.
- Bets are bounded to `100..30,000`; all-in is impossible.

## Observed 2026-12-11 sample

The current mixed recording contributes 81 games: 44 wins and 37 bombs, with 48 eight-mine and
33 nine-mine boards. Bets range from 100 to 6,969, so the raw mean net of -79.49/game is driven
by the mixed stakes and is not directly comparable to the 30,000-bet synthetic benchmark.

![Observed net distribution for 81 games](docs/images/observed_net_81.png)

*Observed net per game (`payout - bet`) for the 81 mixed-era games. Red bars are net losses,
green bars are net wins, and the dotted line is the raw sample mean.*

## Current generator: H8 mixed 8/9

The current era is modelled by **H8**:

- **H7 connectivity is a hard constraint**: every non-mine cell must belong to one orthogonally
  4-connected component. This holds in **723/723** observed boards across the mixed, all-8, and
  legacy samples.
- **Soft mine-edge dispersion**: an H7-valid uniform placement is accepted with probability
  `exp(-0.05 * E)`, where `E` is the number of unordered orthogonal mine-mine edges.
- The mine count is drawn from the mixed prior `(49/83, 34/83)`, the Laplace-smoothed estimate
  from 48 eights and 33 nines. The raw `P(8)` is 0.5926 with a Wilson 95% interval of about
  0.484-0.693.
- H8 has no hard no-four-run or no-3-adjacent rule, so the current era can still show safe cells
  with three adjacent mines and rare four-runs.

On the 81-board 2026-12-11 audit, H8 is selected (summary distance 0.210, posterior-predictive
p=0.690), H7 is the connectivity baseline (0.252, p=0.540), and H1-H6 are rejected (p<=0.030).
The single-lambda minimum is a flat 0.0-0.05 region; a count-specific lambda is not adopted
because the 48/33 split does not justify the extra parameter. H8 remains a one-parameter
**statistical** model, not the confirmed original algorithm.

The previous all-8 fits are kept only for reproducing historical artifacts:
`H8_ALL8_EDGE_LAMBDA=0.48` (2026-12-07/08) and `H8_LEGACY_EDGE_LAMBDA=0.45` (the original coarse
fit). The legacy hardened **H5/H6** models remain for historical recordings.

![Mixed H8 generator audit summary distances](docs/images/mixed_generator_fit.png)

*H1-H8 summary distance on the 81-board mixed audit (lower is better). H8 is selected with
posterior-predictive p=0.690; H7 is the connectivity baseline, and H1-H6 are rejected. The audit
is a summary check, not an exact likelihood.*

## Current mixed payout model

The live payout model is `NEW_ERA_MIXED_REWARD_CONFIG`, fitted on the 81-game mixed sample; all
current examples and benchmarks use a 30,000 bet:

```text
payout = bet * max(0,
    base
  + bag_fraction * (bags + diamond_multiplier * diamonds)
  + perfect_bonus * perfect_clear)
```

| Term | Value |
|---|---:|
| base bet fraction | -0.08556893 |
| bag bet fraction | 0.09249661 |
| diamond multiplier | **4.9096** (bootstrap 95% CI 4.301 to 5.572) |
| diamond probability, all safe cells | 0.01827347 = 29/1587 |
| diamond probability, opened cells (audit) | 0.01674877 = 17/1015 |
| perfect-clear bonus bet fraction | 0.10923001 |
| mine9 bonus | 0 (not supported; omitted) |

The fit uses 44 non-bomb wins (31 eight-mine, 13 nine-mine; 17 perfect clears) and excludes 37
bombs. Fit statistics are R² 0.98905, RMSE 345.26, and MAE 171.73. The constrained 1.18 premium
model has R² 0.97175 and RMSE 554.43. Only 15 diamonds appear in the winning rows, so the 4.9096
multiplier is a small-sample estimate and conflicts with the developer's 1.167-1.20 statement.

The nine-mine payout coefficient is **not supported**: the full model estimates a 0.060406 bet
fraction with robust 95% CI -0.0001 to 0.1209, and adding the term worsens payout-space RMSE
(349.84 versus 345.26 without it). The selected config therefore stores the nine-mine bonus as
zero; the raw coefficient and interval remain in the fit diagnostic. The all-safe-cell diamond
rate is used because the simulator samples every safe cell; the opened-cell rate is biased by
opening choices and is kept only as an audit.

Legacy configs are retained: the hardened-era model uses the constrained 1.18 diamond
multiplier, and the all-8 and all-9 new-era configs remain available. Live Solver defaults to
mixed.

![Mixed 8/9 payout fit, observed versus predicted](docs/images/mixed_payout_fit.png)

*Observed versus predicted payout for the 44 non-bomb wins in the 2026-12-11 mixed sample. The
dashed line is parity; R² is 0.98905 and RMSE is 345.26. The nine-mine bonus is omitted because
it is not supported, and bombs are excluded because a bomb pays zero by rule.*

## Live solver

- **Default belief**: `H8MCMCSampler` with 200 samples, burn-in 500, thinning 5, four chains,
  mixed prior `P(8)=49/83`, `P(9)=34/83`, and soft mine-edge `lambda=0.05`. The sampler receives
  only the visible board, never the true generated mines. If it cannot seed a chain, the solver
  falls back to exact visible-number counting with the mixed prior and labels the result
  `Exact fallback`.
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

## First-click tournament 2026-12-11

All 28 first clicks are safe by rule, so the tournament measures the H2 clear set and the
continuation value, not click safety. It ran at a **30,000 bet**, 20 games/hour, H8 generator
`lambda=0.05`, mixed prior `(49/83, 34/83)`, and the mixed payout:

- screening: 28 cells x 300 games x two strategies (`h8_aware_200`, `h8_ev_200`);
- finalists: the top six cells re-run at 2,000 games per cell per strategy, paired and sharded;
- ranking: mean of the two strategies' screening means, then the better worst-strategy mean.

![Mixed H8 first-click screening heatmaps](docs/images/mixed_first_click_heatmaps.png)

*Screening mean net per game for all 28 cells under H8-aware 200 (left) and H8 EV 200 (right),
300 games per cell per strategy at a 30,000 bet. These are screening means only; the confidence
intervals are wide and the finalist rerun below is the higher-budget result.*

Selected six from screening:

| Rank | Cell | Kind | Ranking mean | Worst-strategy mean |
|---:|---|---:|---:|---:|
| 1 | `(1,3)` | interior | 5,941.99 | 5,367.19 |
| 2 | `(2,4)` | interior | 5,312.56 | 4,195.92 |
| 3 | `(1,2)` | interior | 5,218.81 | 5,163.23 |
| 4 | `(2,3)` | interior | 4,659.41 | 4,480.13 |
| 5 | `(2,2)` | interior | 4,013.63 | 4,001.87 |
| 6 | `(0,3)` | edge | 3,987.53 | 3,634.93 |

2,000-game finalist results:

| Cell | H8-aware 200 mean (95% CI) | H8 EV 200 mean (95% CI) |
|---|---:|---:|
| `(1,3)` | **4,856.27** (3,899.11 to 5,863.69) | **5,053.06** (4,088.77 to 6,083.40) |
| `(2,4)` | 4,306.58 (3,269.96 to 5,267.56) | 3,959.64 (3,016.85 to 5,010.01) |
| `(1,2)` | 3,620.14 (2,644.68 to 4,580.86) | 3,396.47 (2,454.22 to 4,380.81) |
| `(2,3)` | 4,687.66 (3,701.34 to 5,680.05) | 3,956.44 (2,908.79 to 4,930.89) |
| `(2,2)` | 4,031.39 (3,058.70 to 5,008.19) | 3,309.87 (2,314.54 to 4,243.53) |
| `(0,3)` | 3,685.69 (2,787.69 to 4,653.12) | 3,189.33 (2,256.34 to 4,150.96) |

![Mixed H8 finalist comparison](docs/images/mixed_finalists.png)

*2,000-game finalists with 95% confidence intervals at a 30,000 bet. `(1,3)` (highlighted) is
the best point estimate for both strategies, but the intervals overlap and this is an in-sample,
model-derived result.*

![Mixed screening-to-finalist rank change](docs/images/mixed_screening_vs_finalist.png)

*Descriptive ranking shift from the 300-game screening to the 2,000-game finalist rerun, using
the mean of both strategies. `(1,3)` stays first, while `(2,3)` moves up and `(1,2)` moves down.
No confidence intervals are shown in this rank view.*

`(1,3)` wins the finalist round for both strategies (net/hour +97,125.45 for H8-aware 200 and
+101,061.14 for H8 EV 200). The finalist confidence intervals overlap, and the whole result is
model-derived and in-sample; `(1,3)` is a candidate, not a proven optimal first click. The
2026-12-08 all-8 tournament and its `(3,3)` result are historical only.

## Session target

The Session screen compares the live log against the mixed H8-aware 200-particle benchmark at
first click `(1,3)`, **30,000 bet**, and 20 games/hour: **+4,856.27/game** (95% CI +3,899.11 to
+5,863.69, +97,125.45/hour). `TARGET_MEAN_NET` in the code carries the exact mixed value
`4856.272585896841157587036125`. It is model-derived and in-sample, not a guarantee.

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

- The mixed evidence is small: 81 games (48 eight-mine and 33 nine-mine), and the payout model
  has only 44 non-bomb wins and 15 winning-row diamonds.
- The mine-count prior is uncertain: raw `P(8)` is 0.5926 with a Wilson 95% interval of about
  0.484-0.693. H8 is a fitted one-parameter statistical model, not the confirmed generator.
- The nine-mine payout coefficient is not supported (CI includes zero and it worsens RMSE) and
  is omitted rather than forced.
- The diamond multiplier 4.9096 is a small-sample estimate that conflicts with the developer's
  1.167-1.20 statement; the all-8, all-9, and legacy configs give different values.
- The first-click tournament is synthetic and in-sample. Screening and finalist confidence
  intervals overlap, and `(1,3)` came from the same data used to select finalists.
- The live sampler uses the mixed prior but drops the H2 first-click prior.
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

# Generator audit: 2026-12-11 mixed 8/9 sample, lambda=0.05.
uv run python data/reports/generator_2026-12-11/build_audit.py

# Mixed 8/9 payout fit and report at a 30,000 bet.
uv run niko report --jsonl data/games_2026-12-11.jsonl \
  --out data/reports/payout_2026-12-11 --payout-mode mixed --generator-era new \
  --bet 30000 --simulations 300 --seed 0

# Mixed first-click tournament at a 30,000 bet.
uv run niko first-click-h8-tournament --games 300 --finalist-games 2000 --finalists 6 \
  --variants h8_aware_200,h8_ev_200 --bet 30000 --seed 20261208 \
  --mine-prior 0.5903614457831325,0.40963855421686746 \
  --soft-mine-edge-lambda 0.05 --payout-mode mixed \
  --out data/reports/first_click_h8_2026-12-11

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

- [x] 0.3.0 mixed 8/9 generator/payout, live overlay, and mixed first-click tournament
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
