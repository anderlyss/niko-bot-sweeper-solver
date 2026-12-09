# Niko Sweeper Solver 0.3.0

Local desktop analytics for the “sweeper” mini-game in a Discord bot. It reconstructs 4×7
boards, fits the generator and payout rules, solves live boards, and compares strategies against
simulated benchmarks.

> Analysis and decision support only. This project does not automate Discord, does not use
> tokens or self-bots, and is not affiliated with the bot or Discord.

## The short answer

**The game is negative for random first clicks. Best-cell candidates have positive point
estimates, but no cell's 95% CI is entirely above zero.**

- New corrected sample (486 rounds): **−11,037/game**, 95% CI −12,565…−9,485.
- Verified old sample (131 rounds): **−12,481/game**.
- New-era H6-aware v2/200:
  - random first click: **−1,919/game**, CI −3,260…−577;
  - best cell `(3,3)`: **+984/game**, CI −0.3…+1,969.
- New-era EV/200:
  - random first click: **−2,153/game**, CI −3,472…−834;
  - best cell `(3,3)`: **+158/game**, CI −831…+1,148.
- New 2026-12-07 **H8-aware synthetic benchmark** at `(3,3)` (H8 generator λ=0.45, all-8
  payout, 2,000 paired boards): **+4,704 to +5,207/game**, and every 95% CI is above zero. The
  current λ=0.48 live variant is **+4,423.21/game** (95% CI +3,528.01…+5,379.10).
- Full-information oracle: **+29,339/game**, but it sees the real mines and is not achievable.

The legacy H5/H6 estimates are not proven profitable: random starts are clearly negative, and
their best-cell intervals include zero. The newer H8-aware benchmark is positive but is a
model-derived, in-sample result (H8 and the all-8 payout are fitted, and `(3,3)` came from an
earlier candidate search), not a live profitability proof. The live Solver now defaults to the
H8-aware 200-particle belief and the all-8 payout; the legacy H6 belief remains available.

## What's new in 0.3.0

- **Live solver overlay mode**: hide the main window and use a compact 60%-opaque always-on-top
  panel that scans the screen, picks the lowest board, OCRs Bet/Current Reward, and auto-solves.
- The live Solver has a **Strategy** dropdown: H8-aware 200 (default), H8-aware 1,000, H8 EV
  200, and H8 EV 1,000. H8-aware clicks the lowest smoothed mine probability; H8 EV picks the
  click with the highest one-step
  `survival * (current_reward + mean_safe_reward) + perfect_probability * perfect_bonus` and
  recommends cash-out when the current reward is at least that value. EV is one-step, not a
  POMDP. The selection drives manual solve, auto-solve, and the overlay, which shows its name.
- Added the H8-aware MCMC belief and a paired `niko h8-pilot` benchmark for the 2026-12-07
  all-8 era. On 2,000 synthetic H8 boards at `(3,3)` with the all-8 payout, H8-aware 200/1,000
  and H8 EV 200/1,000 all have positive means with CIs above zero; the simpler H8-aware 200
  policy is not significantly beaten.
- Live Solver now defaults to `H8MCMCSampler` (200 samples, burn-in 500, thinning 5, four
  chains, soft mine-edge λ=0.48) and `NEW_ERA_ALL8_REWARD_CONFIG`. It still assumes exactly 8
  mines and labels MCMC results `H8 MCMC`; exact visible-number counting remains the 8-mine
  fallback. Historical recordings and stored games still support both 8 and 9.
- Session target is the H8-aware 200-particle all-8 benchmark at the current λ=0.48:
  `+4,423.21/game` at first click `(3,3)`, 25,000 bet, 20 games/hour (model-derived and
  in-sample; 95% CI +3,528.01…+5,379.10). The historical λ=0.45 target `+4,704.31/game` and the
  all-9 `−1,919/game` target are retired.
- Refit the H8 soft mine-edge penalty on the 2026-12-08 sample plus the previous 103 all-8
  boards: λ moves from 0.45 to 0.48, H8 stays selected, and the old value is kept as
  `H8_LEGACY_EDGE_LAMBDA`. The 53-board sample shows no new generator rule and H7 remains
  universal. The live variant was re-run at λ=0.48 and the Session target updated; the live
  payout/strategy code is unchanged.

## What's new in 0.2.1

- Restored 8-mine board support in the live Solver with the provisional old 8/9 prior
  `(0.383, 0.617)` while the developer's re-enabled 8-mine mix is collected.
- The Session benchmark remains provisional; it was measured on the all-9 sample.

## What's new in 0.2.0

- A second, corrected 486-game sample from the 2026-12-05 recording.
- New-era payout model, including an unconstrained diamond coefficient ≈4.0; the old 1.18 model
  remains available as the legacy model.
- H6 λ=1.0 with a provisional 8/9 mine prior in the live Solver; the old 8/9 prior `(0.383, 0.617)` is used while the new ratio is collected.
- Full 28-cell first-click tournament at 500 games/cell, plus 2,000 games/cell on the positive
  candidates.
- Random-first-click baseline at 1,000 games for all four strategies.
- Reworked live Solver defaults: sampler v2, new-era payout, provisional 8/9 prior.
- New charts and this README.

![First-click mean net heatmap](docs/images/first_click_heatmap.png)

*Mean net after the first click. 500 games/cell, new-era payout. Red is bad, green is good; all
intervals are wide.*

![Positive first-click candidates](docs/images/positive_cells_2000.png)

*Positive first-click candidates at 2,000 games/cell. Point estimates can be positive, but every
95% interval still includes zero.*

## What the data says

### 1. Is the game profitable?

No under the legacy observed data and H5/H6 models; the new H8 synthetic benchmark is positive
but not yet validated on live play.

| Sample / policy | Games | Mean net | 95% CI |
|---|---:|---:|---:|
| Old verified, observed | 131 | −12,481 | −15,834…−8,993 |
| New corrected, observed | 486 | −11,037 | −12,565…−9,485 |
| H6-aware v2/200, random first click | 1,000 | −1,919 | −3,260…−577 |
| H6-aware v2/200, best cell `(3,3)` | 2,000 | **+984** | −0.3…+1,969 |
| EV/200, random first click | 1,000 | −2,153 | −3,472…−834 |
| EV/200, best cell `(3,3)` | 2,000 | **+158** | −831…+1,148 |
| Full-information oracle | — | +29,339 | upper bound, not playable |

Random starts are negative with CIs entirely below zero. Legacy best-cell point estimates are
positive, but their CIs still include zero. The 300-game first-click positives were mostly noise.

The newer all-8 H8 benchmark (H8 generator, `NEW_ERA_ALL8_REWARD_CONFIG`, 2,000 paired boards,
bet 25,000, 20 games/hour) is different. The table below is the historical λ=0.45 run; the
current λ=0.48 live variant is +4,423.21/game (95% CI +3,528.01…+5,379.10).

| Policy | Particles | Mean net/game | 95% CI | Net/hour | Bomb | Cash-out | Perfect |
|---|---:|---:|---:|---:|---:|---:|---:|
| H8-aware | 200 | **+4,704** | +3,761…+5,644 | +94,086 | 0.271 | 0.449 | 0.281 |
| H8-aware | 1,000 | **+5,207** | +4,312…+6,055 | +104,141 | 0.227 | 0.498 | 0.276 |
| H8 EV | 200 | **+4,495** | +3,540…+5,370 | +89,897 | 0.280 | 0.435 | 0.286 |
| H8 EV | 1,000 | **+4,552** | +3,665…+5,385 | +91,034 | 0.245 | 0.476 | 0.279 |

All four CIs are above zero on the synthetic pair, but this is model-derived: H8 and the all-8
payout are fitted statistical models, and `(3,3)` was selected from an earlier candidate search.

![Observed net distribution](docs/images/observed_net.png)

*Observed net per game. Both samples have a large bomb mass at −bet and a smaller positive tail.*

### 2. How are boards generated?

- 4 columns × 7 rows; generated on the first click. Historical boards have 8 or 9 mines;
  since the 2026-12-07 version change, live boards always have exactly 8.
- The first click is always safe and opens **three** cells: the click plus two orthogonal
  neighbours (H2).
- No flood fill: a zero opens only itself.
- The legacy hardened H5 version forbids safe cells with 3+ adjacent mines and orthogonal
  four-in-a-row mine runs. The 2026-12-07 night-time live version changed: safe cells with 3
  adjacent mines are back, four-runs are no longer absolutely forbidden, and mines are more
  dispersed.
- H6 keeps every H5 hard rule and softly penalizes orthogonal three-in-a-row mine windows:
  `exp(-λ·n3)`, λ=1.0. It stays the legacy statistical refinement.
- Across all 639 observed boards the non-mine cells form one orthogonally 4-connected component
  (H7). Uniform, H5 and H6 simulations violate this 41–59% of the time, so connectivity is a
  real constraint.
- H8 models the new era: H7 connectivity plus a soft orthogonal mine-edge penalty
  `exp(-λ·E)`, λ=0.48. On the 103 2026-12-07 all-8 boards H1–H7 are rejected (p≈0.00) and
  H8 is consistent (distance 0.187, p≈0.49); the 2026-12-08 refit on 156 combined all-8 boards
  keeps H8 (distance ≈0.21, p≈0.30) and moves λ to 0.48 from the original 0.45. H8 is a
  one-parameter statistical model, not the confirmed original algorithm.
- On the old 131 boards: H5 p≈0.01, H6 p≈0.89. On the new 486 boards: H5 p≈0.00, H6 λ=1 p≈0.185.
  Legacy datasets keep H5/H6 selection; the new sample selects H8.
- The developer re-enabled 8-mine boards on 2026-12-07 and then made 8 the only live count. The
  live Solver now uses `P(8)=1`, `P(9)=0`; the old `(0.383, 0.617)` prior is retired. The
  historical simulator and stored data still accept both counts.

![Generator fit](docs/images/generator_fit.png)

*Posterior-predictive p-values. H5 is rejected; H6 remains consistent with the legacy eras.*

### 3. How is payout computed?

The simulator uses an explicit per-bet model:

```text
payout = bet * max(0,
    base
  + bag_fraction * (bags + diamond_multiplier * diamonds)
  + perfect_bonus * perfect_clear
  + mine9_bonus * [mines == 9])
```

**Legacy model (old 131):**

| Term | Value |
|---|---:|
| base | −0.4774 |
| bag fraction | 0.1148 |
| diamond multiplier | 1.18 |
| diamond probability | 0.02226 |
| perfect bonus | 0.2137 |
| mine9 bonus | 0.3222 |

**New-era provisional model (486 corrected):**

| Term | Value |
|---|---:|
| base | −0.6180 |
| bag fraction | 0.1081 |
| diamond multiplier | **4.0** |
| diamond probability | 0.01687 |
| perfect bonus | 0.4426 |
| mine9 bonus | 0.3222 fixed from legacy |

The new sample has only 9-mine boards, so the mine9 bonus cannot be estimated from it. The
diamond/bag ratio ≈4.0 was checked on 20 diamond and 20 bag cells; it remains version-specific
and provisional. The old model is kept separately instead of being overwritten.

**All-8 new-era model (103 games, 2026-12-07):**

| Term | Value |
|---|---:|
| base | −0.0503 |
| bag fraction | 0.09357 |
| diamond multiplier | **3.9229** |
| diamond probability (all safe cells) | 0.01748 = 36/2060 |
| diamond probability (opened, audit) | 0.01342 = 16/1192 |
| perfect bonus | 0.13167 |
| mine9 bonus | 0 (not modelled) |

The live version always has eight mines, so the nine-mine term is omitted. The config's diamond
probability is the unconditional final-board safe-cell rate (36/2060) because the simulator
samples every safe cell; the opened-cell rate (16/1192) is biased by opening choices and kept
only as an audit. The fit uses 53
non-bomb wins (39 cash-outs, 14 perfect clears) and excludes 50 bombs; R² is 0.9998 and RMSE is
321. The unconstrained diamond/bag ratio is 3.9229 (seeded bootstrap 95% CI 3.769–4.154) versus
the constrained 1.18 model's R² 0.9915 and RMSE 2261. This conflicts with the legacy 1.167–1.20
premium but agrees with the all-9 new-era estimate near 4.0. Only 13 diamonds appear in the
winning rows, so it is a small-sample estimate. It is stored separately as
`NEW_ERA_ALL8_REWARD_CONFIG`; the legacy 1.18 fit and the all-9 config remain available, and the
live default is unchanged. Fit it with `niko report --payout-mode all8`.

### 4. Where should the first click go?

**All 28 first clicks are safe.** The location affects the H2 clear set, not immediate risk.

The 500-game/cell heatmap's top cells were followed up at 2,000 games/cell:

- **`(3,3)` is the strongest candidate** across three policies:
  - H6-aware v2/200: **+984**, CI −0.3…+1,969;
  - H6-aware v2/1000: +811, CI −156…+1,778;
  - EV/200: +158, CI −831…+1,148;
  - EV/1000: +763, CI −209…+1,735.
- `(0,0)` is the worst cell in every policy.
- After 2,000 games/cell on the positive candidates, **no cell had a CI strictly above zero**.
  `(3,3)` is the most persistent signal, but it is not proof.

A corner first click always reveals number **0**, because both orthogonal neighbours are already
cleared. Edges/interiors can reveal more useful information, but the first-click effect is
small and noisy.

### 5. What is the best tested strategy?

The live default is **H8-aware 200**:

- one H8-aware MCMC particle set per decision;
- lowest smoothed mine probability for the click;
- one-step EV cash-out with perfect-clear upside;
- 200 samples, burn-in 500, thinning 5, 4 chains, soft mine-edge λ=0.48;
- all-8 payout (`NEW_ERA_ALL8_REWARD_CONFIG`) and exact-8 prior.

The H8-aware 200-particle policy is the simplest positive all-8 candidate: all four tested H8
variants were positive with CIs above zero at `(3,3)`, and the 1,000-particle and EV variants
were not significantly better. The 1,000-particle policy is about 2.35× slower.

The live Solver now exposes all four as a **Strategy** dropdown. **H8-aware** clicks the lowest
smoothed mine probability. **H8 EV** evaluates every hidden click with the same one-step value
as `H6EVAction`:

```
survival * (current_reward + mean_safe_reward) + perfect_probability * perfect_bonus
```

and chooses the highest, recommending cash-out when the current reward is at least that value.
It uses the all-8 reward config and is one-step lookahead, not a POMDP. Without a positive bet
and current reward it falls back to the highest-survival click without inventing money. The
default remains H8-aware 200; the selection also drives the live overlay.

The legacy H6-aware v2/200 policy remains available for historical boards:

- one H6 MCMC particle set per decision;
- 200 samples, burn-in 500, thinning 5, 4 chains, H6 λ=1.0;
- legacy/new-era all-9 payout models.

EV/200 is faster but did not beat H6-aware v2/200 consistently. H6-aware v2/1000 is best on
some positive-cell pools but costs about 2.3× more time. POMCP was tested and was worse.

![Strategy comparison](docs/images/strategy_comparison.png)

*Random first click vs best cell, new-era payout. Random starts are negative; best cells are
positive point estimates but no interval is entirely above zero. Best cells are selected
from the 2,000-game positive-cell follow-up.*

## Live Solver

- H8-aware MCMC belief (`H8MCMCSampler`) with 200 samples, burn-in 500, thinning 5, four
  chains, and soft mine-edge λ=0.48. The legacy H6 sampler remains injectable for historical
  boards and tests.
- Exact-8 live rule; the exact visible-number fallback uses `mine_count=8`. MCMC results are
  labelled `H8 MCMC`, fallback results `Exact fallback`.
- A **Strategy** dropdown selects H8-aware 200 (default), H8-aware 1,000, H8 EV 200, or H8 EV
  1,000. H8 EV is one-step expected value (click vs cash-out), not a POMDP; without a positive
  bet and current reward it falls back to the highest-survival click. The selected strategy
  drives manual solve, auto-solve, and the overlay, which shows its name.
- All-8 payout model (`NEW_ERA_ALL8_REWARD_CONFIG`) for probabilities and cash-out hints; the
  legacy 1.18 fit and all-9 new-era config remain available.
- Safe/bomb percentages, best-click highlight, debounced auto-solve, and manual number correction.
- **Enter live solver mode** hides the main window and opens a small 60%-opacity always-on-top
  overlay. It captures the active screen, detects every 4×7 board at the reference and 1.25x UI
  scales, always chooses the lowest visible board, ignores its own painted board, OCRs the
  unfinished-game `Bet: … | Current Reward: …` text, and auto-solves without a Solve button.
  The overlay sits to the right of the board, falls back to the left when there is no room, and
  clamps to the screen. An **Auto-position** checkbox (on by default) keeps it attached to the
  board; uncheck it to drag the overlay anywhere while scanning continues. It shows a
  "Searching for board…" placeholder with no stale values when no board is visible. **Exit live
  solver mode** restores the main window.
- Cash-out hint is one-step and approximate; it is not a guaranteed EV. Live capture, OCR, and
  solving run on a background worker; the overlay drops a tick while a scan is still running.

The Session benchmark is the H8-aware 200-particle all-8 target:
**+4,423.21/game** at first click `(3,3)`, a 25,000 bet, and 20 games/hour, measured on 2,000
paired synthetic H8 boards with the current λ=0.48 generator. It is model-derived and in-sample,
not a live profitability proof.

## Install and run

1. Download `NikoSweeper-windows-x64.zip` from GitHub Releases.
2. Extract it and run `NikoSweeper.exe`.
3. If SmartScreen warns, choose “More info” → “Run anyway”. There is no installer and no code
   signing.
4. Runtime data is stored under `%LOCALAPPDATA%\NikoSweeper` unless `NIKO_DATA_DIR` or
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

- Sample sizes: 131 old verified rounds, 486 corrected all-9 rounds, and 103 new all-8 rounds
  (53 wins, 50 bombs); the new-era win count is still small.
- H8 is a one-parameter statistical fit for the 2026-12-07 era, not the original generator. The
  legacy H5/H6 models remain in place for the hardened-era data.
- Payout semantics are fitted; the new-era diamond multiplier is about 3.92 on the 103 all-8
  games and 4.0 on the 486 all-9 games, both conflicting with the legacy 1.18. The all-8 sample
  has only 13 winning-row diamonds and needs more independent data. The live Solver now uses the
  H8-aware belief and the all-8 payout by default; the legacy H6 belief and old payout configs
  remain available for historical data.
- Live number entry remains manual; the overlay only auto-reads the Bet/Current Reward text.
- The live overlay searches the screen under the overlay/cursor and is clamped to that screen's
  available geometry. Multi-monitor users move the overlay to the monitor they want scanned;
  Windows/DPI scaling is handled by mapping captured pixels back to logical coordinates.
- OCR and board detection are conservative: unreadable amounts show a dash, and a detected but
  ambiguous board is shown with a warning rather than a confident result.
- First-click and strategy rankings have wide confidence intervals; no policy is proven against
  live outcomes. The H8 benchmark is an in-sample synthetic result on fitted models.
- The H8 sampler assumes exactly eight mines and drops the H2 clear-set/first-click prior, and
  the benchmark uses only the single first click `(3,3)`.
- Session confidence intervals show sampling noise, not model uncertainty.

## Reproduce

```bash
uv sync --all-extras
uv run pytest
uv run niko analyze --db data/niko.db
uv run niko report --db data/niko.db --out data/reports/latest --simulations 500
uv run niko report --jsonl data/games_2026-12-07.jsonl --out data/reports/payout_2026-12-07 \
  --payout-mode all8 --generator-era new --simulations 500
uv run niko h6-pilot --db data/niko.db --boards 1000
uv run niko first-click-tournament --db data/niko.db --games 2000
uv run niko h8-pilot --boards 2000 --out data/reports/strategy_h8_2026-12-07
```

Local verified data and experiment chunks stay in `data/` and are not committed. The charts in
this README were generated from those local artifacts and are committed as images; exact chart
reproduction requires the local verified DB and experiment reports.

## Development

Python 3.12 · uv · Pydantic v2 · SQLAlchemy + SQLite · NumPy/pandas/SciPy/statsmodels/DuckDB ·
PyAV/OpenCV/RapidOCR · PySide6 + pyqtgraph · Typer/Rich · pytest/Hypothesis · ruff/mypy ·
GitHub Actions.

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

MIT. See `LICENSE`.
