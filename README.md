# Niko Sweeper Solver 0.2.0

Local desktop analytics for the “sweeper” mini-game in a Discord bot. It reconstructs 4×7
boards, fits the generator and payout rules, solves live boards, and compares strategies against
simulated benchmarks.

> Analysis and decision support only. This project does not automate Discord, does not use
> tokens or self-bots, and is not affiliated with the bot or Discord.

## The short answer

**The game is still negative for every tested legitimate policy.**

- New corrected sample (486 rounds): **−11,037/game**, 95% CI −12,565…−9,485.
- Verified old sample (131 rounds): **−12,481/game**.
- Best new-era H6-aware run at 25,000 bet: **−1,385/game** (seed A), **−2,853** (seed B).
- Best new-era EV run: **−817/game** (seed A), **−1,547** (seed B).
- Full-information oracle: **+29,339/game**, but it sees the real mines and is not achievable.

There is a first-click candidate: **`(3,3)`**, but its confidence interval still touches zero. The
data does **not** prove a profitable starting cell or policy.

## What's new in 0.2.0

- A second, corrected 486-game sample from the 2026-12-05 recording.
- New-era payout model, including an unconstrained diamond coefficient ≈4.0; the old 1.18 model
  remains available as the legacy model.
- H6 λ=1.0 with the current 9-mine prior `P(9)=1` in the live Solver.
- Full 28-cell first-click tournament at 500 games/cell, plus 2,000 games/cell on the positive
  candidates.
- Reworked live Solver defaults: sampler v2, new-era payout, current-era prior.
- New charts and this README.

![First-click mean net heatmap](docs/images/first_click_heatmap.png)

*Mean net after the first click. 500 games/cell, new-era payout. Red is bad, green is good; all
intervals are wide.*

## What the data says

### 1. Is the game profitable?

No under tested legitimate play.

| Sample / policy | Games | Mean net | 95% CI |
|---|---:|---:|---:|
| Old verified, observed | 131 | −12,481 | −15,834…−8,993 |
| New corrected, observed | 486 | −11,037 | −12,565…−9,485 |
| New era, H6-aware v2/200, seed A | 1,000 | −1,385 | −2,756…−162 |
| New era, H6-aware v2/200, seed B | 1,000 | −2,853 | −4,217…−1,571 |
| New era, EV/200, seed A | 1,000 | −817 | −2,105…+425 |
| New era, EV/200, seed B | 1,000 | −1,547 | −2,796…−288 |
| Full-information oracle | — | +29,339 | upper bound, not playable |

The 300-game first-click runs showed some positive cells, but 1,000–2,000 games reduced most of
that to noise. New-era payout is not a route to positive EV.

![Observed net distribution](docs/images/observed_net.png)

*Observed net per game. Both samples have a large bomb mass at −bet and a smaller positive tail.*

### 2. How are boards generated?

- 4 columns × 7 rows; 8 or 9 mines; generated on the first click.
- The first click is always safe and opens **three** cells: the click plus two orthogonal
  neighbours (H2).
- No flood fill: a zero opens only itself.
- The hardened H5 version forbids safe cells with 3+ adjacent mines and orthogonal four-in-a-row
  mine runs. The new sample is 100% 9-mine boards; the old sample has both 8 and 9.
- H6 keeps every H5 hard rule and softly penalizes orthogonal three-in-a-row mine windows:
  `exp(-λ·n3)`, λ=1.0.
- On the old 131 boards: H5 p≈0.01, H6 p≈0.89. On the new 486 boards: H5 p≈0.00, H6 λ=1 p≈0.185.
  H6 remains the better model; the exact original generator is still unknown.
- New-era current prior: `P(8)=0`, `P(9)=1` in the live Solver. Old-era prior was
  `P(8)≈0.3835`, `P(9)≈0.6165`.

![Generator fit](docs/images/generator_fit.png)

*Posterior-predictive p-values. H5 is rejected; H6 remains consistent with both eras.*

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

The live default is **H6-aware v2/200**:

- one H6 MCMC particle set per decision;
- lowest smoothed mine probability for the click;
- one-step EV cash-out with perfect-clear upside;
- sampler v2: 200 samples, burn-in 500, thinning 5, 4 chains;
- new-era payout and `P(9)=1`.

EV/200 is faster but did not beat H6-aware v2/200 consistently. H6-aware v2/1000 is best on
some positive-cell pools but costs about 2.3× more time. POMCP was tested and was worse.

![Strategy comparison](docs/images/strategy_comparison.png)

*Clean new-era payout comparison, 1,000 paired games, fixed first click `(1,0)`. All four
policies are negative; EV/200 is the least negative but its interval includes zero.*

## Live Solver

- H6 MCMC belief with sampler v2 defaults.
- Current-era prior `P(9)=1`, H6 λ=1.0.
- New-era payout model for probabilities and cash-out hints.
- Safe/bomb percentages, best-click highlight, debounced auto-solve, and manual number correction.
- Cash-out hint is one-step and approximate; it is not a guaranteed EV.

The Session screen still uses the conservative legacy **−3,200/game** benchmark until the
new-era first-click/session baseline is finalized.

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
3. In the live Solver, enter bet/current reward/payout and solve.
4. Log completed rounds in Session or send them from Solver.
5. Treat every recommendation as decision support, not a promise.

## Limitations

- Sample sizes: 131 old verified rounds and 486 new corrected rounds; the new sample is all
  9-mine and has only 105 wins.
- H6 is a one-parameter statistical fit, not the original generator.
- Payout semantics are fitted; the new-era diamond multiplier 4.0 conflicts with the legacy
  1.18 and needs more independent data.
- Live number/amount entry is manual; OCR of the game header/nonzero digits remains future work.
- First-click and strategy rankings have wide confidence intervals; no positive policy is proven.
- Session confidence intervals show sampling noise, not model uncertainty.

## Reproduce

```bash
uv sync --all-extras
uv run pytest
uv run niko analyze --db data/niko.db
uv run niko report --db data/niko.db --out data/reports/latest --simulations 500
uv run niko h6-pilot --db data/niko.db --boards 1000
uv run niko first-click-tournament --db data/niko.db --games 2000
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
- [ ] Session filters/export and new-era target recalibration
- [ ] More real current-era games and payout validation
- [ ] Exact POMDP study only as research

## Credits

Niko Discord bot originally created by DUDerino. Niko character originally created by Future Cat
Games for OneShot. Character images remain copyright their respective owners. This project is
not affiliated with the Niko Discord bot or OneShot.

## License

MIT. See `LICENSE`.
