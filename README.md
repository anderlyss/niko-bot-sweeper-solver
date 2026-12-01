# Niko Sweeper Solver

Local desktop analytics for the "sweeper" mini-game in a Discord bot. It reconstructs 4×7
boards, fits the generator and payout rules, solves live boards, and tracks a real session
against a simulated benchmark.

> Analysis and decision support only. This project does not automate Discord, does not use
> tokens or self-bots, and is not affiliated with the bot or Discord.

## The short answer

**The game is not profitable for any tested legitimate policy.** On the 131 verified rounds,
observed play lost about **−12,500 per game**. The best tested H6-aware policy, starting from an
edge, loses about **−3,200 per game** at a 25,000 bet. The full-information oracle is positive
(+29,339/game), but it sees the real mines and is not achievable play.

There is still a useful first-click finding: **edges beat corners**. See
[What the data says](#what-the-data-says).

## What it does

- **Import** recorded rounds from video: crop, trim, detect stable frames, read boards and chat.
- **Review / Verify** parsed games with confidence flags and manual correction.
- **Games** browse the verified local dataset.
- **Solver** solve a screenshot or manual board with the H6 MCMC belief, safe/bomb percentages,
  best-click highlight, debounced auto-solve, and an approximate cash-out hint.
- **Session** log live rounds manually and compare the observed mean with the H6-aware
  edge-start benchmark.
- **Analytics** inspect payout fits, generator comparisons, EV, confidence intervals, and
  Markdown/PNG/CLI reports.
- **Settings** persist theme and analysis defaults.

It is not a bot: it never clicks, reads Discord tokens, or talks to Discord.

## What the data says

The sample is **131 final boards** recorded from the sample video and manually verified. Raw
videos, the database, and exports stay local and are not part of the public repository.

### 1. Is the game profitable?

No under tested legitimate play.

| Policy | Mean net / game | Net / hour at 20/h |
|---|---:|---:|
| Observed sample (131 games) | −12,481 | −249,626 |
| H6-aware, edge first click | **−3,220** | −64,392 |
| H6-aware, corner first click | −6,106 | −122,116 |
| H6-aware prior corner run | −8,045 | −160,891 |
| PIMC lookahead | −18,453 | −369,060 |
| Full-information oracle | +29,339 | +586,778 |

The edge result is from a first-click tournament (two independent 2,000-game blocks per symmetry
orbit; 32,000 games total), not from the older corner-first run. The oracle is a hard upper bound,
not a strategy. PIMC was tested and made play more aggressive and worse. Exact optimal POMDP play
is still unsolved.

### 2. How are boards generated?

- 4 columns × 7 rows; 8 or 9 mines; the board is generated on the first click.
- The first click is always safe and opens **three** guaranteed-clear cells: the click plus two
  orthogonal neighbours (H2).
- There is **no flood fill**; a zero opens only itself.
- The recorded and current live versions are the **hardened H5** version: no safe cell has 3 or 4
  adjacent mines, and there is no orthogonal four-in-a-row mine run.
- H6 is a one-parameter statistical refinement of H5: H5-valid placements are accepted with
  probability `exp(-λ·n3)`, where `n3` is the number of three-in-a-row mine windows and λ=1.0.
  It fits the sample much better than H5 (distance 0.067, p≈0.89 versus 0.438), but it is a fit,
  not proof of the original algorithm.
- The observed mine prior is `P(8) ≈ 0.3835`, `P(9) ≈ 0.6165`.
- A much older version, long before the recording, could show number 3; the hardened version
  only uses 0/1/2.

### 3. How is payout computed?

The fitted per-bet model is:

```text
payout = bet * max(0,
    base
  + bag_fraction * (bags + diamond_multiplier * diamonds)
  + perfect_bonus * perfect_clear
  + mine9_bonus * [mines == 9])
```

Fitted coefficients:

| Term | Value |
|---|---:|
| `base` | −0.477390 |
| `bag_fraction` | 0.114751 |
| `diamond_multiplier` | 1.18 |
| `diamond_probability` | 0.022256 |
| `perfect_bonus` | 0.213734 |
| `mine9_bonus` | 0.322173 |

A bomb pays 0 and loses the bet. A cash-out pays accumulated rewards only. The fit uses 31
non-bomb wins, so the coefficients are uncertain; production payout semantics are inferred, not
confirmed.

### 4. Where should the first click go?

**All 28 first clicks are safe.** The location matters only through the H2 clear set and the
information it reveals.

The tournament found a robust class ordering:

| Class | Mean net / game | Difference vs corner |
|---|---:|---:|
| corner | −6,106 | — |
| edge | **−3,220** | **+2,886** [+2,086…+3,686] |
| interior | −4,537 | +1,569 [+737…+2,400] |

`(1,6)` is in the edge class (the `(1,0)` orbit). It is better than a corner, but no single edge
cell is proven best: `(0,1)` and `(0,2)` look slightly better in the combined runs, and their
confidence intervals overlap.

A plausible explanation: a corner first click always reveals number **0**, because both of its
orthogonal neighbours are already cleared. An edge first click can reveal a `1` and identify a
mine, giving more information; an interior click has two hidden neighbours, so more information
but also more uncertainty.

Do not treat this as an optimal first-click proof. It is an H6-aware simulation result with MCMC
approximation and symmetric-orbit aggregation.

### 5. What is the best strategy?

The best tested policy is the H6-aware continuation plus H6 EV cash-out, starting on an edge.
It still loses money. PIMC lookahead is worse. The exact optimal policy is not known.

## Install and run

The release artifact is a one-dir Windows ZIP; Python is not required.

1. Download the latest `NikoSweeper-windows-x64.zip` from GitHub Releases.
2. Extract it and run `NikoSweeper.exe`.
3. If SmartScreen warns, choose “More info” → “Run anyway”. There is **no installer and no code
   signing**.
4. Runtime data is stored under `%LOCALAPPDATA%\NikoSweeper` unless `NIKO_DATA_DIR` or
   `NIKO_DATABASE_URL` overrides it.

The public repository does not include the 131 verified rounds. A fresh install starts with an
empty local database.

## Use

1. Import a recording or open a live board.
2. Review and verify parsed rounds; only verified games feed the analysis.
3. In the live Solver, enter the bet, current reward, and payout, then solve. The board overlay
   shows safe/bomb percentages; the best click is highlighted.
4. Cash-out advice is approximate. The Solver never claims a guaranteed safe cell.
5. Log completed rounds manually in Session or send them from Solver. The Session target is the
   H6-aware edge-start benchmark, not a promise.

## Model and limitations

- The sample is 131 rounds and 31 non-bomb wins; payout and generator estimates have material
  uncertainty.
- H2/H5 are confirmed rules; H6 is a statistical fit. The exact original generator is unknown.
- The live Solver uses a finite MCMC belief, not the exact posterior. The cash-out hint is
  heuristic.
- Live number/amount entry is manual; OCR of the game header and nonzero digits is future work.
  The ingest reads a missing colour digit as zero, so manual correction of nonzero numbers is
  required before trusting a solve.
- The first-click tournament uses the H6-aware policy, 200 MCMC samples/200 burn-in, a 25,000
  bet, and 20 games/hour. Different settings can move the absolute numbers.
- The sample is observational and correlated with player behaviour; the generator and payout
  fits are not experimental proof.
- Session confidence intervals show sampling noise, not model uncertainty.

## Reproduce

```bash
uv sync --all-extras
uv run pytest
uv run niko analyze --db data/niko.db
uv run niko report --db data/niko.db --out data/reports/latest --simulations 500
uv run niko strategy --db data/niko.db --simulations 2000
uv run niko first-click-tournament --db data/niko.db --games 2000
```

`first-click-tournament` uses all CPU cores by default and writes `results.json` plus
`report.md` to `data/reports/first_click_tournament`.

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

The Windows CI job builds a one-dir PyInstaller bundle, runs `--version`/`--smoke`, uploads
`NikoSweeper-windows-x64.zip`, and attaches it to tagged releases:

```bash
uv run pyinstaller packaging/NikoSweeper.spec --noconfirm --clean
# dist/NikoSweeper/NikoSweeper.exe
```

The app icon is committed at `packaging/app_icon.ico`; its PNG source is
`packaging/app_icon.png` and is bundled for the Qt window/taskbar icon.

Maintainer release steps are in [`docs/RELEASING.md`](docs/RELEASING.md).

## Roadmap

- [x] 0. Bootstrap
- [x] 1. Domain and storage
- [x] 2. Solver
- [x] 3. Simulator
- [x] 4. Generator fitting, analytics, and reports
- [x] 5. Vision and ingest
- [x] 5.5. Per-bet payout correction
- [x] 5.6. H4 no-four-in-a-row
- [x] 5.7. H2 clear rules and H5 hardened generator
- [x] 5.7.2. H6 soft anti-cluster refinement
- [x] 5.8. H6 belief, PIMC, negative verdict
- [x] 5.9. First-click tournament (edge beats corner)
- [x] 6. Desktop application
- [x] 7.1. Release/UI polish
- [x] 7. Clean Windows release smoke and v0.1.0 tag
- [ ] Post-0.1.0: OCR of the game header/nonzero digits, Session filters/export, exact POMDP

## Credits

Niko Discord bot originally created by DUDerino. Niko character originally created by Future Cat Games for OneShot. All character images are copyright to their respective owners. This project is not affiliated with the Niko Discord bot or OneShot in any way, shape or form.

## License

MIT. See `LICENSE`.
