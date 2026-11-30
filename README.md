# Niko Sweeper Solver

Local desktop analytics for the "sweeper" mini-game in a Discord bot. It parses recorded
gameplay, reconstructs 4×7 boards, models mine generation and payouts, solves boards, and
estimates whether the game is profitable — and at what rate.

> Analysis and decision support only. This project does not automate Discord, does not use
> tokens or self-bots, and is not affiliated with the bot or Discord.

## The game

- The board is 4 columns × 7 rows. Numbers count only orthogonal neighbours, so a cell shows
  0–4.
- A round has 8 or 9 mines. Three cells are guaranteed clear, and the board is generated on the
  first click.
- Green cells were opened by the player, gray cells are safe cells revealed after a loss, and
  red cells are mines.
- Every safe cell carries a money bag or a diamond. Diamonds are slightly rarer and pay
  16.7%–20% more.
- A perfect clear — opening every safe cell — earns an extra bonus.
- You may cash out after any safe click and keep the accumulated rewards. Hitting a bomb loses
  the bet and the accumulated rewards are not paid. Cash-out pays only the accumulated rewards,
  so cashing out early can still be a net loss — just a smaller one than hitting a bomb.
- After every round the bot shows the whole board: green cells were opened, gray cells are the
  remaining safe cells, and red cells are mines.
- Opening a zero reveals only that cell; there is no flood fill and every other cell must be
  clicked separately. The first click opens the three guaranteed-clear cells: the click and two
  orthogonal neighbours.
- The recorded videos and the current live version are the **hardened version**: no safe cell
  has 3+ adjacent mines (numbers are only 0/1/2) and there is no four-in-a-row mine run. A much
  older version, long before the recording, could show 3.
- Live number colours: 0 has no digit, 1 is blue, 2 is purple, and 3 is red (unused in the
  hardened version).
- Bets are limited to 100–30,000, so all-in is impossible even with a large balance.

The project starts from about 100 recorded rounds. It is not a bot: it reconstructs and analyzes
games, then helps a human decide whether and how to play.

## Questions it answers

1. Is the game profitable in the long run, and at what currency per hour?
2. How are mines, clear cells, and rewards generated?
3. How is the payout computed from the bet, opened cells, mine count, and reward types?
4. How much better is optimal play than the "start from a corner" meta?

## Status

Core engine, analytics, reports, CLI, vision/ingest, the per-bet payout correction, and the
current H5 hard generator plus the H6 soft anti-cluster fit are implemented. The confirmed
sample crop was processed into 131 manually verified games; raw videos and exports stay local.
The desktop shell, Import, Review, Verify, Games, live Solver, Analytics, Session, and Settings
screens are available. The live Solver now uses the H6 MCMC belief, paints safe/bomb percentages
and the best click on the board, auto-solves after detection or edits, and offers an approximate
cash-out hint from manual bet/current-reward fields. The Session screen logs live rounds by hand
to a local JSONL file and compares the observed mean net, its sample 95% CI, and net/hour against
the H6-aware target (about -8,000/game at 25,000/20 games per hour). The Solver can also send a
completed round (payout, outcome, followed advice) straight into that session log without leaving
the screen. The Review source-frame preview is larger and scrolls with the detail panel. That
target is model-derived, not a guarantee. A Windows one-dir package workflow is defined; it
still needs a clean-machine run before release.

On the verified sample, observed play loses about 12.5k per game; with the H6 soft generator
the best simulated policy is EVGreedyCashOut at about -8.9k/game (-178k/hour at 20 games/hour),
still negative. H5 remains the hard rule; H6 is a statistical fit, not the confirmed original
algorithm. Exact numbers remain sample- and model-dependent.

## What it will do

- **Ingest** recorded rounds from video: crop, trim, detect stable frames, read boards and chat.
- **Review** parsed games with manual correction and confidence flags.
- **Solve** any board: H6 MCMC mine probabilities, a painted safe/bomb overlay with the best
  click, screenshot paste, optional auto-solve, and an approximate cash-out hint.
- **Model** generation (8/9 mines, 3 clear cells, first-click board) and payout rules.
- **Analyze** distributions, payout regression, win rate, EV per game and per hour, with
  confidence intervals.
- **Ship** as a local Windows desktop app (`NikoSweeper.exe`) built in CI.

## Stack

Python 3.12 · uv · Pydantic v2 · SQLAlchemy + SQLite · NumPy/pandas/SciPy/statsmodels/DuckDB ·
PyAV/OpenCV/RapidOCR · PySide6 + pyqtgraph · Typer/Rich · pytest/Hypothesis · ruff/mypy ·
GitHub Actions.

## Quickstart

```bash
uv sync --all-extras
uv run niko --help
uv run niko analyze --jsonl data/games.jsonl
uv run niko report --jsonl data/games.jsonl --out data/reports/latest --simulations 500
uv run niko ingest run --video recording.mkv --left-px 360 --right-px 1245 \
  --top-px 290 --bottom-px 130 --start-sec 19 --end-sec 223 \
  --cut 38-39 --cut 140-149 --out data/games.jsonl
uv run niko-sweeper
uv run pytest
```

The desktop shell, Import, Review, Verify, Games, Solver, Analytics, Session, and Settings
screens are available. See `PLAN.md` and `docs/specs/` for packaging and limitations.

## Architecture

```
src/niko_sweeper/
  domain/ solver/ simulator/ analytics/ ingest/ storage/ ui/
```

## Roadmap

- [x] 0. Bootstrap (docs, tooling, CI)
- [x] 1. Domain and storage
- [x] 2. Solver
- [x] 3. Simulator
- [x] 4. Generator fitting, analytics, and reports
- [x] 5. Vision and ingest
- [x] 5.5. Per-bet payout-model correction
- [x] 5.6. Generator pattern H4 (no four-in-a-row)
- [x] 5.7. No-flood/H2-clear rules and H5 (current hardened generator)
- [x] 5.7.2. Soft anti-cluster generator refinement (H6)
- [x] 5.8. Profitability under better play (H6 belief, PIMC lookahead, negative verdict)
- [x] 6. Desktop application (all screens implemented)
- [ ] 7. Packaging and release (CI workflow defined; Windows smoke pending)
- [x] 7.1. Release/UI polish (larger Review frame, Solver→Session logging, app icon)

## Release

After the latest **Package Windows** run is green, download and smoke-test the artifact on a
clean Windows machine. Then tag the release; the workflow attaches the ZIP to GitHub Releases:

```bash
git tag -a v0.1.0 -m "Niko Sweeper Solver v0.1.0"
git push origin v0.1.0
```

No installer or code signing is included; the artifact is a one-dir ZIP and SmartScreen may
warn. See `CHANGELOG.md` for release notes.

## Packaging

The Windows CI job builds a one-dir PyInstaller bundle:

```bash
uv sync --all-extras
uv run pyinstaller packaging/NikoSweeper.spec --noconfirm --clean
# dist/NikoSweeper/NikoSweeper.exe
```

The workflow `.github/workflows/package.yml` runs on `windows-latest`, checks
`NikoSweeper.exe --version` and `--smoke`, uploads `NikoSweeper-windows-x64.zip`, and attaches it
to tagged releases. The packaged app stores runtime data under
`%LOCALAPPDATA%\NikoSweeper` unless `NIKO_DATA_DIR`/`NIKO_DATABASE_URL` are set. No code signing
or installer is included; SmartScreen may warn.

The application icon is committed as `packaging/app_icon.ico` (source
`packaging/app_icon.png`). PyInstaller uses it for the executable, and the PNG is bundled for the
Qt window/taskbar icon. Both local and GitHub CI builds pick it up.

## Limitations

- Source data is ~100 recorded rounds; estimates will have wide confidence intervals.
- Only final boards are visible, so historical per-click decisions cannot be scored.
- The clear set is confirmed as H2 (first click + two orthogonal neighbours); the exact mine
  placement rule is still approximate. Payout semantics and gray-cell reward details remain
  partly inferred.
- The live Solver uses the approximate H6 MCMC belief with the verified P(8)/P(9) prior; it is
  a finite particle estimate, not the exact generator posterior. Detected numbers with no
  colour digit are read as zero by the current ingest, so manual correction of nonzero numbers
  remains required before trusting a solve. The cash-out hint uses fitted reward fractions and
  is approximate, not a guarantee. Bet and current-reward entry is manual; OCR is future work.
  Live digit recognition is colour-based, so a cyan-tinted 1 can be mistaken for a zero.
- Session logging is manual. Its summary compares a small live sample with an approximate
  H6/payout-model target, so the 95% CI shows sampling noise, not model uncertainty, and does
  not guarantee future results.

## License

MIT. See `LICENSE`.
