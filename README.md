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
- Opening a zero cell floods connected zeroes and their border, like classic minesweeper.
- Bets are limited to 100–30,000, so all-in is impossible even with a large balance.

The project starts from about 100 recorded rounds. It is not a bot: it reconstructs and analyzes
games, then helps a human decide whether and how to play.

## Questions it answers

1. Is the game profitable in the long run, and at what currency per hour?
2. How are mines, clear cells, and rewards generated?
3. How is the payout computed from the bet, opened cells, mine count, and reward types?
4. How much better is optimal play than the "start from a corner" meta?

## Status

Core engine, analytics, reports, CLI, vision/ingest, the per-bet payout correction, and the H4
no-four-in-a-row generator are implemented. The confirmed sample crop was processed into 131
validated games; raw videos and exports stay local. The desktop shell, Import, Review, and Games
screens are available; Solver/Analytics/Settings and packaging follow.

## What it will do

- **Ingest** recorded rounds from video: crop, trim, detect stable frames, read boards and chat.
- **Review** parsed games with manual correction and confidence flags.
- **Solve** any board: guaranteed-safe cells, mine probabilities, EV ranking, screenshot paste.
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

The desktop shell and Import screen are available. Remaining screens and packaging arrive in
later stages. See `PLAN.md` and `docs/specs/`.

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
- [ ] 6. Desktop application (shell/Import/Review/Games implemented)
- [ ] 7. Packaging and release

## Limitations

- Source data is ~100 recorded rounds; estimates will have wide confidence intervals.
- Only final boards are visible, so historical per-click decisions cannot be scored.
- Some rules (payout semantics, clear-cell placement, gray-cell rewards) are inferred from data
  and tracked as open questions in `docs/specs/00-overview.md`.

## License

MIT. See `LICENSE`.
