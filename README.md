# Niko Sweeper Solver

Local desktop analytics for the "sweeper" mini-game in a Discord bot. It parses recorded
gameplay, reconstructs 4×7 boards, models mine generation and payouts, solves boards, and
estimates whether the game is profitable — and at what rate.

> Analysis and decision support only. This project does not automate Discord, does not use
> tokens or self-bots, and is not affiliated with the bot or Discord.

## Status

Scaffold: planning, specs, and tooling. The video pipeline is intentionally stopped until the
crop profile is confirmed.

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
uv run pytest
```

GUI and video ingest arrive in later stages. See `PLAN.md` and `docs/specs/`.

## Architecture

```
src/niko_sweeper/
  domain/ solver/ simulator/ analytics/ ingest/ storage/ ui/
```

## Roadmap

0. Bootstrap (docs, tooling, CI)
1. Domain and storage
2. Solver
3. Simulator and generator fitting
4. Analytics and reports
5. Vision and ingest
6. Desktop application
7. Packaging and release

## Limitations

- Source data is ~100 recorded rounds; estimates will have wide confidence intervals.
- Only final boards are visible, so historical per-click decisions cannot be scored.
- Some rules (payout semantics, clear-cell placement, gray-cell rewards) are inferred from data
  and tracked as open questions in `docs/specs/00-overview.md`.

## License

MIT. See `LICENSE`.
