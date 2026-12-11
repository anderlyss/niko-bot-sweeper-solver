# AGENTS.md — Niko Sweeper Solver

Project-specific rules for every agent (main or subagent). The global
`~/.config/opencode/AGENTS.md` still applies; this file adds project context and wins on
project-specific details.

Read this file, `PLAN.md`, and the relevant spec in `docs/specs/` before starting any task.

## 1. What this project is

A **local desktop analytics application** for the "sweeper" mini-game offered by a Discord bot.
It ingests recorded gameplay videos, reconstructs boards, models the generator and payout
rules, solves boards, and estimates whether the game is profitable and at what rate.

**Non-goals (hard):** no Discord automation, no self-bot, no clicking, no Discord tokens, no
network calls to Discord. This is analysis and decision support only.

## 2. Hard invariants

- Board is **4 columns × 7 rows = 28 cells**. Coordinates are `(col, row)`, both 0-based.
- Adjacency is **orthogonal only** (up/down/left/right). A number is therefore `0..4`.
- A round has exactly **8 or 9 mines**. **3 cells are guaranteed clear**; the board is
  generated on the first click. The clear set is the first click plus **two orthogonal
  neighbours** (H2), confirmed from live screenshots; H1 (arbitrary cells) is legacy.
- **Version-aware generator rules.** The 131 recorded video boards and the pre-2026-12-07 live
  version are the **hardened version**: both forbid any safe cell with 3 or 4 adjacent mines
  (numbers only 0/1/2; hard H5 constraint) and have no four-in-a-row mine run. A much older
  version, long before the recording, could show number 3. The **2026-12-07 night-time live
  version changed**: safe cells with 3 adjacent mines are back, four-runs are no longer
  absolutely forbidden (3 of 103 boards), and mines are more dispersed; model it with H8
  (H7 safe-cell connectivity plus soft mine-edge dispersion) and keep H1-H6 as legacy. The
  **2026-12-10 live version returned to mixed 8/9-mine generation**; H8 now samples both totals
  from a mixed prior with a single low edge penalty, while the old all-8 λ=0.48/0.45 fits are
  historical. Live colors are 0=no digit, 1=blue, 2=purple, 3=red; 3 is unused in the hardened
  version. H8 is a statistical model, not a confirmed original algorithm.
- **All non-mine cells are 4-connected in every observed board** (723/723 across the hardened,
  2026-12-07/08, and 2026-12-11 eras). H7 connectivity is a tested constraint inside H8;
  uniform, H5 and H6 placements violate it.
- Bets are bounded to **100..30,000** (inclusive); all-in is impossible. A perfect clear earns
  an extra bonus; diamonds are slightly rarer and pay 16.7%–20% more than bags.
- The player may **cash out after any safe click**; cash-out pays accumulated rewards only.
  A cash-out below the bet is still a net loss, but smaller than a bomb loss. A bomb loses the
  bet and accumulated rewards are not paid. **There is no flood fill**: opening a zero reveals
  only that cell. The **first click opens the three guaranteed-clear cells** (the click and
  two orthogonal neighbours).
- The bot shows the **whole final board** after every round end. Green = opened by the player,
  gray = remaining safe cells auto-revealed by the bot, red = mines. `POST_LOSS` is the
  historical enum name for gray cells.
- Every non-mine cell carries a reward type: **money bag** or **diamond** (diamond pays more).
- Money is `decimal.Decimal`, never `float`. Persist as text/numeric; never binary float.
- The sample recording's crop profile is confirmed (`left=360, right=1245, top=290,
  bottom=130`, segments `[19,38)`, `(39,140)`, `(149,223)`). Do not process another video without
  a confirmed crop profile. Raw videos/exports are never committed.
- Final-board cells may have `adjacent_mines=None`; ingest does not OCR numbers. The interactive
  solver uses a screenshot or manual board where numbers are available.
- The test environment resets the player's balance to the bet: `bet = balance_after - net`,
  `payout = balance_after` for a cash-out/perfect clear and `0` for a bomb. Validate with the
  Wallet line; never guess.
- Do not silently change game semantics. Unknowns are listed in `docs/specs/00-overview.md`;
  add findings there and to `IMPROVEMENTS.md`, then ask.
- Analysis-only. Refuse requests that require automating the Discord client.

## 3. Stack (fixed unless approved)

- Python 3.12, `uv` for env/deps, `hatchling` build backend.
- Pydantic v2 + pydantic-settings, SQLAlchemy 2.0 + Alembic, SQLite.
- NumPy, pandas, SciPy, statsmodels, DuckDB for analytics.
- Solver: custom exact constraint counting (no heavy CP solver unless justified).
- Vision: PyAV, OpenCV, RapidOCR (ONNX), Pillow, imagehash.
- Desktop: PySide6 (Qt) + pyqtgraph.
- CLI: Typer + Rich. Logging: structlog. Tests: pytest, pytest-qt, Hypothesis.
- Quality: ruff, mypy (strict on `src`), pre-commit, GitHub Actions. **No Docker.**

Heavy optional dependencies live in extras (`ui`, `vision`) so core tests stay fast.

## 4. Repository layout

```
src/niko_sweeper/
  domain/      board, cells, game records, enums
  solver/      constraints, exact probabilities, EV
  simulator/   generator hypotheses, strategies, Monte Carlo
  analytics/   payout fitting, statistics, reports
  ingest/      video frames, board detection, OCR, pipeline
  storage/     SQLAlchemy models, repository, migrations
  ui/          PySide6 application, screens, widgets, theme
  cli.py       Typer entry point
tests/
  unit/ integration/ fixtures/
docs/specs/    authoritative specs
data/          local runtime output (ignored)
samples/       local input videos (ignored)
```

## 5. Commands

```bash
uv sync --all-extras                 # install everything
uv run ruff check .                  # lint
uv run ruff format --check .         # format check
uv run mypy                          # type check
uv run pytest                        # full suite
uv run pytest -m "not slow and not vision and not ui"   # fast suite
uv run niko --help                   # CLI
QT_QPA_PLATFORM=offscreen uv run pytest -m ui           # headless UI tests
```

Run lint, format check, mypy, and the relevant tests before reporting a stage done.

## 6. Code rules

- Type hints on every public function and method. Docstrings on public APIs: purpose, params,
  return, raised exceptions.
- Comments explain **why**, never **what**. Do not add comments that restate the code.
- No `print`; use structlog. No silent exception swallowing; raise or log with context.
- Validate at boundaries (ingest/user input/OCR output) with Pydantic. Fail fast and loud.
- Keep functions small and local; pass dependencies explicitly; no global mutable state.
- Prefer plain data structures and the simplest design that satisfies today's need. No
  speculative abstractions.
- Follow existing conventions; do not reformat unrelated code. Remove dead code only as part
  of the change already being made, and mention it.
- English for code, identifiers, docstrings, docs, and UI copy. Chat with the user in Russian.

## 7. Testing

- Every non-trivial algorithm gets unit tests. The solver needs property tests against a brute
  force reference on small boards and golden fixtures for known boards.
- Bug fixes in non-trivial code get a regression test that fails before and passes after.
- Do not test trivial renames/constants. Say so in the report when tests are intentionally
  skipped.
- UI tests run with `QT_QPA_PLATFORM=offscreen`; mark them `ui`.
- Vision tests use small committed fixtures in `tests/fixtures/`; never the full source video.
  Mark slow/vision tests with `slow`/`vision`.
- Seeds are fixed for reproducible simulations; record seed and parameters in outputs.

## 8. Data and artifacts

- `samples/` and `data/` are git-ignored. Never commit videos, databases, exports, or logs.
- `tests/fixtures/` may contain small images/JSON that are required for tests.
- Currency values serialize as decimal strings. Timestamps are UTC ISO-8601.
- Every ingested game stores provenance: video hash, frame timestamp, crop profile, and OCR
  confidence, so any record can be traced back and re-checked.

## 9. Workflow and commits

- Work in small stages from `PLAN.md`. One stage = one reviewable change = one commit.
- Do not commit or push on your own initiative. The main agent commits after the user approves
  a stage. The user pushes to GitHub manually.
- Commit identity: `anderlyss <336608376+anderlyss@users.noreply.github.com>`.
- Commit message format: `type: brief description` (`feat|fix|refactor|chore|docs|style|perf|test|ci|build|a11y`).
- Never commit secrets, tokens, or the user's video files.
- Non-critical shortcomings found during work go to `IMPROVEMENTS.md`; do not hide them.

## 10. Subagent protocol

- Read this file and the assigned spec first. Touch only files in your assigned scope.
- No new dependencies without main-agent approval. No commits, no pushes, no config changes.
- Remove any temporary instrumentation before reporting.
- Report back: files changed, commands run and their results, test results, blockers, and any
  new unknowns or improvements. Keep it short and factual.
- If a spec is ambiguous in a way that changes behavior or costs real work, stop and report the
  ambiguity instead of guessing.

## 11. Definition of done

- Behavior matches the relevant spec and `PLAN.md` acceptance criteria.
- `ruff`, `mypy`, and relevant tests pass.
- Docs/specs updated when behavior or assumptions change.
- `IMPROVEMENTS.md` updated with deferred items.
- No debug output, dead code, or unrelated diffs.
