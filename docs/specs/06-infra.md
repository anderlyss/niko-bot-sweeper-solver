# 06 — Infrastructure and quality

## Environment

- Python 3.12; `uv` for dependency resolution and virtualenv; `hatchling` build backend.
- Optional extras: `ui` (PySide6, pyqtgraph), `vision` (PyAV, OpenCV, RapidOCR, Pillow,
  imagehash). Core install stays light; CI installs all extras.
- SQLite database and outputs live under `data/` (git-ignored). Videos under `samples/`
  (git-ignored).

## Configuration

- `pydantic-settings` reads environment variables and a local `.env` (git-ignored).
- Simulation and analysis configs are explicit dataclasses/Pydantic models; every run writes a
  manifest with config, seed, dataset hash, and version.
- No secrets are required. If any ever appear, they stay in `.env` and are never committed.

## Logging and errors

- `structlog` with a console renderer in development and JSON lines in files under `data/logs/`.
- No `print`. Exceptions carry context; boundaries validate and fail loudly.
- Ingest jobs record machine-readable failure reasons; nothing is swallowed.

## Quality gates

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

- `ruff`: line length 100, py312, import sorting, bugbear, simplify, pyupgrade, pathlib.
- `mypy`: strict on `src`; per-module overrides for third-party stubs without types.
- `pytest`: markers `slow`, `vision`, `ui`, `integration`; fast suite excludes heavy markers.
- `hypothesis` for solver property tests.
- `pre-commit`: ruff, ruff-format, trailing whitespace, end-of-file, YAML/TOML checks, large-file
  guard.

## CI/CD (GitHub Actions)

- `test` job on Ubuntu: install with `uv sync --all-extras`, run ruff, format check, mypy,
  headless pytest (`QT_QPA_PLATFORM=offscreen`).
- `build-exe` job on `windows-latest`, added in stage 7: PyInstaller build, artifact upload,
  optional release on tag.
- No Docker, no deployment. The artifact is a desktop binary.

## Reproducibility

- Fixed seeds for simulation and Monte Carlo; seeds recorded in results.
- Parsed datasets exportable as JSONL/Parquet with a manifest hash.
- Calibration files are versioned; changing them invalidates caches.

## Proportional reliability practices

Use only where they pay off: caching decoded frames, idempotent ingest by
`(video_sha256, profile_id)`, bounded worker pools with timeouts, retries only for transient file
I/O, and structured logs. Do not add service-discovery, queues, or distributed machinery; this is
a single-user desktop app.

## Versioning and releases

- SemVer in `pyproject.toml` and the app About box.
- CHANGELOG entries per stage if the user wants releases later.
- The user pushes to GitHub manually; agents never push.

## Repository conventions

- `src/` layout; one responsibility per module; no circular imports.
- Tests mirror the source tree under `tests/unit` and `tests/integration`.
- `tests/fixtures/` contains small, committed, necessary assets only.
- Docs and code in English; chat with the user in Russian.
