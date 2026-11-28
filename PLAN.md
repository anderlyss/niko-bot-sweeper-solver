# Plan

Small, reviewable stages. Each stage ends with a commit after user approval. Stages 1–4 do not
touch the video; stage 5 is blocked until the user provides the crop profile.

## Goals

Answer four questions with evidence:

1. Can a player be profitable in the long run, and at what currency/hour rate?
2. What is the mine spawn algorithm (8/9 mines, 3 clear cells, first-click generation)?
3. How is the payout computed from bet, opened cells, mines, and reward types?
4. What is the best strategy (first click and subsequent choices), and how much better is it
   than the "start from a corner" meta?

## Stage 0 — Bootstrap (current)

Repo skeleton, `AGENTS.md`, `PLAN.md`, specs, `README`, `IMPROVEMENTS`, license, `pyproject`,
lint/type/test config, pre-commit, CI (lint + types + tests). Git initialized locally.

**Acceptance:** `uv sync`, `ruff`, `mypy`, `pytest` pass; scaffold matches specs.

## Stage 1 — Domain and storage

Pydantic domain models (board, cell, game, payout observation), invariants, SQLAlchemy models,
Alembic initial migration, repository, decimal money serialization, provenance fields.

**Acceptance:** schema round-trips games without loss; unit tests cover validation, bet limits,
mine-count derivation, win/loss encoding, and decimal serialization.

## Stage 2 — Solver

Constraint propagation, frontier decomposition, exact probability counting with the global mine
total, per-cell safety/mine probabilities, EV ranking, recommendation API. Exact by default;
bounded Monte Carlo fallback.

**Acceptance:** matches brute force on small boards (property tests); golden boards; typical
solve under 200 ms; deterministic output.

## Stage 3 — Simulator

Generator sampling hypotheses (clear-cell placement, mine prior, first-click reveal mode), round
simulator with flood fill, safe clicks, cash-out at any time, bomb loss, and perfect-clear bonus.
Strategy policies (corner-first baseline, optimal Bayesian, EV-greedy) composed with cash-out
rules (never, after `n` safe cells, EV-based). Seeded Monte Carlo with end-reason rates, opened
cells, net, and confidence intervals.

**Acceptance:** reproducibility test with fixed seed; exact flood-fill behavior on toy boards;
corner-first baseline reproduced; cash-out, bomb, and perfect-clear paths all reachable and
accounted correctly.

## Stage 4 — Generator fitting, analytics, and CLI reports

Fit generator hypotheses against observed boards (likelihood/ABC or summary statistics), payout
model candidates and regression, bootstrap CIs, mine-count/reward distributions, profitability
(EV/game, EV/hour at a configurable games-per-hour, default 20), Markdown + chart report, CLI
commands (`niko analyze`, `niko report`, `niko solve`). Fitting consumes parsed/observed boards;
until stage 5 it is validated on synthetic and fixture data.

**Acceptance:** synthetic recovery of the correct hypothesis; end-to-end report from
fixture/parsed data; every number traceable to a config and seed; CI runs fast fixtures.

## Stage 5 — Vision and ingest (BLOCKED on crop profile)

Frame extraction/cropping via PyAV, scroll-stop detection, board localization, cell parsing
(state, number, reward icon), chat OCR for bet/payout/player, association and deduplication,
confidence scoring, calibration tooling, manual-review queue.

**Blocker:** user must provide `left_px`, `right_px`, `start_sec`, `end_sec` and confirm we may
process the sample. Until then, no video decoding.

**Acceptance:** calibration overlay on a real frame; parsed games match manual ground truth on a
small annotated subset; ambiguous cells flagged, not guessed.

## Stage 6 — Desktop application

PySide6 app: Import, Review, Games, Solver (screenshot paste + editor), Analytics, Settings.
Design system from `docs/specs/05-desktop-ui.md`. Background workers with progress and cancel;
SQLite persistence; no UI freezes.

**Acceptance:** full workflow possible in the app; headless Qt smoke tests; manual E2E checklist
passes.

## Stage 7 — Packaging and release

PyInstaller spec, Windows build on GitHub Actions, artifact upload, optional tag-based release,
version metadata, final docs and README screenshots.

**Acceptance:** `NikoSweeper.exe` runs on a clean Windows machine; release workflow documented.

## Known blockers and open questions

- Crop profile and permission to process the sample video (stage 5).
- Only final boards are visible; per-click historical decisions cannot be evaluated. Solver is
  used interactively and in simulation.
- Payout semantics (gross vs net, cash-out) must be confirmed from OCR data.
- Whether "3 clear cells" are random or fixed; to be tested on observed boards.
- Whether gray post-loss cells reveal reward icons; to be calibrated on frames.
