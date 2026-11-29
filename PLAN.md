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

## Stage 5 — Vision and ingest

Frame extraction/cropping via PyAV, board localization, cell/reward parsing, chat OCR for
header/wallet/player, association, deduplication, confidence scoring, calibration tooling, and
JSONL/DB persistence. Cell numbers are not OCR'd; final-board analytics do not need them.

**Status:** implemented and calibrated on the sample recording (crop confirmed; 131 validated
games; formal pipeline matches the exploratory dataset). The manual-review queue/editor is part
of Stage 6.

**Acceptance:** calibration overlay on a real frame; parsed games match manual ground truth on a
small annotated subset; ambiguous cells flagged, not guessed. Met on the sample; see
`docs/specs/04-vision-ingest.md`.

## Stage 5.5 — Payout model correction (Stage 4 follow-up)

Real-data finding: the simulator's fixed-plus-bet-fraction reward config is misspecified. Replace
it with the per-bet model `payout/bet ~ base + bag_frac*(bags+1.18*diamonds) + perfect_bonus +
mine9_bonus`, derived from the 31 non-bomb wins, and use the observed modal bet for reports.
Update the simulator/report/CLI and add synthetic recovery tests. Do this before the desktop UI so
the Analytics screen does not present a known-wrong EV.

**Status:** implemented. The simulator supports per-bet base/mine9/perfect payouts; the report
fits the constrained per-bet model and uses the observed modal bet. On the sample, even the best
simulated cash-out policy remains negative.

**Acceptance:** per-bet model recovers a known synthetic config; real report uses the observed
bet; observed/simulated EV/hour is reproducible and caveated.

## Stage 5.6 — Generator pattern H4

Real-data finding: no final board has 4+ orthogonal consecutive mines; 3-run and 3-of-4 2x2
patterns are less frequent than uniform. Add H4 (H1 clear set + no-four-in-a-row rejection
sampling), extend generator fitting with line/block/adjacency statistics, use all final boards
with bombs (wins and losses), and let the report/simulation use the best hypothesis.

**Status:** implemented. H4 is the best fit on 131 boards (distance 0.334, p≈0.03); residual
3-run/2x2 suppression suggests a soft anti-cluster H5 later. The interactive solver still uses a
uniform mine prior; an H4-aware solver is deferred.

**Acceptance:** H4 invariant tests; H4 best on the sample; real report/EV rerun with H4.

## Stage 6 — Desktop application

Sub-stages:

- **6A — shell and Import.** PySide6 window, navigation, theme, AppContext/DB wiring, video/crop/cuts
  import form, preview overlay, background ingest with progress/cancel, job history.
- **6B — Review and Games.** Low-confidence review queue, editable board/fields, corrections audit,
  games table/filter/detail/export.
- **6C — Solver and Analytics.** Screenshot/manual-number solver with probabilities/EV; analytics
  charts and the H4/per-bet model.
- **6D — Settings and polish.** Data paths, crop profiles, theme, games/hour, simulation size,
  headless Qt tests.

**Status:** 6A/6B implemented: PySide6 shell, navigation, themes, AppContext/DB wiring, Import
with preview/background ingest/job history, Review queue with source frame and editable board +
audit trail, and a Games table with filters/detail/JSONL export. Solver/Analytics/Settings remain
for 6C/6D.

**Acceptance:** full workflow possible in the app; headless Qt smoke tests; manual E2E checklist
passes.

## Backlog (after UI)

- **H5 soft anti-cluster.** H4 no-four-in-a-row is best, but 3-run/2x2 suppression remains
  (p≈0.03). Try a one-parameter penalty model after the UI.
- **H4-aware solver prior.** The interactive solver currently enumerates uniform mine
  assignments; condition on the no-four-run/anti-cluster prior later.

## Stage 7 — Packaging and release

PyInstaller spec, Windows build on GitHub Actions, artifact upload, optional tag-based release,
version metadata, final docs and README screenshots.

**Acceptance:** `NikoSweeper.exe` runs on a clean Windows machine; release workflow documented.

## Known blockers and open questions

- Only final boards are visible; per-click historical decisions cannot be evaluated. The solver
  is used interactively and in simulation.
- Payout semantics are confirmed for the test environment (balance reset to the bet; cash-out
  pays accumulated only; bomb pays 0). Production semantics may differ.
- Whether the "3 clear cells" are random or fixed remains open; final boards alone may not
  distinguish generator hypotheses.
- Gray cells show reward icons (confirmed). Cell numbers are not read by the ingest pipeline.
- The payout model still needs the Stage 5.5 per-bet correction before profitability is final.
