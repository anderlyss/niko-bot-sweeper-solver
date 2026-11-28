# 01 — Domain model and storage

## Board geometry

- `BOARD_COLS = 4`, `BOARD_ROWS = 7`, `CELL_COUNT = 28`.
- Coordinates are `CellCoord(col: int, row: int)`, both 0-based.
- Neighbors are orthogonal only: `(col±1, row)`, `(col, row±1)`, clipped to bounds.
- `neighbor_count` is 2 (corner), 3 (edge), or 4 (interior); a number is `0..4`.

## Cell model

`Cell` fields:

- `coord: CellCoord`
- `state: CellState` — `hidden`, `revealed`, `bomb`
- `adjacent_mines: int | None` — present only for revealed non-bomb cells (0..4)
- `reward: RewardType | None` — `money_bag` or `diamond`; required for non-bomb cells when
  known (revealed green or gray post-loss), `None` otherwise
- `confidence: float` — 0..1 from OCR/vision; 1.0 for manual entry

Invariants:

- A `bomb` cell has no number and no reward.
- A revealed non-bomb cell has `adjacent_mines` and `reward`.
- A hidden cell may have unknown number/reward; it must not be treated as known.
- Validation rejects duplicate coordinates and anything outside the grid.

## Game model

`Game` fields:

- `id: UUID`
- `player: str | None`
- `bet: Decimal` — amount wagered, decimal string in storage
- `payout: Decimal | None` — amount paid by the bot, as observed; semantics per Q2
- `payout_kind: str` — `gross` | `net` | `unknown`
- `outcome: GameOutcome` — `win` | `loss` | `unknown`
- `mine_count: int | None` — 8 or 9 when known; derived when possible
- `board: Board`
- `provenance: Provenance`
- `confidence: float`
- `notes: str | None`
- `created_at: datetime` — UTC, ISO-8601 in storage

Derivations:

- Loss with a full reveal: `mine_count = number of bomb cells`.
- Win with full clear: `mine_count = 28 - number of revealed non-mine cells`; validate against
  8/9 and mark `unknown` on contradiction.
- `net = payout - bet` when `payout_kind == gross`, otherwise `net = payout` for `net`; for
  `unknown`, store only raw values and exclude from profit aggregates until resolved.

`Provenance` fields: `source_path`, `source_sha256`, `frame_time_sec`, `crop_profile_id`,
`ocr_confidence`, `reviewed_by_user: bool`, `raw_text: str | None`.

## Payout observation

OCR may yield text before it is fully understood. Store `PayoutObservation`:

- `raw_text: str`
- `bet: Decimal | None`
- `payout: Decimal | None`
- `currency: str | None`
- `confidence: float`

Parsing rules live in `analytics/payout.py` and are covered by fixtures. Unparsed text is kept,
never discarded.

## Persistence

SQLite via SQLAlchemy 2.0; migrations with Alembic. Tables:

- `videos` — path, sha256, duration, fps, resolution (when known)
- `crop_profiles` — name, left/right/top/bottom pixels, start/end seconds, source resolution
- `ingest_jobs` — video, profile, status, counters, error, started/finished timestamps
- `games` — scalar fields plus `board_json` (28 cells) and `payout_raw`
- `games_fts` — optional FTS5 index for notes/player (add only if the UI needs search)
- `corrections` — game id, field, old/new value, timestamp (audit of manual edits)
- `app_settings` — key/value JSON

Rationale: scalar columns support analytics; `board_json` keeps the 28-cell payload simple and
versionable. Schema changes require a migration and a spec update.

## Serialization

- Currency serializes as a decimal string (`"12.50"`), never a float.
- Timestamps are UTC ISO-8601 with `Z`.
- Boards serialize as an ordered list of 28 cell objects; order is row-major.
- Exports: JSONL (one game per line) and Parquet; DuckDB reads both.

## Validation boundaries

Pydantic models validate ingested and user-edited data. Invalid boards raise a domain error with
the failing coordinate, never a partial record.
