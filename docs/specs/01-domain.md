# 01 — Domain model and storage

## Board geometry

- `BOARD_COLS = 4`, `BOARD_ROWS = 7`, `CELL_COUNT = 28`.
- Coordinates are `CellCoord(col: int, row: int)`, both 0-based.
- Neighbors are orthogonal only: `(col±1, row)`, `(col, row±1)`, clipped to bounds.
- `neighbor_count` is 2 (corner), 3 (edge), or 4 (interior); a number is `0..4`.

## Cell model

`Cell` fields:

- `coord: CellCoord`
- `state: CellState` — `hidden`, `revealed` (opened by the player, green), `post_loss`
  (historical name; non-mine auto-revealed by the bot after any round end, gray), `bomb`
- `adjacent_mines: int | None` — the number when known; only revealed/post-loss non-bomb cells
  may carry it. Final-board gray cells usually show no number, so `None` is valid for known-safe
  cells on a final board.
- `reward: RewardType | None` — `money_bag` or `diamond`; required for revealed/post-loss
  non-bomb cells when known, `None` otherwise
- `confidence: float` — 0..1 from OCR/vision; 1.0 for manual entry

Invariants:

- A `bomb` cell has no number and no reward.
- A `revealed` or `post_loss` non-bomb cell requires a reward. Its `adjacent_mines` may be
  `None` when the final board does not expose the number; the solver requires numbers and will
  reject such a board.
- A `hidden` cell has neither `adjacent_mines` nor `reward`; unknown values stay `None`.
- Only `revealed` counts as "opened by the player"; `post_loss` never contributes to payout
  features such as opened-cell counts.
- The bot shows the whole board after every round end, so a complete final board has no hidden
  cells. Validation rejects duplicate coordinates and anything outside the grid.

## Game model

`Game` fields:

- `id: UUID`
- `player: str | None`
- `bet: Decimal` — amount wagered; `100 <= bet <= 30000`, decimal string in storage
- `payout: Decimal | None` — amount paid by the bot, as observed; `>= 0`; semantics per Q2
- `payout_kind: str` — `gross` | `net` | `unknown`
- `outcome: GameOutcome` — `win` means the round ended without a bomb (cash-out or perfect
  clear); it does **not** imply positive net. A cash-out below the bet is a net loss. `loss`
  means a bomb ended the round.
- `mine_count: int | None` — 8 or 9 when known; derived when possible
- `board: Board`
- `provenance: Provenance`
- `payout_raw: str | None` — raw chat text associated with the payout, kept for parsing
- `confidence: float`
- `notes: str | None`
- `created_at: datetime` — UTC, ISO-8601 in storage

Bet limits are game rules, not preferences: `MIN_BET = Decimal("100")`,
`MAX_BET = Decimal("30000")`. Money must be finite (no NaN/Infinity) and non-negative where
applicable. An out-of-range bet is a validation error, not a clamped value; OCR mistakes must be
corrected by review.

Derivations:

- Derivation only applies to a **complete final board** (no `hidden` cells). An incomplete board
  cannot distinguish hidden safe cells from hidden mines; explicit `mine_count` is allowed but
  never inferred from partial data.
- Loss with a full reveal: `mine_count = number of bomb cells`.
- Win with a complete final board: `mine_count = 28 - (count of non-mine cells in revealed or
  post_loss state)`; validate against 8/9 and mark `unknown` on contradiction.
- An explicit `mine_count` that contradicts a derivable value is rejected, not silently kept.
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
