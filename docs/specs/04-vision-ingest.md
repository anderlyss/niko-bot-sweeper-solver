# 04 — Vision and ingest

## Status

Calibrated and implemented for two recordings. The original profile is
`left=360, right=1245, top=290, bottom=130`, kept segments `[19,38)`, `(39,140)`, `(149,223)`;
the full sample was processed into 131 validated games and reproduced the exploratory dataset
exactly on `(grid, bet, payout, outcome)` keys.

The 2026-12-07 recording uses a distinct `2026-12-07` profile: `left=540, right=985, top=110,
bottom=20` and `board_scale=1.25`. `bottom=20` is deliberate: the supplied `bottom=160` crop
clips the Wallet line for boards near the bottom edge, while `top=110`/`left`/`right` remain the
board crop. The full recording produced 103 validated games: 53 non-BOOM and 50 BOOM, all with
exactly 8 mines. Non-BOOM bets are not recoverable from this production Wallet (it is cumulative),
so they come from a local user-supplied order sidecar; BOOM bets are `-net`. Do not process
another video without confirming its crop profile first. A separate live-screenshot detector and
editable Solver screen are implemented for in-game hints; they are not used by the video ingest.

## Goal

Turn a recorded Discord chat video into validated `Game` records with provenance, never guessing
silently. The final board plus the header and Wallet line are sufficient for the current
analytics; cell numbers are intentionally not required.

## Calibration facts

- The sample is 1920x1080, 60 fps; the crop is 315x660.
- Cell origins are `x = 26, 94, 162, 230`; vertical pitch 40; cell tile 60x32.
- Fill classes: green (opened), blue (last-click highlight, opened), gray (auto-revealed safe),
  red (bomb). Background is dark and close to the gray fill, so the gray threshold is strict.
- Grid rows are found from thin vertical fill runs at `x+6`; a board is accepted only when all
  28 cells have a known fill, content is present in at least 27 cells, the red count is 8 or 9,
  and at least one opened cell exists.
- Rewards are classified from icon-color pixels in the **left** part of the cell: cyan is a
  diamond, gold is a money bag. The number is on the right; a blue/cyan `1` must not be counted
  as a diamond. Gray cells do show reward icons.
- The geometry and thresholds are calibrated for this recording/resolution/crop. A different
  resolution or Discord layout needs recalibration before ingest.
- The 2026-12-07 UI is the same layout at measured `1.25x`: cell tile 75x40, X origins measured
  at 36/121/206/291, Y pitch 50. `BoardGeometry.from_scale(1.25)` uses the scaled reference
  origins and still detects every board in the sample. New colours are darker: green `(17,83,55)`,
  red `(123,40,48)`, gray `(43,42,47)`; the gray fill needs a second dark-neutral band, and gap
  `(36,35,40)` must stay unknown. The small diamond can be partly covered by a purple digit, so
  the diamond-pixel threshold is lower; a bag still wins through its gold icon.
- The new UI header can sit closer to the board. `ocr_board_header` tries the scaled band and,
  if it yields no known outcome, a tight fallback band before rejecting the board.

## Pipeline

1. **Config.** `CropProfile` stores margins and the time window; `IngestConfig` adds cuts and a
   sampling stride. Kept segments are computed by subtracting half-open cuts.
2. **Sampling.** PyAV decodes cropped RGB frames every `step_sec` (default 1 s) across kept
   segments. The current implementation samples at a fixed stride; stable-scroll detection is
   not implemented because the stride plus deduplication was sufficient for the sample.
3. **Board detection.** Color masks and row runs locate each 4x7 grid; candidate tops are refined
   by ±2 px; invalid boards are rejected with a reason. Multiple boards in one frame are
   supported and sorted by top. Forwarded/indented messages can shift the whole board
   horizontally (~20 px); when a read leaves any safe-cell reward unclassified, the detector
   retries X shifts in `-8..32 px` and accepts only a valid read with the same fill grid and
   more rewards, so states are never changed by the retry.
4. **Cell parsing.** Each cell is classified as opened, post-loss (gray), or bomb by its modal
   fill. Reward icons are classified as bag/diamond by colour content in the left part of the
   cell; the right side is reserved for the number, so a blue/cyan `1` cannot become a diamond.
   A cell without a confident reward is flagged; the game is rejected rather than inventing a
   reward. Cell numbers are not read in this stage, so `adjacent_mines=None`; final-board
   analytics do not need them. The live Solver uses a separate screenshot/manual path.
5. **Chat OCR.** RapidOCR reads bands relative to the board top: header above, Wallet below,
   player command line above the header. Parsers are conservative and keep raw text.
6. **Outcome and money.** Two Wallet semantics are supported. The test environment resets the
   balance to the bet: `bet = balance_after - net`, `payout = balance_after` for a cash-out or
   perfect clear, `0` for a bomb. Production recordings keep a cumulative balance: the supplied
   non-BOOM bet map gives `payout = bet + net`, and a BOOM always has `bet = -net`, `payout = 0`.
   `net` is the signed value in parentheses. A cash-out below the bet is valid and is still a net
   loss. Header keywords identify `Perfect Clear`, `BOOM`, and cash-out/timed-out; with a
   production bet map a BOOM header is trusted when the cumulative balance is nonzero.
7. **Association.** Each board uses the header/wallet/player bands at its own `top`; the pipeline
   does not pair boards by arbitrary chat proximity.
8. **Deduplication.** With an external bet map, rounds are keyed by the normalized fill grid
   (blue→green); a recognized header beats a wallet-only fallback, so an edge-clipped sighting
   cannot turn a BOOM into a cash-out. A production-only second pass also merges adjacent
   sightings that share an identical cumulative `(balance, net)` within a conservative 2 s
   window; this catches a scrolled round whose edge row is misread as blue (which the grid key
   normalizes differently from gray). The merge prefers a recognized header and higher
   confidence; two conflicting recognized headers keep the best-evidence sighting and emit a
   warning instead of guessing. Without a bet map the original key (grid, balance, net, end
   reason) is preserved, and matching `(balance, net)` sightings outside the 2 s window are not
   collapsed. Scrolling duplicates collapse to the best sighting.
9. **Validation.** The complete board becomes a `Game`; every safe cell needs a reward. Mine
   count comes from red cells; bet is 100..30000; `payout - bet` must equal the Wallet net.
   Rejections are recorded with a machine-readable reason (missing wallet, unknown end, missing
   reward, invalid bet, net mismatch, validation error).
10. **Review.** Low-confidence records are written with confidence and warnings; the desktop
    Review queue/editor filters and corrects them with an audit trail.

## Live board and solver

- `ingest/live_board.py` detects a complete 4x7 live board from a full screenshot. It expects
  60x32 cells at 68x40 pitch (the sample UI), requires exactly 28 cell-sized components, and
  rejects partial boards, post-bomb red boards, and extra button/border components.
- Hidden cells are neutral dark; opened cells are green. Zero has no digit; 1 is blue, 2 is
  purple, 3 is red (3 only in a much older version and again in the 2026-12-07 era; the legacy
  hardened version has no 3). Rewards are gold bags or cyan diamonds. Detection is
  colour/threshold based, not OCR.
- The Solver screen supports file and clipboard screenshots, auto-detection, manual number/state
  correction, and the exact visible-number solver. No flood fill is assumed; the first click
  opens the 3 clear cells (the click plus two orthogonal neighbours, H2).
- Four live screenshots confirm H2: three show only the automatic 3 cells, all shaped as a click
  plus two orthogonal neighbours. They include clear cells numbered 0 and 2, so the set is not
  necessarily all zeroes; the detector reads 2 correctly. The fourth screenshot has one manual
  click on top of the 3 automatic cells.
- Limits: fixed UI scale/geometry; a cyan-tinted 1 can be read as 0. The live solver defaults to
  the H8-aware belief (H7 connectivity plus soft mine-edge dispersion) and the all-8 payout;
  the legacy H6 belief remains injectable for historical boards. Manual correction is the
  fallback.

## Crop profile

```
CropProfile(
  name: str,
  left_px: int, right_px: int,
  top_px: int = 0, bottom_px: int = 0,
  start_sec: float, end_sec: float | None,
  source_width: int | None, source_height: int | None,
)
```

The profile is data. `IngestConfig` adds `cuts: tuple[(start, end), ...]`, `step_sec`, and
`board_scale`. A profile change invalidates derived records and requires a re-ingest. The profile
name is stored with the games; JSONL is written after persistence so its `crop_profile_id`
matches the DB.

Non-BOOM production bets can be loaded with `--bet-map PATH`: a text sidecar with one integer
per non-BOOM round in appearance order, blank lines and `#` comments ignored. It is user data and
belongs in git-ignored `data/`. BOOM rounds do not consume a sidecar value. A count mismatch
raises instead of guessing or skipping.

## CLI

```bash
niko ingest calibrate --video recording.mkv --left-px ... --right-px ... \
  --top-px ... --bottom-px ... --start-sec ... --end-sec ... --time 60 --out overlay.png

niko ingest run --video recording.mkv --left-px ... --right-px ... \
  --top-px ... --bottom-px ... --start-sec ... --end-sec ... \
  --cut 38-39 --cut 140-149 --step 1.0 --out data/games.jsonl [--db data/niko.db]
```

For the 2026-12-07 profile:

```bash
niko ingest run --video "samples/2026-12-07 11-35-30.mkv" \
  --left-px 540 --right-px 985 --top-px 110 --bottom-px 20 \
  --crop-name 2026-12-07 --board-scale 1.25 --step 0.15 --ocr-dedup-window 0 \
  --bet-map data/bets_2026-12-07.txt \
  --out data/games_2026-12-07.jsonl --db data/niko_2026-12-07.db
```

For dense scrolling recordings, `--step 0.1`/`0.15` can be used with
`--ocr-dedup-window 2.0` to skip OCR for an unchanged normalized grid seen within that window.
The dedup applies before header/wallet/player OCR; board detection still runs at the full stride.
`--require-header` rejects boards whose outcome header is missing/unknown, and
`--min-confidence` rejects low-confidence games before they enter the JSONL.


`--debug-dir` writes annotated frames/board crops. `--max-frames` supports calibration and
smoke runs. JSONL is always written; the DB is optional and uses the existing video/crop-profile/
ingest-job repository. A completed `(video_sha256, profile_id)` job is skipped on rerun.

## Confidence and errors

- Per-cell and per-board confidence is stored; low fill confidence and unknown rewards are
  warnings.
- A board with an unknown state/reward, missing wallet, unknown end reason, invalid bet, or net
  mismatch is rejected with a reason, not patched.
- Player OCR is best-effort and noisy on the calibrated crop; names are low-trust until a wider
  player crop or review UI is calibrated.
- Ingest jobs are keyed by `(video_sha256, profile_id)`; completed jobs are not re-added. A
  failed/running job is not replaced atomically yet.

## Dependencies and performance

- PyAV for decode/crop; OpenCV for detection/annotation; RapidOCR ONNX for text; Pillow for
  debug images. All live in the `vision` extra and are imported lazily.
- Decoding and OCR stream over sampled frames; the sample runs at 1 fps. The Import screen runs
  ingest in a worker with progress/cancel; large-video parallelism remains future work.

## Testing

- Small committed fixtures in `tests/fixtures/vision/`: one BOOM and one Perfect Clear board with
  header, grid, and Wallet, plus expected JSON. No player names and no full video.
- Fast tests: config/crop/segments, pixel/cell classification, synthetic board detection,
  header/wallet/player string parsers, end-reason inference, Game building, dedup, persistence.
- `vision` tests: fixture board detection and OCR on the two committed images.
- `slow`/`vision` tests: PyAV segment iteration; skip when the local sample is absent.
- New geometry/scaling tests build synthetic 1.25x boards; production money/bet-map tests cover
  BOOM `-net`, non-BOOM `bet+net`, ordering, and count mismatch. A regression test covers the
  small diamond partly covered by a purple digit.
- Never use the full source video in the committed test suite.

## Open items

- Final-board numbers are not OCR'd; the live Solver uses colour-coded digits plus manual
  correction instead. Cyan/blue separation and multi-scale UI support remain rough.
- Production non-BOOM bets are invisible in the video (cumulative Wallet); a local sidecar is
  still required. Edge-clipped duplicate sightings are rejected as missing wallet but their
  rounds are retained from a clearer sighting.
- Player OCR needs a wider crop/review queue.
- The final-board detector geometry is calibrated for this resolution/crop; add a versioned
  calibration profile for other recordings. The live detector is likewise calibrated to one UI
  scale.
- Stable-scroll detection and a perceptual-hash deduplicator are future improvements; the current
  1 s stride plus grid/wallet dedup worked for the sample.
- Gray-cell reward icons are confirmed; the diamond rate in the sample (~56%) is higher than the
  developer's current statement and may reflect mixed test versions.
