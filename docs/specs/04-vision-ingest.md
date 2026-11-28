# 04 — Vision and ingest

## Status

Blocked until the user confirms a crop profile (`left_px`, `right_px`, `start_sec`, `end_sec`)
and permits processing the sample. Do not decode `samples/*` before that.

## Goal

Turn a recorded Discord chat video into validated `Game` records with provenance, never
guessing silently.

## Pipeline

1. **Probe and trim.** Open with PyAV; apply the crop profile and time range. Cache decoded
   frames; never re-decode an unchanged segment.
2. **Stable-frame selection.** Compute frame differences (mean absolute difference or SSIM) and
   keep frames where the chat has stopped scrolling for a short window. Collapse bursts with a
   perceptual hash to deduplicate.
3. **Region layout.** Locate board images and associated text blocks. Boards are color-rich
   rectangles (green/gray/red cells); text sits near them. Store bounding boxes, not hard-coded
   pixels.
4. **Board detection.** Build a color mask for cell backgrounds, find the largest 4×7 grid,
   estimate cell pitch, and sample each cell center. Validate aspect ratio and cell count;
   otherwise drop the frame with a reason.
5. **Cell parsing.** For each cell:
   - classify state by background: `revealed` (green), `bomb` (red), `hidden`/post-loss gray;
   - OCR the number for green cells (0..4), reject values outside range;
   - classify reward icon as `money_bag` or `diamond` via template matching, with a confidence
     score;
   - flag ambiguous cells for review instead of inventing values.
6. **Chat OCR.** Read text blocks near the board; extract player, bet, payout, outcome, and any
   raw text. Keep the raw text even when parsing fails. Use RapidOCR (ONNX); digit-specific
   preprocessing (threshold, upscale) improves small-text accuracy.
7. **Association.** Pair each board with its chat text using spatial proximity and frame order.
   Reject or flag ambiguous pairings (multiple boards in one frame, edited messages).
8. **Deduplication.** Perceptual hash of the board plus normalized text; keep one record per
   round. Scrolling duplicates must collapse.
9. **Validation.** Pydantic validates the record; mine count and outcome are derived per
   `01-domain.md`; contradictions are flagged, never patched silently.
10. **Review.** Low-confidence records enter a review queue. The desktop Review screen shows the
    cropped frame, the detected grid overlay, and editable fields. Manual edits are recorded in
    `corrections`.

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

The profile is data, not code. Multiple profiles can coexist. A profile change invalidates
cached frames and requires re-ingest.

## Calibration protocol

1. User provides crop values and permission.
2. Extract a few frames around a board; run detection; render an overlay image.
3. Compare the overlay and parsed grid with the user's manual reading.
4. Adjust region templates/thresholds; freeze them in a versioned calibration file.
5. Only then run the full video.

## Confidence and errors

- Per-cell and per-record confidence in `[0,1]`.
- Low confidence routes to review; it does not lower the threshold silently.
- Every dropped frame records a machine-readable reason (no board, off-grid, OCR out of range,
  ambiguous pairing).
- Ingest jobs are idempotent by `(video_sha256, profile_id)`; reruns replace derived records
  atomically.

## Dependencies and performance

- PyAV for decode/crop; OpenCV for detection; RapidOCR ONNX for text; Pillow and imagehash for
  hashing. `imageio-ffmpeg` is not required when PyAV is used.
- Process frames streaming; bounded worker pool for OCR; progress with cancel support.
- Target: a few frames per round, not full-rate processing. Cache aggressively.

## Testing

- Small committed fixtures (`tests/fixtures/`) with a cropped board, chat text, and expected JSON.
- Tests for state classification, number OCR post-processing, icon classification, pairing, and
  deduplication. Mark slow/vision tests with `slow`/`vision`.
- Never use the full source video in tests.
- Regression fixtures for every parsing bug.

## Open items

- Q3: do gray post-loss cells show reward icons?
- Q6: icon separability at recording resolution.
- Whether one frame can contain multiple boards (scroll layout) and how to split them.
