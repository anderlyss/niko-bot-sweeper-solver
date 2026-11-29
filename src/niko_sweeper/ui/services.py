"""Qt-free services that the desktop screens call.

Keeping ingest orchestration and preview rendering here means the widgets contain no business
logic and the behaviour can be tested without a display.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Protocol

import numpy as np

from niko_sweeper.domain.game import Game
from niko_sweeper.ingest.board import BoardObservation, annotate_detections, detect_boards
from niko_sweeper.ingest.config import CropProfile, IngestConfig, TimeRange
from niko_sweeper.ingest.frames import FrameSample, frame_at
from niko_sweeper.ingest.pipeline import (
    CancelCheck,
    IngestResult,
    ProgressCallback,
    VideoMetadata,
    ingest_video,
    probe_video_metadata,
    write_games_jsonl,
)

if TYPE_CHECKING:
    from niko_sweeper.ingest.persistence import PersistResult

CUT_PARTS = 2


class PreviewError(ValueError):
    """Raised when a preview cannot be produced from the selected video, crop, or time."""


@dataclass(frozen=True, slots=True)
class CropInputs:
    """Raw values from the import form, before validation."""

    left_px: int = 0
    right_px: int = 0
    top_px: int = 0
    bottom_px: int = 0
    start_sec: float = 0.0
    end_sec: float | None = None
    cuts: str = ""
    step_sec: float = 1.0
    first_frame_sec: float | None = None
    name: str = "ui"


def parse_cuts(raw: str) -> tuple[TimeRange, ...]:
    """Parse a comma-separated ``START-END`` cut list.

    Args:
        raw: User input such as ``"38-39, 55-60.5"``; blank means no cuts.

    Returns:
        The cut intervals in input order.

    Raises:
        ValueError: If an entry is malformed or has a non-positive duration.
    """
    text = raw.strip()
    if not text:
        return ()
    cuts: list[TimeRange] = []
    for entry in text.split(","):
        part = entry.strip()
        if not part:
            raise ValueError("Cuts cannot contain empty entries; use comma-separated START-END.")
        bounds = part.split("-")
        if len(bounds) != CUT_PARTS or not all(bounds):
            raise ValueError(f"Cut {part!r} is not a START-END pair, for example 38-39.")
        try:
            start, end = float(bounds[0]), float(bounds[1])
        except ValueError as exc:
            raise ValueError(f"Cut {part!r} must use numbers, for example 38-39.") from exc
        if start < 0 or end <= start:
            raise ValueError(f"Cut {part!r} must satisfy 0 <= START < END.")
        cuts.append((start, end))
    return tuple(cuts)


def build_ingest_config(video_path: Path | None, crop: CropInputs) -> IngestConfig:
    """Validate form values and assemble an :class:`IngestConfig`.

    Args:
        video_path: Selected video file, or ``None`` when nothing is selected.
        crop: Crop margins, time window, cuts, and sampling stride.

    Returns:
        A validated ingest configuration.

    Raises:
        ValueError: If the video is missing, the time window is inverted, the stride is not
            positive, or the cut list is malformed.
    """
    if video_path is None or not str(video_path).strip():
        raise ValueError("Choose a video file first.")
    if crop.step_sec <= 0:
        raise ValueError("Step must be greater than zero seconds.")
    if crop.end_sec is not None and crop.end_sec <= crop.start_sec:
        raise ValueError("End time must be after the start time.")
    profile = CropProfile(
        name=crop.name,
        left_px=crop.left_px,
        right_px=crop.right_px,
        top_px=crop.top_px,
        bottom_px=crop.bottom_px,
        start_sec=crop.start_sec,
        end_sec=crop.end_sec,
    )
    return IngestConfig(
        video_path=video_path,
        crop=profile,
        cuts=parse_cuts(crop.cuts),
        step_sec=crop.step_sec,
        first_frame_sec=crop.first_frame_sec,
    )


type FrameProvider = Callable[[IngestConfig, float], FrameSample | None]
type BoardDetector = Callable[[np.ndarray], list[BoardObservation]]
type Annotator = Callable[[np.ndarray, Sequence[BoardObservation]], np.ndarray]


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """One decoded frame, its detections, and an annotated image."""

    frame: FrameSample
    boards: tuple[BoardObservation, ...]
    image: np.ndarray
    warnings: tuple[str, ...] = ()

    @property
    def board_count(self) -> int:
        """Return the number of detected boards."""
        return len(self.boards)

    @property
    def summary(self) -> str:
        """Return a short human-readable description of the preview."""
        if not self.boards:
            return f"No board found at {self.frame.time_sec:.2f} s."
        return (
            f"{self.board_count} board{'s' if self.board_count != 1 else ''} detected "
            f"at {self.frame.time_sec:.2f} s."
        )


class PreviewService:
    """Render a cropped frame and its board detections for the Import screen.

    The frame provider, detector, and annotator are injectable so tests can use a committed
    fixture or a synthetic frame without decoding a video.
    """

    def __init__(
        self,
        *,
        frame_provider: FrameProvider = frame_at,
        detector: BoardDetector = detect_boards,
        annotator: Annotator = annotate_detections,
    ) -> None:
        self._frame_provider = frame_provider
        self._detector = detector
        self._annotator = annotator

    def preview(self, config: IngestConfig, time_sec: float) -> PreviewResult:
        """Decode one frame, detect boards, and draw the calibration overlay.

        Args:
            config: Video, crop, cuts, and stride.
            time_sec: Presentation time to preview.

        Returns:
            The frame, detected boards, and an annotated RGB image.

        Raises:
            PreviewError: If no frame exists at ``time_sec`` for this crop and cut set.
        """
        frame = self._frame_provider(config, time_sec)
        if frame is None:
            raise PreviewError(
                f"No frame at {time_sec:.2f} s. Check the time range, cuts, and crop."
            )
        boards = tuple(self._detector(frame.image))
        warnings: list[str] = []
        try:
            image = self._annotator(frame.image, boards)
        except RuntimeError as exc:
            image = frame.image
            warnings.append(str(exc))
        return PreviewResult(frame=frame, boards=boards, image=image, warnings=tuple(warnings))


@dataclass(frozen=True, slots=True)
class IngestRunRequest:
    """Everything needed to run one ingest job and write its outputs."""

    config: IngestConfig
    jsonl_path: Path
    db_path: Path | None = None
    max_frames: int | None = None


@dataclass(frozen=True, slots=True)
class IngestOutcome:
    """Result of an ingest job, including output and persistence evidence."""

    result: IngestResult
    jsonl_path: Path
    persisted: PersistResult | None = None
    cancelled: bool = False
    elapsed_sec: float = 0.0
    persist_error: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


class IngestRunner(Protocol):
    """Callable interface implemented by :class:`IngestService` and test fakes."""

    def run(
        self,
        request: IngestRunRequest,
        *,
        progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> IngestOutcome:
        """Run the job, reporting progress and honouring cooperative cancellation."""
        ...


type PersistCallable = Callable[..., "PersistResult"]
type ProbeCallable = Callable[[Path], VideoMetadata | None]
type WriteJsonlCallable = Callable[[Iterable[Game], Path], None]
type IngestCallable = Callable[..., IngestResult]


class IngestService:
    """Run detection, write JSONL, and optionally persist games to SQLite.

    All collaborators are injectable so the UI can be exercised without decoding video or
    opening the real database.
    """

    def __init__(
        self,
        *,
        ingest: IngestCallable = ingest_video,
        persist: PersistCallable | None = None,
        probe: ProbeCallable = probe_video_metadata,
        write_jsonl: WriteJsonlCallable = write_games_jsonl,
    ) -> None:
        self._ingest = ingest
        self._persist = persist if persist is not None else default_persist()
        self._probe = probe
        self._write_jsonl = write_jsonl

    def run(
        self,
        request: IngestRunRequest,
        *,
        progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> IngestOutcome:
        """Execute one ingest request.

        The JSONL file is written even when cancellation stops the run early, so the user
        keeps the games found so far. A database failure after JSONL output is reported in
        :attr:`IngestOutcome.persist_error` instead of discarding the completed JSONL work.

        Args:
            request: Video config, output paths, and optional frame limit.
            progress: Optional callback receiving the sampled-frame count.
            should_cancel: Optional cooperative cancellation check.

        Returns:
            The detection result, written paths, and persistence evidence.

        Raises:
            OSError: If the video or output cannot be read or written.
            RuntimeError: If the vision or persistence stack is unavailable.
            ValueError: If ingest validation fails.
        """
        started = monotonic()
        result = self._ingest(
            request.config,
            max_frames=request.max_frames,
            progress=progress,
            should_cancel=should_cancel,
        )
        cancelled = should_cancel is not None and should_cancel()
        self._write_jsonl(result.games, request.jsonl_path)

        persisted: PersistResult | None = None
        persist_error: str | None = None
        warnings: list[str] = []
        if request.db_path is not None:
            try:
                persisted = self._persist(
                    result.games,
                    request.config,
                    self._probe(request.config.video_path),
                    request.db_path,
                    counters=_job_counters(result),
                )
            except (OSError, RuntimeError, ValueError) as exc:
                persist_error = f"Games were written to JSONL, but the database save failed: {exc}"
                warnings.append(persist_error)
        return IngestOutcome(
            result=result,
            jsonl_path=request.jsonl_path,
            persisted=persisted,
            cancelled=cancelled,
            elapsed_sec=monotonic() - started,
            persist_error=persist_error,
            warnings=tuple(warnings),
        )


def _job_counters(result: IngestResult) -> dict[str, int]:
    counters = {
        "frames_seen": result.frames_seen,
        "boards_found": result.boards_found,
        "games": len(result.games),
        "duplicates": result.duplicates,
        "rejected": len(result.rejected),
    }
    for reason, count in result.rejection_counts.items():
        counters[f"rejected:{reason}"] = count
    return counters


def default_persist() -> PersistCallable:
    """Import the persistence function lazily to keep module import cost low."""
    from niko_sweeper.ingest.persistence import persist_games  # noqa: PLC0415

    return persist_games
