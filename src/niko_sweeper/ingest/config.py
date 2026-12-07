"""Pure ingest configuration: crop profiles and sampling windows.

Importing this module never opens a video or touches the filesystem, so profiles can be
validated and serialized before any decoding happens.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

TimeRange = tuple[float, float]


class CropProfile(BaseModel):
    """Pixel crop and time window applied to every decoded source frame.

    ``left_px``, ``right_px``, ``top_px`` and ``bottom_px`` are margins removed from the
    source frame, so the cropped width is ``source_width - left_px - right_px``. When both
    source dimensions are known they are validated eagerly; otherwise :meth:`crop_box`
    performs the same validation on use.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    left_px: int = Field(ge=0)
    right_px: int = Field(ge=0)
    top_px: int = Field(default=0, ge=0)
    bottom_px: int = Field(default=0, ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float | None = None
    source_width: int | None = Field(default=None, gt=0)
    source_height: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_window_and_frame(self) -> Self:
        if self.end_sec is not None and self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        if self.source_width is not None and self.source_height is not None:
            self.crop_box(self.source_width, self.source_height)
        return self

    def crop_box(self, source_width: int, source_height: int) -> tuple[int, int, int, int]:
        """Return ``(left, top, width, height)`` for a frame of the given pixel size.

        Args:
            source_width: Width of the uncropped source frame in pixels.
            source_height: Height of the uncropped source frame in pixels.

        Returns:
            The crop origin and the positive cropped dimensions.

        Raises:
            ValueError: If the margins leave a non-positive width or height.
        """
        width = source_width - self.left_px - self.right_px
        height = source_height - self.top_px - self.bottom_px
        if width <= 0 or height <= 0:
            raise ValueError(
                f"crop profile {self.name!r} leaves an empty frame: {width}x{height} "
                f"from {source_width}x{source_height}"
            )
        return self.left_px, self.top_px, width, height


class IngestConfig(BaseModel):
    """A video source, its crop profile, skipped intervals, and sampling stride."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    video_path: Path
    crop: CropProfile
    cuts: tuple[TimeRange, ...] = ()
    step_sec: float = Field(default=1.0, gt=0.0)
    first_frame_sec: float | None = Field(default=None, ge=0.0)
    board_scale: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_cuts(self) -> Self:
        for lo, hi in self.cuts:
            if lo < 0 or hi <= lo:
                raise ValueError(f"invalid cut ({lo}, {hi}): must satisfy 0 <= lo < hi")
        ordered = sorted(self.cuts)
        for previous, current in pairwise(ordered):
            if current[0] < previous[1]:
                raise ValueError(f"cuts overlap: {previous} and {current}")
        return self

    def is_in_cut(self, time_sec: float) -> bool:
        """Return whether ``time_sec`` falls inside any cut (half-open ``[lo, hi)``)."""
        return any(lo <= time_sec < hi for lo, hi in self.cuts)

    def kept_segments(self, end_sec: float | None = None) -> tuple[TimeRange, ...]:
        """Return the sampling segments that remain after removing cuts.

        Args:
            end_sec: Optional override for ``crop.end_sec``, used when the profile leaves
                the end open and the caller knows the decoded video duration.

        Returns:
            Sorted, non-empty ``(start, end)`` pairs clipped to ``[start, end]``.

        Raises:
            ValueError: If neither ``end_sec`` nor ``crop.end_sec`` is available.
        """
        start = self.crop.start_sec
        if self.first_frame_sec is not None:
            start = max(start, self.first_frame_sec)
        end = self.crop.end_sec if end_sec is None else end_sec
        if end is None:
            raise ValueError("kept_segments requires crop.end_sec or an explicit end_sec")
        if end <= start:
            return ()
        return _subtract_cuts(start, end, self.cuts)


def _subtract_cuts(
    start: float,
    end: float,
    cuts: tuple[TimeRange, ...],
) -> tuple[TimeRange, ...]:
    segments: list[TimeRange] = [(start, end)]
    for cut_lo, cut_hi in sorted(cuts):
        remaining: list[TimeRange] = []
        for seg_lo, seg_hi in segments:
            if cut_hi <= seg_lo or cut_lo >= seg_hi:
                remaining.append((seg_lo, seg_hi))
                continue
            if cut_lo > seg_lo:
                remaining.append((seg_lo, cut_lo))
            if cut_hi < seg_hi:
                remaining.append((cut_hi, seg_hi))
        segments = remaining
    return tuple((lo, hi) for lo, hi in segments if hi > lo)
