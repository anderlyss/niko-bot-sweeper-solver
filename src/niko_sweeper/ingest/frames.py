"""Frame extraction and cropping on top of PyAV.

PyAV belongs to the ``vision`` extra and is imported lazily, so importing this module (and
the pure helpers below) works without the vision stack installed. Decoding functions raise a
clear :class:`RuntimeError` if PyAV is missing.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from niko_sweeper.ingest.config import CropProfile, IngestConfig

RGB_NDIM = 3
RGB_CHANNELS = 3


@dataclass(frozen=True, slots=True)
class FrameSample:
    """A single decoded, cropped RGB frame.

    Attributes:
        time_sec: Presentation timestamp of the source frame, in seconds.
        image: RGB image with shape ``(height, width, 3)`` and ``uint8`` dtype.
    """

    time_sec: float
    image: np.ndarray

    @property
    def width(self) -> int:
        """Return the cropped frame width in pixels."""
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        """Return the cropped frame height in pixels."""
        return int(self.image.shape[0])


def crop_frame(image: np.ndarray, crop: CropProfile) -> np.ndarray:
    """Apply ``crop`` to an RGB image without copying when possible.

    Args:
        image: Source RGB image with shape ``(height, width, 3)``.
        crop: Margins to remove from the image.

    Returns:
        The cropped view as an RGB ``uint8`` array.

    Raises:
        ValueError: If ``image`` is not RGB or the crop leaves no area.
    """
    if image.ndim != RGB_NDIM or image.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an RGB image, got shape {image.shape}")
    height, width = image.shape[:2]
    left, top, crop_width, crop_height = crop.crop_box(int(width), int(height))
    return image[top : top + crop_height, left : left + crop_width]


def iter_cropped_frames(config: IngestConfig) -> Iterator[FrameSample]:
    """Yield cropped frames sampled every ``config.step_sec`` across kept segments.

    The container is always closed, including when the consumer stops early or decoding
    raises.

    Args:
        config: Video path, crop profile, cuts, and sampling stride.

    Yields:
        One :class:`FrameSample` per sampled frame, in playback order.

    Raises:
        RuntimeError: If the vision extra (PyAV) is not installed.
    """
    av_module = _load_av()
    container = av_module.open(str(config.video_path))
    try:
        stream = container.streams.video[0]
        duration = _duration_sec(av_module, container, stream)
        profile_end = config.crop.end_sec
        if profile_end is None:
            end = duration
        elif duration is None:
            end = profile_end
        else:
            end = min(profile_end, duration)
        for segment_start, segment_end in config.kept_segments(end):
            yield from _iter_segment(
                av_module, container, stream, config, segment_start, segment_end
            )
    finally:
        container.close()


def frame_at(config: IngestConfig, time_sec: float) -> FrameSample | None:
    """Return the first decoded frame at or after ``time_sec``, or ``None`` if unavailable.

    The frame is cropped with ``config.crop``. Times inside a cut, before the sampling
    window, or outside a defined end are rejected without decoding.

    Args:
        config: Video path and crop profile.
        time_sec: Target presentation time in seconds.

    Returns:
        A cropped :class:`FrameSample`, or ``None`` when no frame can be produced.

    Raises:
        RuntimeError: If the vision extra (PyAV) is not installed.
    """
    start = config.crop.start_sec
    if config.first_frame_sec is not None:
        start = max(start, config.first_frame_sec)
    if time_sec < start or config.is_in_cut(time_sec):
        return None
    end = config.crop.end_sec
    if end is not None and time_sec >= end:
        return None

    av_module = _load_av()
    container = av_module.open(str(config.video_path))
    try:
        stream = container.streams.video[0]
        container.seek(int(time_sec * av_module.time_base), backward=True)
        for frame in container.decode(stream):
            frame_time = _frame_time_sec(frame)
            if frame_time is None or frame_time + 1e-6 < time_sec:
                continue
            image = frame.to_ndarray(format="rgb24")
            return FrameSample(time_sec=frame_time, image=crop_frame(image, config.crop))
        return None
    finally:
        container.close()


def _iter_segment(  # noqa: PLR0913, PLR0917
    av_module: Any,
    container: Any,
    stream: Any,
    config: IngestConfig,
    start: float,
    end: float,
) -> Iterator[FrameSample]:
    container.seek(int(start * av_module.time_base), backward=True)
    next_target = start
    for frame in container.decode(stream):
        frame_time = _frame_time_sec(frame)
        if frame_time is None or frame_time + 1e-6 < start:
            continue
        if frame_time >= end:
            return
        if frame_time + 1e-6 < next_target:
            continue
        image = frame.to_ndarray(format="rgb24")
        yield FrameSample(time_sec=frame_time, image=crop_frame(image, config.crop))
        next_target += config.step_sec


def _frame_time_sec(frame: Any) -> float | None:
    if frame.time is not None:
        return float(frame.time)
    if frame.pts is not None and frame.time_base is not None:
        return float(frame.pts * frame.time_base)
    return None


def _duration_sec(av_module: Any, container: Any, stream: Any) -> float | None:
    if container.duration is not None:
        return float(container.duration / av_module.time_base)
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    return None


def _load_av() -> Any:
    try:
        import av  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "frame decoding requires the 'vision' extra (PyAV); install with `uv sync --all-extras`"
        ) from exc
    return av
