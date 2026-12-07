from collections.abc import Iterator
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from niko_sweeper.ingest import pipeline
from niko_sweeper.ingest.config import IngestConfig
from niko_sweeper.ingest.frames import FrameSample
from niko_sweeper.ui.services import CropInputs, build_ingest_config

pytestmark = pytest.mark.ui


def make_config(tmp_path: Path) -> IngestConfig:
    video = tmp_path / "clip.mkv"
    video.write_bytes(b"not a real video")
    return build_ingest_config(video, CropInputs())


def frame(time_sec: float) -> FrameSample:
    return FrameSample(time_sec=time_sec, image=np.zeros((400, 400, 3), dtype=np.uint8))


def test_cancellation_returns_partial_result_with_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cancel = Event()

    def frames(_config: IngestConfig) -> Iterator[FrameSample]:
        yield frame(0.0)
        cancel.set()
        yield frame(1.0)
        yield frame(2.0)

    monkeypatch.setattr(pipeline, "iter_cropped_frames", frames)
    monkeypatch.setattr(pipeline, "detect_boards", lambda _image, _geometry: [])

    result = pipeline.ingest_video(make_config(tmp_path), should_cancel=cancel.is_set)

    assert result.frames_seen == 1
    assert result.games == []
    assert any("Cancelled after 1 frames" in warning for warning in result.warnings)


def test_no_cancellation_keeps_previous_behaviour(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def frames(_config: IngestConfig) -> Iterator[FrameSample]:
        yield frame(0.0)
        yield frame(1.0)

    monkeypatch.setattr(pipeline, "iter_cropped_frames", frames)
    monkeypatch.setattr(pipeline, "detect_boards", lambda _image, _geometry: [])

    result = pipeline.ingest_video(make_config(tmp_path))

    assert result.frames_seen == 2
    assert result.warnings == []
