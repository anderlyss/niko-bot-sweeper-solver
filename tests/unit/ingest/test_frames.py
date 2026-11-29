from pathlib import Path

import numpy as np
import pytest

from niko_sweeper.ingest.config import CropProfile, IngestConfig
from niko_sweeper.ingest.frames import FrameSample, crop_frame, frame_at, iter_cropped_frames

SAMPLE_VIDEO = Path(__file__).resolve().parents[3] / "samples" / "2026-11-28 20-02-06.mkv"


def sample_crop(**overrides: object) -> CropProfile:
    values: dict[str, object] = {
        "name": "sample",
        "left_px": 360,
        "right_px": 1245,
        "top_px": 290,
        "bottom_px": 130,
        "start_sec": 19.0,
        "end_sec": 223.0,
    }
    values.update(overrides)
    return CropProfile(**values)  # type: ignore[arg-type]


def test_crop_frame_extracts_the_configured_window() -> None:
    image = np.arange(10 * 20 * 3, dtype=np.uint8).reshape(10, 20, 3)
    crop = sample_crop(left_px=2, right_px=3, top_px=1, bottom_px=2)

    cropped = crop_frame(image, crop)

    assert cropped.shape == (7, 15, 3)
    assert np.array_equal(cropped, image[1:8, 2:17])


def test_crop_frame_rejects_non_rgb_input() -> None:
    with pytest.raises(ValueError, match="RGB"):
        crop_frame(np.zeros((10, 20), dtype=np.uint8), sample_crop())


def test_frame_sample_reports_dimensions() -> None:
    sample = FrameSample(time_sec=1.5, image=np.zeros((660, 315, 3), dtype=np.uint8))

    assert sample.width == 315
    assert sample.height == 660
    assert sample.time_sec == 1.5


def test_invalid_open_ended_crop_cannot_build_a_config_window() -> None:
    config = IngestConfig(
        video_path=Path("samples/missing.mkv"),
        crop=sample_crop(end_sec=None),
    )

    with pytest.raises(ValueError, match="end_sec"):
        config.kept_segments()


@pytest.mark.vision
@pytest.mark.slow
def test_iter_cropped_frames_decodes_and_skips_cuts() -> None:
    if not SAMPLE_VIDEO.exists():
        pytest.skip("sample video is not present")

    config = IngestConfig(
        video_path=SAMPLE_VIDEO,
        crop=sample_crop(start_sec=19.0, end_sec=22.0),
        cuts=((20.5, 21.5),),
        step_sec=1.0,
    )

    frames = list(iter_cropped_frames(config))

    assert frames
    assert all(frame.image.shape == (660, 315, 3) for frame in frames)
    assert all(frame.image.dtype == np.uint8 for frame in frames)
    times = [frame.time_sec for frame in frames]
    assert times == sorted(times)
    assert not any(20.5 <= time < 21.5 for time in times)


@pytest.mark.vision
@pytest.mark.slow
def test_frame_at_returns_a_calibration_frame() -> None:
    if not SAMPLE_VIDEO.exists():
        pytest.skip("sample video is not present")

    config = IngestConfig(video_path=SAMPLE_VIDEO, crop=sample_crop())

    frame = frame_at(config, 20.0)

    assert frame is not None
    assert abs(frame.time_sec - 20.0) < 0.1
    assert frame.image.shape == (660, 315, 3)
    assert frame_at(config, 18.0) is None
    assert frame_at(config, 224.0) is None


@pytest.mark.vision
@pytest.mark.slow
def test_frame_at_skips_cut_intervals() -> None:
    if not SAMPLE_VIDEO.exists():
        pytest.skip("sample video is not present")

    config = IngestConfig(
        video_path=SAMPLE_VIDEO,
        crop=sample_crop(),
        cuts=((20.5, 21.5),),
    )

    assert frame_at(config, 21.0) is None
