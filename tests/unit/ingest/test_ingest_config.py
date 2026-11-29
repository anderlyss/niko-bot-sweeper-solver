from pathlib import Path

import pytest
from pydantic import ValidationError

from niko_sweeper.ingest.config import CropProfile, IngestConfig


def make_crop(**overrides: object) -> CropProfile:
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


def make_config(
    *,
    crop: CropProfile | None = None,
    cuts: tuple[tuple[float, float], ...] = (),
    step_sec: float = 1.0,
    first_frame_sec: float | None = None,
) -> IngestConfig:
    return IngestConfig(
        video_path=Path("samples/test.mkv"),
        crop=make_crop() if crop is None else crop,
        cuts=cuts,
        step_sec=step_sec,
        first_frame_sec=first_frame_sec,
    )


def test_sample_profile_produces_calibrated_crop_box() -> None:
    crop = make_crop(source_width=1920, source_height=1080)

    assert crop.crop_box(1920, 1080) == (360, 290, 315, 660)


def test_negative_margins_are_rejected() -> None:
    with pytest.raises(ValidationError):
        make_crop(left_px=-1)
    with pytest.raises(ValidationError):
        make_crop(top_px=-1)


def test_empty_crop_with_known_frame_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_crop(right_px=2000, source_width=1920, source_height=1080)


def test_crop_box_validates_an_unknown_frame() -> None:
    crop = make_crop()

    with pytest.raises(ValueError, match="empty frame"):
        crop.crop_box(1500, 1080)


def test_end_must_be_after_start() -> None:
    with pytest.raises(ValidationError):
        make_crop(start_sec=10.0, end_sec=10.0)
    with pytest.raises(ValidationError):
        make_crop(start_sec=10.0, end_sec=5.0)


def test_open_ended_profile_is_allowed() -> None:
    crop = make_crop(end_sec=None)

    assert crop.end_sec is None


def test_kept_segments_remove_cuts() -> None:
    config = make_config(cuts=((38.0, 39.0), (140.0, 149.0)))

    assert config.kept_segments() == ((19.0, 38.0), (39.0, 140.0), (149.0, 223.0))


def test_kept_segments_accept_unsorted_and_clipping_cuts() -> None:
    config = make_config(cuts=((220.0, 230.0), (0.0, 10.0)))

    assert config.kept_segments() == ((19.0, 220.0),)


def test_kept_segments_can_remove_the_whole_window() -> None:
    config = make_config(cuts=((0.0, 300.0),))

    assert config.kept_segments() == ()


def test_kept_segments_respect_first_frame_and_end_override() -> None:
    config = make_config(
        cuts=((38.0, 39.0), (140.0, 149.0)),
        first_frame_sec=100.0,
    )

    assert config.kept_segments() == ((100.0, 140.0), (149.0, 223.0))
    assert config.kept_segments(30.0) == ()

    no_late_start = make_config(cuts=((38.0, 39.0),))
    assert no_late_start.kept_segments(30.0) == ((19.0, 30.0),)


def test_kept_segments_requires_a_known_end() -> None:
    config = make_config(crop=make_crop(end_sec=None))

    with pytest.raises(ValueError, match="end_sec"):
        config.kept_segments()


def test_is_in_cut_uses_half_open_intervals() -> None:
    config = make_config(cuts=((38.0, 39.0), (140.0, 149.0)))

    assert config.is_in_cut(38.0) is True
    assert config.is_in_cut(38.999) is True
    assert config.is_in_cut(39.0) is False
    assert config.is_in_cut(140.0) is True
    assert config.is_in_cut(19.0) is False


def test_invalid_cuts_are_rejected() -> None:
    with pytest.raises(ValidationError):
        make_config(cuts=((-1.0, 3.0),))
    with pytest.raises(ValidationError):
        make_config(cuts=((5.0, 5.0),))
    with pytest.raises(ValidationError):
        make_config(cuts=((10.0, 50.0), (40.0, 60.0)))


def test_step_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        make_config(step_sec=0.0)


def test_first_frame_must_be_non_negative() -> None:
    with pytest.raises(ValidationError):
        make_config(first_frame_sec=-1.0)
