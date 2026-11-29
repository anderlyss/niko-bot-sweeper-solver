from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication, QScrollArea
from pytestqt.qtbot import QtBot

from niko_sweeper.ingest.frames import FrameSample
from niko_sweeper.ingest.pipeline import CancelCheck, IngestResult, ProgressCallback
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.main_window import MainWindow
from niko_sweeper.ui.screens.import_screen import ImportScreen
from niko_sweeper.ui.services import (
    CropInputs,
    IngestOutcome,
    IngestRunRequest,
    PreviewService,
    build_ingest_config,
)
from niko_sweeper.ui.theme import Theme, ThemeManager

pytestmark = pytest.mark.ui
FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "vision"


def make_screen(
    context: AppContext,
    *,
    preview_service: PreviewService | None = None,
    ingest_service: object | None = None,
) -> ImportScreen:
    return ImportScreen(
        context,
        preview_service=preview_service,
        ingest_service=ingest_service,  # type: ignore[arg-type]
    )


def test_form_defaults_are_neutral_and_generic(app_context: AppContext, qtbot: QtBot) -> None:
    screen = make_screen(app_context)
    qtbot.addWidget(screen)

    assert screen.left_spin.value() == 0
    assert screen.right_spin.value() == 0
    assert screen.top_spin.value() == 0
    assert screen.bottom_spin.value() == 0
    assert screen.start_spin.value() == 0
    assert screen.end_spin.value() == 0
    assert screen.step_spin.value() == 1.0
    assert screen.cancel_button.isEnabled() is False
    assert screen.job_table.columnCount() == 6
    assert "No imports" in screen.jobs_hint.text()


def test_build_config_requires_video_and_valid_cuts(
    app_context: AppContext,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    screen = make_screen(app_context)
    qtbot.addWidget(screen)

    with pytest.raises(ValueError, match="Choose a video"):
        screen.build_config()

    video = tmp_path / "clip.mkv"
    video.write_bytes(b"not a real video")
    screen.video_path_edit.setText(str(video))
    config = screen.build_config()
    assert config.video_path == video
    assert config.crop.end_sec is None

    screen.end_spin.setValue(2.0)
    screen.start_spin.setValue(3.0)
    with pytest.raises(ValueError, match="End time"):
        screen.build_config()

    screen.start_spin.setValue(0.0)
    screen.cuts_edit.setText("nope")
    with pytest.raises(ValueError, match="START-END"):
        screen.build_config()


@pytest.mark.vision
def test_preview_renders_committed_board_fixture(
    app_context: AppContext,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    from PIL import Image  # noqa: PLC0415 - committed fixture decoding needs the vision extra

    image = np.asarray(Image.open(FIXTURE_DIR / "board_perfect.png").convert("RGB"))
    sample = FrameSample(time_sec=12.5, image=image)
    service = PreviewService(frame_provider=lambda _config, _time: sample)
    screen = make_screen(app_context, preview_service=service)
    qtbot.addWidget(screen)
    video = tmp_path / "clip.mkv"
    video.write_bytes(b"not a real video")
    screen.video_path_edit.setText(str(video))
    screen.preview_time_spin.setValue(12.5)

    screen.preview_frame()

    assert screen.preview_result is not None
    assert screen.preview_result.board_count == 1
    assert screen.preview_pixmap is not None
    assert not screen.preview_pixmap.isNull()
    assert "1 board detected" in screen.preview_status_label.text()
    assert screen.preview_status_label.property("tone") == "success"


def test_preview_reports_missing_frame_inline(
    app_context: AppContext,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    service = PreviewService(frame_provider=lambda _config, _time: None)
    screen = make_screen(app_context, preview_service=service)
    qtbot.addWidget(screen)
    video = tmp_path / "clip.mkv"
    video.write_bytes(b"not a real video")
    screen.video_path_edit.setText(str(video))

    screen.preview_frame()

    assert screen.preview_result is None
    assert screen.status_label.property("tone") == "error"
    assert "No frame" in screen.status_label.text()


class FakeIngestService:
    def __init__(self, outcome: IngestOutcome) -> None:
        self.outcome = outcome

    def run(
        self,
        request: IngestRunRequest,
        *,
        progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> IngestOutcome:
        if progress is not None:
            progress(3)
        return self.outcome


def test_run_updates_controls_and_summary(
    app_context: AppContext,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    outcome = IngestOutcome(
        result=IngestResult(
            games=[],
            rejected=[],
            frames_seen=3,
            boards_found=0,
            duplicates=0,
        ),
        jsonl_path=tmp_path / "games.jsonl",
        elapsed_sec=0.5,
    )
    service = FakeIngestService(outcome)
    screen = make_screen(app_context, ingest_service=service)
    qtbot.addWidget(screen)
    video = tmp_path / "clip.mkv"
    video.write_bytes(b"not a real video")
    screen.video_path_edit.setText(str(video))
    screen.save_db_checkbox.setChecked(False)

    screen.start_ingest()
    qtbot.waitUntil(lambda: not screen.busy, timeout=2000)

    assert screen.run_button.isEnabled()
    assert not screen.cancel_button.isEnabled()
    assert screen.status_label.property("tone") == "success"
    assert "Imported 0 games from 3 frames" in screen.status_label.text()
    assert "Games saved: 0" in screen.log_view.toPlainText()


def test_job_history_lists_existing_jobs(app_context: AppContext, qtbot: QtBot) -> None:
    app_context.init_db()
    with app_context.repository() as repository:
        profile = repository.create_crop_profile("sample", left_px=360, right_px=1245)
        job = repository.create_ingest_job("a" * 64, profile.id)
        repository.update_ingest_job_status(job.id, "completed")

    screen = make_screen(app_context)
    qtbot.addWidget(screen)

    assert screen.job_table.rowCount() == 1
    assert screen.job_table.item(0, 1).text() == "completed"
    assert screen.job_table.item(0, 3).text() == "sample"


def test_primary_action_area_is_visible_at_default_window_size(
    app_context: AppContext,
    qtbot: QtBot,
    qapp: QApplication,
) -> None:
    ThemeManager().apply(qapp, Theme.DARK)
    window = MainWindow(app_context)
    qtbot.addWidget(window)
    window.resize(1220, 820)
    window.show()
    window.navigate("import")
    qtbot.wait(50)

    assert (window.width(), window.height()) == (1220, 820)
    screen = window.screens["import"]
    assert isinstance(screen, ImportScreen)
    controls = {
        "run_button": screen.run_button,
        "cancel_button": screen.cancel_button,
        "progress_bar": screen.progress_bar,
        "status_label": screen.status_label,
        "jsonl_path_edit": screen.jsonl_path_edit,
        "db_path_edit": screen.db_path_edit,
        "start_spin": screen.start_spin,
        "end_spin": screen.end_spin,
        "step_spin": screen.step_spin,
        "cuts_edit": screen.cuts_edit,
        "preview_button": screen.preview_button,
    }
    for name, control in controls.items():
        assert control.isVisibleTo(window), f"{name} is not visible"

    scroll = screen.findChild(QScrollArea)
    assert scroll is not None
    viewport_rect = QRect(
        scroll.viewport().mapTo(window, QPoint(0, 0)),
        scroll.viewport().size(),
    )
    for name in ("start_spin", "end_spin", "step_spin", "cuts_edit", "preview_button"):
        control = getattr(screen, name)
        control_rect = QRect(control.mapTo(window, QPoint(0, 0)), control.size())
        assert viewport_rect.contains(control_rect), f"{name} is clipped by the scroll viewport"

    ancestor = screen.run_button.parentWidget()
    while ancestor is not None and ancestor is not screen:
        assert not isinstance(ancestor, QScrollArea), (
            "Start import must not live inside the scroll area"
        )
        ancestor = ancestor.parentWidget()

    run_rect = QRect(
        screen.run_button.mapTo(window, QPoint(0, 0)),
        screen.run_button.size(),
    )
    assert window.rect().contains(run_rect), f"Start import is outside the window: {run_rect}"
    assert not screen.run_button.visibleRegion().isEmpty()


def test_crop_inputs_build_expected_config(tmp_path: Path) -> None:
    video = tmp_path / "clip.mkv"
    config = build_ingest_config(
        video,
        CropInputs(left_px=10, right_px=20, top_px=5, bottom_px=6, start_sec=1, cuts="3-4"),
    )

    assert config.crop.crop_box(100, 100) == (10, 5, 70, 89)
    assert config.cuts == ((3.0, 4.0),)
