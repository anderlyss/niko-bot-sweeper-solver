"""Import screen: choose a recording, preview the crop, and run ingest."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QImage, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy.exc import SQLAlchemyError

from niko_sweeper.ingest.config import IngestConfig
from niko_sweeper.storage import IngestJobRecord
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.services import (
    CropInputs,
    IngestOutcome,
    IngestRunRequest,
    IngestService,
    PreviewResult,
    PreviewService,
    build_ingest_config,
)
from niko_sweeper.ui.workers import IngestWorker

VIDEO_FILTER = "Videos (*.mp4 *.mkv *.mov *.webm *.avi);;All files (*)"
TABLE_COLUMNS = ("ID", "Status", "Video", "Profile", "Games", "Started")
COLUMN_ID = 0
COLUMN_VIDEO = 2
COLUMN_GAMES = 4
CROP_MAX = 100_000
TIME_MAX = 1_000_000.0
HISTORY_MIN_HEIGHT = 90
HISTORY_TABLE_MAX_HEIGHT = 160
HISTORY_EMPTY_MAX_HEIGHT = 96
HISTORY_FULL_MAX_HEIGHT = 240
PROGRESS_BUSY = 0
PROGRESS_DONE = 1
RGB_NDIM = 3
RGB_CHANNELS = 3
INT_ALIGNMENT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


class _ImagePreview(QLabel):
    """A label that keeps a preview image scaled to its own size without distortion."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Preview appears here", parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(360, 220)
        self.setWordWrap(True)
        self.setProperty("tone", "muted")
        self._source: QPixmap | None = None

    @property
    def source_pixmap(self) -> QPixmap | None:
        """Return the unscaled preview image, if any."""
        return self._source

    def set_image(self, pixmap: QPixmap) -> None:
        """Show ``pixmap``, scaled to the current label size."""
        self._source = pixmap
        self.setProperty("tone", "muted")
        self._rescale()

    def clear_image(self) -> None:
        """Remove the current image and show the placeholder text."""
        self._source = None
        self.clear()
        self.setText("Preview appears here")

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source is None or self._source.isNull():
            return
        target = self.size()
        scaled = self._source.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


def _to_pixmap(image: np.ndarray) -> QPixmap:
    if image.ndim != RGB_NDIM or image.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an RGB preview image, got shape {image.shape}")
    contiguous = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = contiguous.shape[:2]
    qimage = QImage(
        contiguous.data,
        width,
        height,
        int(contiguous.strides[0]),
        QImage.Format.Format_RGB888,
    )
    return QPixmap.fromImage(qimage.copy())


def _int_spin() -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(0, CROP_MAX)
    spin.setAccelerated(True)
    spin.setKeyboardTracking(False)
    return spin


def _time_spin(*, minimum: float = 0.0, special: str | None = None) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(minimum, TIME_MAX)
    spin.setDecimals(2)
    spin.setSingleStep(1.0)
    spin.setAccelerated(True)
    spin.setKeyboardTracking(False)
    spin.setSuffix(" s")
    if special is not None:
        spin.setSpecialValueText(special)
    return spin


def _form() -> QFormLayout:
    form = QFormLayout()
    form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(8)
    return form


def _card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    return frame, layout


class ImportScreen(QWidget):
    """Form for video, crop, and output choices plus preview, ingest, and job history."""

    def __init__(
        self,
        context: AppContext,
        *,
        preview_service: PreviewService | None = None,
        ingest_service: IngestService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self._preview_service = preview_service if preview_service is not None else PreviewService()
        self._ingest_service = ingest_service if ingest_service is not None else IngestService()
        self._pool = QThreadPool.globalInstance()
        self._worker: IngestWorker | None = None
        self._cancel_event: Event | None = None
        self.preview_result: PreviewResult | None = None
        self._build_ui()
        self.refresh_job_history()

    @property
    def busy(self) -> bool:
        """Return whether an ingest worker is currently active."""
        return self._worker is not None

    @property
    def preview_pixmap(self) -> QPixmap | None:
        """Return the currently displayed preview image."""
        return self._preview_image.source_pixmap

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 26, 30, 24)
        layout.setSpacing(14)

        title = QLabel("Import a recording")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel(
            "Choose a video, match the crop to the board, and turn finished rounds into games."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_form_panel())
        splitter.addWidget(self._build_preview_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([480, 600])
        layout.addWidget(splitter, 4)
        layout.addWidget(self._build_history_panel(), 1)

    def _build_form_panel(self) -> QWidget:
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 12, 0)
        panel_layout.setSpacing(12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        content = QWidget()
        form_layout = QVBoxLayout(content)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(6)
        form_layout.addWidget(self._build_source_group())
        form_layout.addWidget(self._build_timing_group())
        form_layout.addStretch(1)
        scroll.setWidget(content)

        output = self._build_output_group()
        output.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        panel_layout.addWidget(scroll, 1)
        panel_layout.addWidget(output, 0)
        return panel

    def _build_source_group(self) -> QWidget:
        group = QFrame()
        group.setObjectName("Card")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        heading = QLabel("Video and crop")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        form = _form()
        form.setVerticalSpacing(4)
        self.video_path_edit = QLineEdit()
        self.video_path_edit.setPlaceholderText("Choose a recorded video…")
        self.video_browse_button = QPushButton("Browse…")
        self.video_browse_button.clicked.connect(self._choose_video)
        form.addRow("Video", self._with_button(self.video_path_edit, self.video_browse_button))

        self.left_spin = _int_spin()
        self.right_spin = _int_spin()
        self.top_spin = _int_spin()
        self.bottom_spin = _int_spin()
        margins = QWidget()
        margins.setToolTip("Margins are removed from each side before detection.")
        margin_grid = QGridLayout(margins)
        margin_grid.setContentsMargins(0, 0, 0, 0)
        margin_grid.setHorizontalSpacing(8)
        margin_grid.setVerticalSpacing(4)
        for index, (label_text, spin) in enumerate(
            (
                ("Left", self.left_spin),
                ("Right", self.right_spin),
                ("Top", self.top_spin),
                ("Bottom", self.bottom_spin),
            )
        ):
            spin.setSuffix(" px")
            margin_grid.addWidget(QLabel(label_text), index // 2, (index % 2) * 2)
            margin_grid.addWidget(spin, index // 2, (index % 2) * 2 + 1)
        form.addRow("Margins", margins)
        layout.addLayout(form)
        return group

    def _build_timing_group(self) -> QWidget:
        group = QFrame()
        group.setObjectName("Card")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        heading = QLabel("Time range")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        form = QGridLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)

        self.start_spin = _time_spin()
        self.end_spin = _time_spin(special="Whole video")
        self.step_spin = _time_spin(minimum=0.05)
        self.step_spin.setValue(1.0)
        self.cuts_edit = QLineEdit()
        self.cuts_edit.setPlaceholderText("Optional, e.g. 38-39, 55-60")
        self.cuts_edit.setToolTip("Comma-separated START-END seconds to ignore.")
        form.addWidget(QLabel("Start"), 0, 0)
        form.addWidget(self.start_spin, 0, 1)
        form.addWidget(QLabel("End"), 0, 2)
        form.addWidget(self.end_spin, 0, 3)
        form.addWidget(QLabel("Step"), 1, 0)
        form.addWidget(self.step_spin, 1, 1)
        form.addWidget(QLabel("Cuts"), 1, 2)
        form.addWidget(self.cuts_edit, 1, 3)

        self.preview_time_spin = _time_spin()
        self.preview_button = QPushButton("Preview frame")
        self.preview_button.clicked.connect(self.preview_frame)
        form.addWidget(QLabel("Preview"), 2, 0)
        form.addWidget(
            self._with_button(self.preview_time_spin, self.preview_button),
            2,
            1,
            1,
            3,
        )
        layout.addLayout(form)
        return group

    def _build_output_group(self) -> QWidget:
        group = QFrame()
        group.setObjectName("Card")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        heading = QLabel("Output")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        form = _form()
        self.jsonl_path_edit = QLineEdit(str(self.context.data_dir / "games.jsonl"))
        self.jsonl_browse_button = QPushButton("Browse…")
        self.jsonl_browse_button.clicked.connect(self._choose_jsonl)
        form.addRow("Games file", self._with_button(self.jsonl_path_edit, self.jsonl_browse_button))

        default_db = self.context.database_path
        self.db_path_edit = QLineEdit(str(default_db) if default_db is not None else "")
        self.db_path_edit.setPlaceholderText("No file database configured")
        self.db_browse_button = QPushButton("Browse…")
        self.db_browse_button.clicked.connect(self._choose_db)
        form.addRow("Database", self._with_button(self.db_path_edit, self.db_browse_button))

        self.save_db_checkbox = QCheckBox("Save games to SQLite")
        self.save_db_checkbox.setChecked(bool(self.db_path_edit.text().strip()))
        self.save_db_checkbox.setEnabled(bool(self.db_path_edit.text().strip()))
        form.addRow("", self.save_db_checkbox)
        layout.addLayout(form)
        self.db_path_edit.textChanged.connect(self._sync_db_controls)

        actions = QHBoxLayout()
        self.run_button = QPushButton("Start import")
        self.run_button.setObjectName("PrimaryButton")
        self.run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_button.clicked.connect(self.start_ingest)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_ingest)
        actions.addWidget(self.run_button)
        actions.addWidget(self.cancel_button)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(PROGRESS_BUSY, PROGRESS_DONE)
        self.progress_bar.setValue(PROGRESS_BUSY)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Choose a video to get started.")
        self.status_label.setObjectName("StatusLabel")
        self.status_label.setWordWrap(True)
        self._set_status("Choose a video to get started.", "muted")
        layout.addWidget(self.status_label)
        return group

    def _build_preview_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        preview_card, preview_layout = _card()
        heading = QLabel("Preview")
        heading.setObjectName("SectionTitle")
        preview_layout.addWidget(heading)
        hint = QLabel("Uses the crop, cuts, and time above. No numbers are read here.")
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        preview_layout.addWidget(hint)
        self._preview_image = _ImagePreview()
        preview_layout.addWidget(self._preview_image, 1)
        self.preview_status_label = QLabel("No preview yet.")
        self.preview_status_label.setWordWrap(True)
        self.preview_status_label.setProperty("tone", "muted")
        preview_layout.addWidget(self.preview_status_label)
        layout.addWidget(preview_card, 1)

        log_card, log_layout = _card()
        log_heading = QLabel("Activity")
        log_heading.setObjectName("SectionTitle")
        log_layout.addWidget(log_heading)
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setPlaceholderText("Preview and import messages appear here.")
        log_layout.addWidget(self.log_view, 1)
        layout.addWidget(log_card, 1)
        return panel

    def _build_history_panel(self) -> QWidget:
        card, layout = _card()
        self._history_card = card
        heading_row = QHBoxLayout()
        heading = QLabel("Recent imports")
        heading.setObjectName("SectionTitle")
        heading_row.addWidget(heading)
        heading_row.addStretch(1)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh_job_history)
        heading_row.addWidget(self.refresh_button)
        layout.addLayout(heading_row)

        self.jobs_hint = QLabel("Imports saved to the database are listed here.")
        self.jobs_hint.setProperty("tone", "muted")
        self.jobs_hint.setWordWrap(True)
        layout.addWidget(self.jobs_hint)

        self.job_table = QTableWidget(0, len(TABLE_COLUMNS))
        self.job_table.setHorizontalHeaderLabels(list(TABLE_COLUMNS))
        self.job_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.job_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.job_table.setAlternatingRowColors(True)
        self.job_table.verticalHeader().setVisible(False)
        self.job_table.horizontalHeader().setStretchLastSection(True)
        self.job_table.setMinimumHeight(HISTORY_MIN_HEIGHT)
        self.job_table.setMaximumHeight(HISTORY_TABLE_MAX_HEIGHT)
        layout.addWidget(self.job_table)
        return card

    @staticmethod
    def _with_button(field: QWidget, button: QPushButton) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return row

    def _choose_video(self) -> None:
        start = self._start_directory(self.video_path_edit.text())
        path, _ = QFileDialog.getOpenFileName(self, "Choose a recording", str(start), VIDEO_FILTER)
        if path:
            self.video_path_edit.setText(path)

    def _choose_jsonl(self) -> None:
        start = self._start_directory(self.jsonl_path_edit.text())
        path, _ = QFileDialog.getSaveFileName(
            self, "Save games as JSONL", str(start), "JSONL (*.jsonl)"
        )
        if path:
            self.jsonl_path_edit.setText(path)

    def _choose_db(self) -> None:
        start = self._start_directory(self.db_path_edit.text())
        path, _ = QFileDialog.getSaveFileName(
            self, "Save games to SQLite", str(start), "SQLite (*.db)"
        )
        if path:
            self.db_path_edit.setText(path)

    def _start_directory(self, raw: str) -> Path:
        path = Path(raw).expanduser() if raw.strip() else self.context.data_dir
        if path.suffix:
            path = path.parent
        return path if path.exists() else self.context.data_dir

    def _sync_db_controls(self, _text: str = "") -> None:
        has_path = bool(self.db_path_edit.text().strip())
        self.save_db_checkbox.setEnabled(has_path)
        if not has_path:
            self.save_db_checkbox.setChecked(False)

    def _collect_crop(self) -> CropInputs:
        end_value = self.end_spin.value()
        return CropInputs(
            left_px=self.left_spin.value(),
            right_px=self.right_spin.value(),
            top_px=self.top_spin.value(),
            bottom_px=self.bottom_spin.value(),
            start_sec=self.start_spin.value(),
            end_sec=None if end_value <= 0 else end_value,
            cuts=self.cuts_edit.text(),
            step_sec=self.step_spin.value(),
        )

    def build_config(self) -> IngestConfig:
        """Build and validate a config from the current form values.

        Returns:
            The validated ingest configuration.

        Raises:
            ValueError: If a field is missing or inconsistent, or the video is not a file.
        """
        raw_video = self.video_path_edit.text().strip()
        video_path = Path(raw_video).expanduser() if raw_video else None
        config = build_ingest_config(video_path, self._collect_crop())
        if not config.video_path.is_file():
            raise ValueError("Choose an existing video file.")
        return config

    def _build_request(self, config: IngestConfig) -> IngestRunRequest:
        raw_jsonl = self.jsonl_path_edit.text().strip()
        if not raw_jsonl:
            raise ValueError("Choose where the JSONL games file should be written.")
        raw_db = self.db_path_edit.text().strip()
        save_db = self.save_db_checkbox.isChecked()
        if save_db and not raw_db:
            raise ValueError("Choose a database file or turn off SQLite saving.")
        return IngestRunRequest(
            config=config,
            jsonl_path=Path(raw_jsonl).expanduser(),
            db_path=Path(raw_db).expanduser() if save_db else None,
        )

    def preview_frame(self) -> None:
        """Render the selected frame and report detection results inline."""
        try:
            config = self.build_config()
        except (OSError, RuntimeError, ValueError) as exc:
            self._fail(str(exc))
            return
        time_sec = self.preview_time_spin.value()
        try:
            preview = self._preview_service.preview(config, time_sec)
        except (OSError, RuntimeError, ValueError) as exc:
            self._fail(str(exc))
            return

        self.preview_result = preview
        self._preview_image.set_image(_to_pixmap(preview.image))
        tone = "success" if preview.board_count else "warning"
        self._set_tone(self.preview_status_label, preview.summary, tone)
        self._append_log(f"Preview: {preview.summary}")
        for warning in preview.warnings:
            self._append_log(f"Preview warning: {warning}")

    def start_ingest(self) -> None:
        """Validate the form and start a background ingest job."""
        if self._worker is not None:
            return
        try:
            config = self.build_config()
            request = self._build_request(config)
        except (OSError, RuntimeError, ValueError) as exc:
            self._fail(str(exc))
            return

        self._cancel_event = Event()
        worker = IngestWorker(self._ingest_service, request, cancel_event=self._cancel_event)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        worker.signals.cancelled.connect(self._on_cancelled)
        self._worker = worker

        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress_bar.setRange(PROGRESS_BUSY, PROGRESS_BUSY)
        self._set_status(
            "Importing in the background. You can cancel after the current frame.",
            "muted",
        )
        self._append_log(f"Started import for {config.video_path}.")
        self._pool.start(worker)

    def cancel_ingest(self) -> None:
        """Request cooperative cancellation of the running job."""
        if self._worker is None:
            return
        self.cancel_button.setEnabled(False)
        self._worker.cancel()
        self._set_status("Stopping after the current frame…", "warning")

    def _on_progress(self, frames_seen: int) -> None:
        self._set_status(f"Scanned {frames_seen} frames…", "muted")

    def _on_cancelled(self) -> None:
        self._set_status("Stopping after the current frame…", "warning")

    def _on_finished(self, payload: object) -> None:
        if not isinstance(payload, IngestOutcome):
            self._on_failed(f"Unexpected import result: {type(payload).__name__}")
            return
        outcome = payload
        self._reset_controls()
        stats = outcome.result.stats()
        self.progress_bar.setRange(PROGRESS_BUSY, PROGRESS_DONE)
        self.progress_bar.setValue(PROGRESS_DONE)

        lines = [
            f"Frames scanned: {stats.frames_seen}",
            f"Boards found: {stats.boards_found}",
            f"Games saved: {stats.games}",
            f"Duplicates: {stats.duplicates}",
            f"Boards skipped: {stats.rejected}",
        ]
        for line in lines:
            self._append_log(line)
        for reason, count in sorted(stats.rejected_by_reason.items()):
            self._append_log(f"Skipped ({reason}): {count}")
        for warning in outcome.result.warnings:
            self._append_log(f"Warning: {warning}")
        for warning in outcome.warnings:
            self._append_log(f"Warning: {warning}")

        if outcome.persist_error is not None:
            self._set_status(outcome.persist_error, "error")
        elif outcome.cancelled:
            self._set_status(
                f"Stopped early. Saved {stats.games} games from {stats.frames_seen} frames.",
                "warning",
            )
        elif stats.rejected:
            self._set_status(
                f"Imported {stats.games} games from {stats.frames_seen} frames; "
                f"{stats.rejected} boards were skipped.",
                "warning",
            )
        else:
            self._set_status(
                f"Imported {stats.games} games from {stats.frames_seen} frames in "
                f"{outcome.elapsed_sec:.1f} s.",
                "success",
            )
        self._append_log(f"Games file: {outcome.jsonl_path}")
        if outcome.persisted is not None:
            state = "skipped, already completed" if outcome.persisted.skipped else "completed"
            self._append_log(
                f"Database job {outcome.persisted.job.id} {state}; "
                f"{outcome.persisted.games_added} games added."
            )
        self.refresh_job_history()

    def _on_failed(self, message: str) -> None:
        self._reset_controls()
        self.progress_bar.setRange(PROGRESS_BUSY, PROGRESS_DONE)
        self.progress_bar.setValue(PROGRESS_BUSY)
        self._fail(message)

    def _reset_controls(self) -> None:
        worker = self._worker
        self._worker = None
        self._cancel_event = None
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if worker is not None:
            worker.dispose()

    def _fail(self, message: str) -> None:
        self._set_status(message, "error")
        self._append_log(f"Error: {message}")

    def _set_status(self, text: str, tone: str) -> None:
        self._set_tone(self.status_label, text, tone)

    @staticmethod
    def _set_tone(label: QLabel, text: str, tone: str) -> None:
        label.setText(text)
        label.setProperty("tone", tone)
        style = label.style()
        style.unpolish(label)
        style.polish(label)
        label.update()

    def _append_log(self, message: str) -> None:
        stamp = datetime.now(UTC).astimezone().strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {message}")

    def refresh_job_history(self) -> None:
        """Reload recent ingest jobs, tolerating a missing or unreadable database."""
        db_path = self.context.database_path
        if db_path is not None and not db_path.exists():
            self._clear_jobs("No imports yet. Start an import to create the database.")
            return
        try:
            with self.context.repository() as repository:
                jobs = repository.list_ingest_jobs()
                videos = {video.sha256: video.path for video in repository.list_videos()}
                profiles = {profile.id: profile.name for profile in repository.list_crop_profiles()}
        except (OSError, ValueError, SQLAlchemyError) as exc:
            self._clear_jobs(f"Job history is unavailable: {exc}")
            return

        self._populate_jobs(jobs, videos, profiles)
        self._set_history_state(has_jobs=bool(jobs))
        if jobs:
            self._set_tone(self.jobs_hint, f"{len(jobs)} imports recorded.", "muted")
        else:
            self._set_tone(self.jobs_hint, "No imports yet.", "muted")

    def _clear_jobs(self, message: str) -> None:
        self.job_table.setRowCount(0)
        self._set_history_state(has_jobs=False)
        self._set_tone(self.jobs_hint, message, "muted")

    def _set_history_state(self, *, has_jobs: bool) -> None:
        self.job_table.setVisible(has_jobs)
        self._history_card.setMaximumHeight(
            HISTORY_FULL_MAX_HEIGHT if has_jobs else HISTORY_EMPTY_MAX_HEIGHT
        )

    def _populate_jobs(
        self,
        jobs: list[IngestJobRecord],
        videos: dict[str, str],
        profiles: dict[int, str],
    ) -> None:
        self.job_table.setRowCount(0)
        for job in reversed(jobs):
            row = self.job_table.rowCount()
            self.job_table.insertRow(row)
            video_path = videos.get(job.video_sha256, job.video_sha256)
            values = (
                str(job.id),
                job.status,
                Path(video_path).name,
                profiles.get(job.profile_id, f"#{job.profile_id}"),
                str(job.counters.get("games", 0)),
                self._format_time(job),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column in (COLUMN_ID, COLUMN_GAMES):
                    item.setTextAlignment(INT_ALIGNMENT)
                if column == COLUMN_VIDEO:
                    item.setToolTip(video_path)
                self.job_table.setItem(row, column, item)

    @staticmethod
    def _format_time(job: IngestJobRecord) -> str:
        moment = job.started_at or job.created_at
        return moment.astimezone().strftime("%Y-%m-%d %H:%M")
