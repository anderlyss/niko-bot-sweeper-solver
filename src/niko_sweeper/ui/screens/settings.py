"""Settings screen: local preferences, data paths, and saved crop profiles."""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy.exc import SQLAlchemyError

from niko_sweeper.storage import CropProfileRecord
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.preferences import UserPreferences
from niko_sweeper.ui.theme import Theme, apply_theme_to_app

CROP_COLUMNS = ("Name", "Crop", "Time window", "Source size")
BYTES_PER_KIB = 1024
BYTES_PER_MIB = 1024 * 1024

THEME_OPTIONS: tuple[tuple[str, Theme], ...] = (("Dark", Theme.DARK), ("Light", Theme.LIGHT))


def _format_size(size_bytes: int) -> str:
    if size_bytes < BYTES_PER_KIB:
        return f"{size_bytes} B"
    if size_bytes < BYTES_PER_MIB:
        return f"{size_bytes / BYTES_PER_KIB:.1f} KB"
    return f"{size_bytes / BYTES_PER_MIB:.1f} MB"


def _format_crop(profile: CropProfileRecord) -> str:
    return f"L{profile.left_px} R{profile.right_px} T{profile.top_px} B{profile.bottom_px}"


def _format_window(profile: CropProfileRecord) -> str:
    if profile.end_sec is None:
        return f"{profile.start_sec:.1f} s to end"
    return f"{profile.start_sec:.1f} to {profile.end_sec:.1f} s"


def _format_source(profile: CropProfileRecord) -> str:
    if profile.source_width is None or profile.source_height is None:
        return "—"
    return f"{profile.source_width}x{profile.source_height}"


def _as_theme(value: object) -> Theme:
    if isinstance(value, Theme):
        return value
    try:
        return Theme(str(value))
    except ValueError:
        return Theme.DARK


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


class SettingsScreen(QWidget):
    """Edit local preferences and inspect read-only data and crop-profile state."""

    preferencesSaved = Signal(object)

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Settings")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel(
            "Local preferences, the paths this app is using, and the saved crop profiles. "
            "The verified database is shown for reference and is never edited here."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)
        content_layout.addWidget(self._build_appearance_card())
        content_layout.addWidget(self._build_analysis_card())
        content_layout.addWidget(self._build_data_card())
        content_layout.addWidget(self._build_crop_card())
        content_layout.addStretch(1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        layout.addWidget(self._build_footer())

    @staticmethod
    def _card(title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)
        heading = QLabel(title)
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        return card, layout

    def _build_appearance_card(self) -> QWidget:
        card, layout = self._card("Appearance")
        hint = QLabel("The theme is previewed immediately and saved with Save preferences.")
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        self.theme_combo = QComboBox()
        for label, theme in THEME_OPTIONS:
            self.theme_combo.addItem(label, theme)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        form.addRow("Theme", self.theme_combo)
        layout.addLayout(form)
        return card

    def _build_analysis_card(self) -> QWidget:
        card, layout = self._card("Analysis defaults")
        hint = QLabel(
            "These values seed new analysis and review sessions. They do not change existing "
            "results already on screen."
        )
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        self.games_per_hour_spin = QSpinBox()
        self.games_per_hour_spin.setRange(1, 1000)
        self.games_per_hour_spin.setAccelerated(True)
        self.games_per_hour_spin.setKeyboardTracking(False)
        form.addRow("Games per hour", self.games_per_hour_spin)

        self.simulations_spin = QSpinBox()
        self.simulations_spin.setRange(10, 5000)
        self.simulations_spin.setAccelerated(True)
        self.simulations_spin.setKeyboardTracking(False)
        form.addRow("Simulations", self.simulations_spin)

        self.review_threshold_spin = QDoubleSpinBox()
        self.review_threshold_spin.setRange(0.0, 1.0)
        self.review_threshold_spin.setSingleStep(0.05)
        self.review_threshold_spin.setDecimals(2)
        self.review_threshold_spin.setKeyboardTracking(False)
        form.addRow("Review threshold", self.review_threshold_spin)
        layout.addLayout(form)

        threshold_hint = QLabel(
            "Rounds with confidence below this value are queued in Review. "
            "0.85 queues only the least certain rounds."
        )
        threshold_hint.setProperty("tone", "muted")
        threshold_hint.setWordWrap(True)
        layout.addWidget(threshold_hint)
        return card

    def _build_data_card(self) -> QWidget:
        card, layout = self._card("Data")
        form = QFormLayout()
        self.data_dir_label = self._read_only_value()
        self.db_path_label = self._read_only_value()
        self.db_status_label = self._read_only_value()
        self.game_count_label = self._read_only_value()
        form.addRow("Data directory", self.data_dir_label)
        form.addRow("Database", self.db_path_label)
        form.addRow("Database state", self.db_status_label)
        form.addRow("Games stored", self.game_count_label)
        layout.addLayout(form)

        note = QLabel(
            "Changing NIKO_DATA_DIR or NIKO_DATABASE_URL requires an application restart. "
            "The verified database is not edited or moved from this screen."
        )
        note.setProperty("tone", "muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        actions = QHBoxLayout()
        self.open_data_button = QPushButton("Open data folder")
        self.open_data_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_data_button.clicked.connect(self._open_data_folder)
        actions.addWidget(self.open_data_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        return card

    def _build_crop_card(self) -> QWidget:
        card, layout = self._card("Crop profiles")
        hint = QLabel("Read-only profiles saved in the database and used by ingest.")
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.crop_empty_label = QLabel("No saved crop profiles yet.")
        self.crop_empty_label.setProperty("tone", "muted")
        self.crop_empty_label.setWordWrap(True)
        layout.addWidget(self.crop_empty_label)

        self.crop_table = QTableWidget(0, len(CROP_COLUMNS))
        self.crop_table.setHorizontalHeaderLabels(list(CROP_COLUMNS))
        self.crop_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.crop_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.crop_table.setAlternatingRowColors(True)
        self.crop_table.verticalHeader().setVisible(False)
        header = self.crop_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.crop_table.setMinimumHeight(150)
        layout.addWidget(self.crop_table)

        actions = QHBoxLayout()
        actions.addStretch(1)
        self.crop_refresh_button = QPushButton("Refresh")
        self.crop_refresh_button.clicked.connect(self.refresh_crop_profiles)
        actions.addWidget(self.crop_refresh_button)
        layout.addLayout(actions)
        return card

    def _build_footer(self) -> QWidget:
        footer = QFrame()
        footer.setObjectName("Card")
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(10)

        self.status_label = QLabel("Preferences loaded.")
        self.status_label.setProperty("tone", "muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label, 1)

        self.reset_button = QPushButton("Reset to defaults")
        self.reset_button.clicked.connect(self.reset_to_defaults)
        layout.addWidget(self.reset_button)

        self.save_button = QPushButton("Save preferences")
        self.save_button.setObjectName("PrimaryButton")
        self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_button.clicked.connect(self.save_preferences)
        layout.addWidget(self.save_button)
        return footer

    @staticmethod
    def _read_only_value() -> QLabel:
        label = QLabel("—")
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setWordWrap(True)
        return label

    def refresh(self) -> None:
        """Reload preferences, data metadata, and crop profiles from local state."""
        self._load_preferences()
        self.refresh_data()
        self.refresh_crop_profiles()

    def _load_preferences(self) -> None:
        preferences = self.context.preferences
        self._apply_to_fields(preferences)
        _set_tone(self.status_label, "Preferences loaded.", "muted")

    def _apply_to_fields(self, preferences: UserPreferences) -> None:
        previous = self.theme_combo.blockSignals(True)
        try:
            self.theme_combo.setCurrentIndex(self._theme_index(preferences.theme))
            self.games_per_hour_spin.setValue(preferences.games_per_hour)
            self.simulations_spin.setValue(preferences.simulations)
            self.review_threshold_spin.setValue(preferences.review_threshold)
        finally:
            self.theme_combo.blockSignals(previous)

    def _theme_index(self, theme: Theme) -> int:
        for index in range(self.theme_combo.count()):
            if _as_theme(self.theme_combo.itemData(index)) is theme:
                return index
        return 0

    def current_preferences(self) -> UserPreferences:
        """Build a validated preferences object from the current widget values."""
        return UserPreferences(
            theme=_as_theme(self.theme_combo.currentData()),
            games_per_hour=self.games_per_hour_spin.value(),
            simulations=self.simulations_spin.value(),
            review_threshold=self.review_threshold_spin.value(),
        )

    def save_preferences(self) -> None:
        """Persist the current fields and apply the selected theme immediately."""
        try:
            preferences = self.current_preferences()
            path = self.context.save_preferences(preferences)
        except (OSError, ValueError) as exc:
            _set_tone(self.status_label, f"Could not save preferences: {exc}", "error")
            return

        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme_to_app(app, preferences.theme)
        self.preferencesSaved.emit(preferences)
        _set_tone(
            self.status_label,
            (
                f"Saved {path.name}. Theme applied live; analysis defaults updated; "
                "review threshold applies on refresh."
            ),
            "success",
        )

    def reset_to_defaults(self) -> None:
        """Restore defaults in the widgets without writing until Save is pressed."""
        self._apply_to_fields(UserPreferences())
        _set_tone(self.status_label, "Defaults restored. Save preferences to persist.", "warning")

    def _on_theme_changed(self) -> None:
        theme = _as_theme(self.theme_combo.currentData())
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme_to_app(app, theme)
        _set_tone(self.status_label, "Theme preview applied. Save preferences to keep it.", "muted")

    def refresh_data(self) -> None:
        """Refresh read-only data paths and database statistics."""
        self.data_dir_label.setText(str(self.context.data_dir))
        database_path = self.context.database_path
        if database_path is None:
            self.db_path_label.setText("In-memory database")
            self.db_status_label.setText("Not a SQLite file")
            self.game_count_label.setText("—")
            return

        self.db_path_label.setText(str(database_path))
        if not database_path.exists():
            self.db_status_label.setText("Not created yet")
            self.game_count_label.setText("—")
            return

        self.db_status_label.setText(f"Exists · {_format_size(database_path.stat().st_size)}")
        self.game_count_label.setText(self._game_count())

    def _game_count(self) -> str:
        try:
            with self.context.repository() as repository:
                return str(len(repository.list_games()))
        except SQLAlchemyError:
            return "unavailable"

    def refresh_crop_profiles(self) -> None:
        """Reload the read-only crop-profile table from the database when available."""
        profiles = self._load_crop_profiles()
        self.crop_table.setRowCount(0)
        if not profiles:
            self.crop_table.setVisible(False)
            self.crop_empty_label.setVisible(True)
            return

        self.crop_empty_label.setVisible(False)
        self.crop_table.setVisible(True)
        for row, profile in enumerate(profiles):
            self.crop_table.insertRow(row)
            values = (
                profile.name,
                _format_crop(profile),
                _format_window(profile),
                _format_source(profile),
            )
            for column, value in enumerate(values):
                self.crop_table.setItem(row, column, QTableWidgetItem(value))

    def _load_crop_profiles(self) -> list[CropProfileRecord]:
        database_path = self.context.database_path
        if database_path is None or not database_path.exists():
            return []
        try:
            with self.context.repository() as repository:
                return repository.list_crop_profiles()
        except SQLAlchemyError:
            return []

    def _open_data_folder(self) -> None:
        opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.context.data_dir)))
        if opened:
            _set_tone(self.status_label, "Opened the data folder.", "muted")
        else:
            _set_tone(
                self.status_label,
                "Could not open the data folder; path shown above.",
                "warning",
            )


__all__ = ["SettingsScreen"]
