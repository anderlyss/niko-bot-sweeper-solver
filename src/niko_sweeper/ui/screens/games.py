"""Games screen: browse, filter, inspect, and export imported rounds."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy.exc import SQLAlchemyError

from niko_sweeper.analytics.features import GameFeatures
from niko_sweeper.domain.enums import GameOutcome
from niko_sweeper.domain.game import Game
from niko_sweeper.storage import CorrectionRecord, RecordNotFoundError
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.game_services import (
    derive_end_reason,
    export_games_jsonl,
    filter_games,
)
from niko_sweeper.ui.widgets.board_editor import BoardEditor

GAME_COLUMNS = (
    "Player",
    "Bet",
    "Payout",
    "Net",
    "Outcome",
    "End",
    "Confidence",
    "Created",
)
CORRECTION_COLUMNS = ("Field", "From", "To", "When")
OUTCOME_FILTERS: tuple[tuple[str, GameOutcome | None], ...] = (
    ("All outcomes", None),
    ("Win", GameOutcome.WIN),
    ("Loss", GameOutcome.LOSS),
    ("Unknown", GameOutcome.UNKNOWN),
)
COLUMN_PLAYER = 0
JSONL_FILTER = "JSONL (*.jsonl);;All files (*)"


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


def _format_money(value: object | None) -> str:
    return "unknown" if value is None else format(value, "f")


def _format_outcome(outcome: GameOutcome) -> str:
    return outcome.value.capitalize()


def _as_outcome(value: object) -> GameOutcome | None:
    if isinstance(value, GameOutcome):
        return value
    if isinstance(value, str):
        try:
            return GameOutcome(value)
        except ValueError:
            return None
    return None


class GamesScreen(QWidget):
    """Table of every round with filters, a read-only detail panel, and JSONL export."""

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self._games: list[Game] = []
        self._filtered: list[Game] = []
        self._games_by_id: dict[UUID, Game] = {}
        self._current: Game | None = None
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Games")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel(
            "Every imported round, with exact bet and payout values. Select a row to see its "
            "board, source, and correction history."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        layout.addLayout(self._build_filters())
        layout.addWidget(self._build_content(), 1)

    def _build_filters(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.player_filter = QLineEdit()
        self.player_filter.setPlaceholderText("Player contains…")
        self.player_filter.setMaximumWidth(220)
        self.player_filter.textChanged.connect(self.apply_filters)
        row.addWidget(self.player_filter)

        self.outcome_filter = QComboBox()
        for label, outcome in OUTCOME_FILTERS:
            self.outcome_filter.addItem(label, outcome)
        self.outcome_filter.currentIndexChanged.connect(self.apply_filters)
        row.addWidget(self.outcome_filter)

        self.min_confidence_spin = QDoubleSpinBox()
        self.min_confidence_spin.setRange(0.0, 1.0)
        self.min_confidence_spin.setDecimals(2)
        self.min_confidence_spin.setSingleStep(0.05)
        self.min_confidence_spin.setPrefix("Min confidence ")
        self.min_confidence_spin.setValue(0.0)
        self.min_confidence_spin.valueChanged.connect(self.apply_filters)
        row.addWidget(self.min_confidence_spin)

        row.addStretch(1)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        row.addWidget(self.refresh_button)
        self.export_button = QPushButton("Export JSONL")
        self.export_button.setObjectName("PrimaryButton")
        self.export_button.clicked.connect(self._choose_export)
        row.addWidget(self.export_button)
        return row

    def _build_content(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._build_table_card())

        detail_scroll = QScrollArea()
        detail_scroll.setWidgetResizable(True)
        detail_scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(self._build_detail())
        content_layout.addStretch(1)
        detail_scroll.setWidget(content)
        splitter.addWidget(detail_scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 400])
        return splitter

    def _build_table_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        self.table_hint = QLabel("No games yet. Import a recording first.")
        self.table_hint.setProperty("tone", "muted")
        self.table_hint.setWordWrap(True)
        layout.addWidget(self.table_hint)

        self.table = QTableWidget(0, len(GAME_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(GAME_COLUMNS))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(GAME_COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_table_selection)
        layout.addWidget(self.table, 1)

        self.export_status = QLabel("JSONL export writes one game per line.")
        self.export_status.setProperty("tone", "muted")
        self.export_status.setWordWrap(True)
        layout.addWidget(self.export_status)
        return card

    def _build_detail(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        heading = QLabel("Round detail")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        body = QHBoxLayout()
        body.setSpacing(16)
        self.detail_board = BoardEditor(read_only=True)
        body.addWidget(self.detail_board, 0, Qt.AlignmentFlag.AlignTop)
        body.addWidget(self._build_info_panel(), 1)
        layout.addLayout(body)
        return card

    def _build_info_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        form = QFormLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(4)
        self.player_label = QLabel("—")
        self.bet_label = QLabel("—")
        self.payout_label = QLabel("—")
        self.net_label = QLabel("—")
        self.mine_label = QLabel("—")
        self.end_label = QLabel("—")
        self.features_label = QLabel("—")
        self.features_label.setWordWrap(True)
        self.source_label = QLabel("—")
        self.source_label.setWordWrap(True)
        self.frame_label = QLabel("—")
        self.crop_label = QLabel("—")
        self.confidence_label = QLabel("—")
        self.reviewed_label = QLabel("—")
        self.notes_label = QLabel("—")
        self.notes_label.setWordWrap(True)
        form.addRow("Player", self.player_label)
        form.addRow("Bet", self.bet_label)
        form.addRow("Payout", self.payout_label)
        form.addRow("Net", self.net_label)
        form.addRow("Mines", self.mine_label)
        form.addRow("End reason", self.end_label)
        form.addRow("Features", self.features_label)
        form.addRow("Source", self.source_label)
        form.addRow("Frame time", self.frame_label)
        form.addRow("Crop profile", self.crop_label)
        form.addRow("Confidence", self.confidence_label)
        form.addRow("Reviewed", self.reviewed_label)
        form.addRow("Notes", self.notes_label)
        layout.addLayout(form)
        layout.addWidget(self._build_corrections_panel())
        return panel

    def _build_corrections_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        heading = QLabel("Corrections")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        self.corrections_hint = QLabel("No corrections yet.")
        self.corrections_hint.setProperty("tone", "muted")
        self.corrections_hint.setWordWrap(True)
        layout.addWidget(self.corrections_hint)
        self.corrections_table = QTableWidget(0, len(CORRECTION_COLUMNS))
        self.corrections_table.setHorizontalHeaderLabels(list(CORRECTION_COLUMNS))
        self.corrections_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.corrections_table.verticalHeader().setVisible(False)
        self.corrections_table.horizontalHeader().setStretchLastSection(True)
        self.corrections_table.setMaximumHeight(130)
        self.corrections_table.setVisible(False)
        layout.addWidget(self.corrections_table)
        return panel

    def refresh(self, *, select_id: UUID | None = None) -> None:
        """Reload games from storage and reapply the active filters."""
        preferred = (
            select_id
            if select_id is not None
            else (self._current.id if self._current is not None else None)
        )
        self._load_games()
        self.apply_filters(select_id=preferred)

    def _load_games(self) -> None:
        database_path = self.context.database_path
        if database_path is not None and not database_path.exists():
            self._games = []
            self._games_by_id = {}
            return
        try:
            with self.context.repository() as repository:
                self._games = repository.list_games(descending=True)
        except (OSError, ValueError, SQLAlchemyError) as exc:
            self._games = []
            _set_tone(self.table_hint, f"Games are unavailable: {exc}", "error")
        self._games_by_id = {game.id: game for game in self._games}

    def apply_filters(self, *_args: object, select_id: UUID | None = None) -> None:
        """Apply the toolbar filters and rebuild the table."""
        preferred = (
            select_id
            if select_id is not None
            else (self._current.id if self._current is not None else None)
        )
        outcome = _as_outcome(self.outcome_filter.currentData())
        min_confidence = self.min_confidence_spin.value()
        self._filtered = filter_games(
            self._games,
            player=self.player_filter.text(),
            outcome=outcome,
            min_confidence=min_confidence if min_confidence > 0 else None,
        )
        self._populate_table(preferred)

    def _populate_table(self, preferred: UUID | None) -> None:
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(0)
            for game in self._filtered:
                row = self.table.rowCount()
                self.table.insertRow(row)
                values = (
                    game.player or "unknown",
                    _format_money(game.bet),
                    _format_money(game.payout),
                    _format_money(game.net),
                    _format_outcome(game.outcome),
                    derive_end_reason(game.board, game.outcome),
                    f"{game.confidence:.0%}",
                    game.created_at.astimezone().strftime("%Y-%m-%d %H:%M"),
                )
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if column == COLUMN_PLAYER:
                        item.setData(Qt.ItemDataRole.UserRole, str(game.id))
                    self.table.setItem(row, column, item)
        finally:
            self.table.blockSignals(False)

        has_rows = bool(self._filtered)
        self.table.setVisible(has_rows)
        if not has_rows:
            if not self._games:
                _set_tone(self.table_hint, "No games yet. Import a recording first.", "muted")
            else:
                _set_tone(self.table_hint, "No games match these filters.", "muted")
            self._clear_detail()
            return
        _set_tone(
            self.table_hint, f"{len(self._filtered)} of {len(self._games)} games shown.", "muted"
        )
        target_row = self._row_for(preferred)
        if target_row is None:
            target_row = 0
        self.table.selectRow(target_row)
        self._on_table_selection()

    def _row_for(self, game_id: UUID | None) -> int | None:
        if game_id is None:
            return None
        for row in range(self.table.rowCount()):
            item = self.table.item(row, COLUMN_PLAYER)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == str(game_id):
                return row
        return None

    def _on_table_selection(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.table.item(rows[0].row(), COLUMN_PLAYER)
        if item is None:
            return
        game = self._games_by_id.get(UUID(str(item.data(Qt.ItemDataRole.UserRole))))
        if game is not None and (self._current is None or game.id != self._current.id):
            self._set_game(game)

    def select_game(self, game_id: UUID) -> None:
        """Select a visible game by id; ignore ids hidden by the filters."""
        row = self._row_for(game_id)
        if row is not None:
            self.table.selectRow(row)
            self._on_table_selection()

    def _set_game(self, game: Game) -> None:
        self._current = game
        self.detail_board.set_board(game.board)
        self.player_label.setText(game.player or "unknown")
        self.bet_label.setText(_format_money(game.bet))
        self.payout_label.setText(_format_money(game.payout))
        self.net_label.setText(_format_money(game.net))
        self.mine_label.setText("unknown" if game.mine_count is None else str(game.mine_count))
        self.end_label.setText(derive_end_reason(game.board, game.outcome))
        self.features_label.setText(self._feature_text(game))
        source = game.provenance.source_path
        self.source_label.setText(source or "not recorded")
        self.source_label.setToolTip(source or "")
        frame_time = game.provenance.frame_time_sec
        self.frame_label.setText("not recorded" if frame_time is None else f"{frame_time:.2f} s")
        profile_id = game.provenance.crop_profile_id
        self.crop_label.setText("not recorded" if profile_id is None else f"#{profile_id}")
        self.confidence_label.setText(f"{game.confidence:.0%}")
        self.reviewed_label.setText("yes" if game.provenance.reviewed_by_user else "no")
        self.notes_label.setText(game.notes or "none")
        self._load_corrections(game.id)

    def _clear_detail(self) -> None:
        self._current = None
        self.detail_board.set_board(None)
        for label in (
            self.player_label,
            self.bet_label,
            self.payout_label,
            self.net_label,
            self.mine_label,
            self.end_label,
            self.features_label,
            self.source_label,
            self.frame_label,
            self.crop_label,
            self.confidence_label,
            self.reviewed_label,
            self.notes_label,
        ):
            label.setText("—")
        self.corrections_table.setRowCount(0)
        self.corrections_table.setVisible(False)
        _set_tone(self.corrections_hint, "No corrections yet.", "muted")

    @staticmethod
    def _feature_text(game: Game) -> str:
        try:
            features = GameFeatures.from_game(game)
        except ValueError:
            return "features unavailable"
        return (
            f"opened {features.opened_safe}, gray {features.post_loss_safe}, "
            f"bombs {features.bombs}, bags {features.bags}, diamonds {features.diamonds}"
        )

    def _load_corrections(self, game_id: UUID) -> None:
        try:
            with self.context.repository() as repository:
                corrections = repository.list_corrections(game_id)
        except (OSError, ValueError, RecordNotFoundError, SQLAlchemyError) as exc:
            self.corrections_table.setRowCount(0)
            self.corrections_table.setVisible(False)
            _set_tone(self.corrections_hint, f"Corrections are unavailable: {exc}", "error")
            return
        self._populate_corrections(corrections)

    def _populate_corrections(self, corrections: list[CorrectionRecord]) -> None:
        self.corrections_table.setRowCount(0)
        for correction in corrections:
            row = self.corrections_table.rowCount()
            self.corrections_table.insertRow(row)
            values = (
                correction.field,
                "not set" if correction.old_value is None else correction.old_value,
                "not set" if correction.new_value is None else correction.new_value,
                correction.corrected_at.astimezone().strftime("%Y-%m-%d %H:%M"),
            )
            for column, value in enumerate(values):
                self.corrections_table.setItem(row, column, QTableWidgetItem(value))
        has_rows = bool(corrections)
        self.corrections_table.setVisible(has_rows)
        text = f"{len(corrections)} correction(s) recorded." if has_rows else "No corrections yet."
        _set_tone(self.corrections_hint, text, "muted")

    def export_to(self, path: Path) -> int:
        """Export the currently visible games as JSONL and report the count inline.

        Args:
            path: Destination file.

        Returns:
            The number of games written.

        Raises:
            OSError: If the file cannot be written.
        """
        count = export_games_jsonl(self._filtered, path)
        _set_tone(self.export_status, f"Exported {count} games to {path}.", "success")
        return count

    def _choose_export(self) -> None:
        if not self._filtered:
            _set_tone(self.export_status, "There are no games to export.", "warning")
            return
        start = self.context.data_dir / "games.jsonl"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export games as JSONL",
            str(start),
            JSONL_FILTER,
        )
        if not path:
            return
        destination = Path(path)
        try:
            self.export_to(destination)
        except OSError as exc:
            _set_tone(self.export_status, f"Export failed: {exc}", "error")
