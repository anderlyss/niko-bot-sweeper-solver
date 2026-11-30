"""Review screen: check low-confidence rounds and keep an audit trail of corrections."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from uuid import UUID

from pydantic import ValidationError
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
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

from niko_sweeper.domain.board import Board, CellCoord
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.domain.game import MAX_BET, MIN_BET, Game
from niko_sweeper.storage import CorrectionRecord, CropProfileRecord, RecordNotFoundError
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.game_services import (
    GameFrameService,
    apply_review,
    board_mine_count,
    build_cell,
    corrections_for,
    derive_end_reason,
    review_candidates,
)
from niko_sweeper.ui.widgets.board_editor import BoardEditor
from niko_sweeper.ui.widgets.frame_preview import FramePreview

QUEUE_COLUMNS = ("Player", "Bet", "Payout", "Outcome", "End", "Confidence", "Source time")
CORRECTION_COLUMNS = ("Field", "From", "To", "When")
UNKNOWN_NUMBER = -1
CELL_COLUMN_PLAYER = 0
STATE_OPTIONS: tuple[tuple[str, CellState], ...] = (
    ("Hidden", CellState.HIDDEN),
    ("Revealed (green)", CellState.REVEALED),
    ("Gray after round", CellState.POST_LOSS),
    ("Bomb", CellState.BOMB),
)
REWARD_OPTIONS: tuple[tuple[str, RewardType | None], ...] = (
    ("No reward", None),
    ("Money bag", RewardType.MONEY_BAG),
    ("Diamond", RewardType.DIAMOND),
)
OUTCOME_OPTIONS: tuple[tuple[str, GameOutcome], ...] = (
    ("Win", GameOutcome.WIN),
    ("Loss", GameOutcome.LOSS),
    ("Unknown", GameOutcome.UNKNOWN),
)


def _format_money(value: Decimal | None) -> str:
    return "unknown" if value is None else format(value, "f")


def _format_confidence(value: float) -> str:
    return f"{value:.0%}"


def _format_source_time(game: Game) -> str:
    frame_time = game.provenance.frame_time_sec
    return "not recorded" if frame_time is None else f"{frame_time:.2f} s"


def _format_outcome(outcome: GameOutcome) -> str:
    return outcome.value.capitalize()


def _error_message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        details = exc.errors()
        if details:
            return str(details[0].get("msg", exc))
    return str(exc)


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


def _as_outcome(value: object) -> GameOutcome | None:
    if isinstance(value, GameOutcome):
        return value
    if isinstance(value, str):
        try:
            return GameOutcome(value)
        except ValueError:
            return None
    return None


def _as_state(value: object) -> CellState | None:
    if isinstance(value, CellState):
        return value
    if isinstance(value, str):
        try:
            return CellState(value)
        except ValueError:
            return None
    return None


def _as_reward(value: object) -> RewardType | None:
    if isinstance(value, RewardType):
        return value
    if isinstance(value, str):
        try:
            return RewardType(value)
        except ValueError:
            return None
    return None


class ReviewScreen(QWidget):
    """Queue low-confidence rounds, preview the source frame, and save corrections."""

    def __init__(
        self,
        context: AppContext,
        *,
        threshold: float | None = None,
        frame_service: GameFrameService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self._threshold = (
            threshold if threshold is not None else context.preferences.review_threshold
        )
        self._games: list[Game] = []
        self._visible_games: list[Game] = []
        self._games_by_id: dict[UUID, Game] = {}
        self._current: Game | None = None
        self._selected_coord: CellCoord | None = None
        self._updating = False
        self._frame_service = (
            frame_service
            if frame_service is not None
            else GameFrameService(profile_loader=self._load_profile)
        )
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Review rounds")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel(
            "Check the rounds the reader was least sure about. Every correction is kept, "
            "so the original record can always be traced."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        toolbar = QHBoxLayout()
        self.show_all_checkbox = QCheckBox("Show all games")
        self.show_all_checkbox.setToolTip(
            "Include rounds above the confidence threshold; the least confident stay first."
        )
        self.show_all_checkbox.toggled.connect(self._on_show_all_toggled)
        toolbar.addWidget(self.show_all_checkbox)
        self.queue_hint = QLabel(f"Queue: confidence below {self._threshold:.0%}")
        self.queue_hint.setProperty("tone", "muted")
        toolbar.addWidget(self.queue_hint)
        toolbar.addStretch(1)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        toolbar.addWidget(self.refresh_button)
        layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_queue_panel())
        splitter.addWidget(self._build_detail_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([600, 620])
        layout.addWidget(splitter, 1)
        layout.addWidget(self._build_action_footer())

    def _build_action_footer(self) -> QWidget:
        footer = QFrame()
        footer.setObjectName("Card")
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(12)

        self.detail_status = QLabel("Select a round to review.")
        self.detail_status.setWordWrap(True)
        self.detail_status.setProperty("tone", "muted")
        layout.addWidget(self.detail_status, 1)

        self.save_button = QPushButton("Save changes")
        self.save_button.setObjectName("PrimaryButton")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_current)
        layout.addWidget(self.save_button)
        return footer

    def _build_queue_panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        heading = QLabel("Review queue")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        self.empty_label = QLabel("No games yet. Import a recording first.")
        self.empty_label.setProperty("tone", "muted")
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)

        self.queue_table = QTableWidget(0, len(QUEUE_COLUMNS))
        self.queue_table.setHorizontalHeaderLabels(list(QUEUE_COLUMNS))
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.verticalHeader().setVisible(False)
        header = self.queue_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(CELL_COLUMN_PLAYER, QHeaderView.ResizeMode.Stretch)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection)
        layout.addWidget(self.queue_table, 1)
        return card

    def _build_detail_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(12)
        layout.addWidget(self._build_frame_card())
        layout.addWidget(self._build_board_card())
        layout.addWidget(self._build_fields_card())
        layout.addWidget(self._build_corrections_card())
        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _build_frame_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        heading = QLabel("Source frame")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        self.frame_preview = FramePreview("Select a round to load its source frame.")
        # The source frame is the evidence under review, so it gets the largest share of the
        # detail panel. A minimum height plus an expanding policy keeps the image readable at
        # 1220x820 without locking the layout to a fixed size.
        self.frame_preview.setMinimumHeight(440)
        self.frame_preview.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        layout.addWidget(self.frame_preview, 1)
        self.frame_status_label = QLabel("No frame loaded.")
        self.frame_status_label.setProperty("tone", "muted")
        self.frame_status_label.setWordWrap(True)
        layout.addWidget(self.frame_status_label)
        return card

    def _build_board_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        heading = QLabel("Board")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        hint = QLabel(
            "Green was opened by the player, gray was auto-revealed, red is a mine. "
            "M marks a money bag and D a diamond."
        )
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.board_editor = BoardEditor()
        self.board_editor.cellSelected.connect(self._on_cell_selected)
        layout.addWidget(self.board_editor)
        layout.addWidget(self._build_cell_editor())
        return card

    def _build_cell_editor(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        self.cell_label = QLabel("Select a cell on the board to edit it.")
        self.cell_label.setObjectName("SectionTitle")
        layout.addWidget(self.cell_label)

        form = QFormLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        self.state_combo = QComboBox()
        for label, state in STATE_OPTIONS:
            self.state_combo.addItem(label, state)
        self.reward_combo = QComboBox()
        for label, reward in REWARD_OPTIONS:
            self.reward_combo.addItem(label, reward)
        self.number_spin = QSpinBox()
        self.number_spin.setRange(UNKNOWN_NUMBER, 4)
        self.number_spin.setSpecialValueText("Unknown")
        self.number_spin.setValue(UNKNOWN_NUMBER)
        form.addRow("State", self.state_combo)
        form.addRow("Reward", self.reward_combo)
        form.addRow("Number", self.number_spin)
        layout.addLayout(form)

        self.cell_status_label = QLabel("No cell selected.")
        self.cell_status_label.setProperty("tone", "muted")
        self.cell_status_label.setWordWrap(True)
        layout.addWidget(self.cell_status_label)

        self.state_combo.currentIndexChanged.connect(self._on_state_changed)
        self.reward_combo.currentIndexChanged.connect(self._apply_cell_editor)
        self.number_spin.valueChanged.connect(self._apply_cell_editor)
        self._set_cell_editor_enabled(False)
        return card

    def _build_fields_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        heading = QLabel("Round fields")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        form = QFormLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        self.player_edit = QLineEdit()
        self.player_edit.setPlaceholderText("Player name")
        self.bet_edit = QLineEdit()
        self.bet_edit.setPlaceholderText("Bet amount")
        self.payout_edit = QLineEdit()
        self.payout_edit.setPlaceholderText("Payout, or leave blank when unknown")
        self.outcome_combo = QComboBox()
        for label, outcome in OUTCOME_OPTIONS:
            self.outcome_combo.addItem(label, outcome)
        self.outcome_combo.currentIndexChanged.connect(self._refresh_derived)
        self.confidence_label = QLabel("—")
        self.end_reason_label = QLabel("—")
        self.mine_count_label = QLabel("—")
        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setPlaceholderText("Optional reviewer notes")
        self.notes_edit.setFixedHeight(64)
        form.addRow("Player", self.player_edit)
        form.addRow("Bet", self.bet_edit)
        form.addRow("Payout", self.payout_edit)
        form.addRow("Outcome", self.outcome_combo)
        form.addRow("Confidence", self.confidence_label)
        form.addRow("End reason", self.end_reason_label)
        form.addRow("Mines", self.mine_count_label)
        form.addRow("Notes", self.notes_edit)
        layout.addLayout(form)
        return card

    def _build_corrections_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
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
        self.corrections_table.setMaximumHeight(150)
        self.corrections_table.setVisible(False)
        layout.addWidget(self.corrections_table)
        return card

    def _load_profile(self, profile_id: int) -> CropProfileRecord | None:
        try:
            with self.context.repository() as repository:
                return repository.get_crop_profile(profile_id)
        except (OSError, ValueError, RecordNotFoundError, SQLAlchemyError):
            return None

    def refresh(self, *, select_id: UUID | None = None) -> None:
        """Reload games from storage and rebuild the visible queue."""
        preferred = (
            select_id
            if select_id is not None
            else (self._current.id if self._current is not None else None)
        )
        self._load_games()
        self._populate_queue(preferred)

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
            _set_tone(self.detail_status, f"Games are unavailable: {exc}", "error")
        self._games_by_id = {game.id: game for game in self._games}

    def _populate_queue(self, preferred: UUID | None) -> None:
        self._visible_games = review_candidates(
            self._games,
            self._threshold,
            show_all=self.show_all_checkbox.isChecked(),
        )
        self.queue_table.blockSignals(True)
        try:
            self.queue_table.setRowCount(0)
            for game in self._visible_games:
                row = self.queue_table.rowCount()
                self.queue_table.insertRow(row)
                values = (
                    game.player or "unknown",
                    _format_money(game.bet),
                    _format_money(game.payout),
                    _format_outcome(game.outcome),
                    derive_end_reason(game.board, game.outcome),
                    _format_confidence(game.confidence),
                    _format_source_time(game),
                )
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if column == CELL_COLUMN_PLAYER:
                        item.setData(Qt.ItemDataRole.UserRole, str(game.id))
                    self.queue_table.setItem(row, column, item)
        finally:
            self.queue_table.blockSignals(False)

        self._update_empty_state()
        target_row = self._row_for(preferred)
        if target_row is None and self._visible_games:
            target_row = 0
        if target_row is None:
            self._clear_detail()
            return
        self.queue_table.selectRow(target_row)
        self._on_queue_selection()

    def _update_empty_state(self) -> None:
        has_rows = bool(self._visible_games)
        self.queue_table.setVisible(has_rows)
        if has_rows:
            self.empty_label.setVisible(False)
            count = len(self._visible_games)
            _set_tone(
                self.queue_hint,
                f"{count} {'round' if count == 1 else 'rounds'} in view",
                "muted",
            )
            return
        self.empty_label.setVisible(True)
        if not self._games:
            text = "No games yet. Import a recording first."
        elif self.show_all_checkbox.isChecked():
            text = "No games match this view."
        else:
            text = "No low-confidence rounds. Turn on Show all games to browse every round."
        _set_tone(self.empty_label, text, "muted")
        _set_tone(self.queue_hint, "Nothing to review", "muted")

    def _row_for(self, game_id: UUID | None) -> int | None:
        if game_id is None:
            return None
        for row in range(self.queue_table.rowCount()):
            item = self.queue_table.item(row, CELL_COLUMN_PLAYER)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == str(game_id):
                return row
        return None

    def _on_show_all_toggled(self, _checked: bool) -> None:
        self._populate_queue(self._current.id if self._current is not None else None)

    def _on_queue_selection(self) -> None:
        rows = self.queue_table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.queue_table.item(rows[0].row(), CELL_COLUMN_PLAYER)
        if item is None:
            return
        game = self._games_by_id.get(UUID(str(item.data(Qt.ItemDataRole.UserRole))))
        if game is not None and (self._current is None or game.id != self._current.id):
            self._set_game(game)

    def select_game(self, game_id: UUID) -> None:
        """Select a visible game by id; silently ignore ids not in the current view."""
        row = self._row_for(game_id)
        if row is not None:
            self.queue_table.selectRow(row)
            self._on_queue_selection()

    def _set_game(self, game: Game) -> None:
        self._current = game
        self._selected_coord = None
        self._updating = True
        try:
            self._clear_cell_editor()
            self.board_editor.select(None)
            self.board_editor.set_board(game.board)
            self.player_edit.setText(game.player or "")
            self.bet_edit.setText(format(game.bet, "f"))
            self.payout_edit.setText("" if game.payout is None else format(game.payout, "f"))
            self._select_combo_data(self.outcome_combo, game.outcome)
            self.notes_edit.setPlainText(game.notes or "")
            self.confidence_label.setText(_format_confidence(game.confidence))
            self.save_button.setEnabled(True)
        finally:
            self._updating = False
        self._refresh_derived()
        self._load_frame(game)
        self._load_corrections(game.id)
        _set_tone(self.detail_status, "Reviewing the selected round.", "muted")

    def _clear_detail(self) -> None:
        self._current = None
        self._selected_coord = None
        self._updating = True
        try:
            self.board_editor.select(None)
            self.board_editor.set_board(None)
            self.player_edit.clear()
            self.bet_edit.clear()
            self.payout_edit.clear()
            self.notes_edit.clear()
            self.confidence_label.setText("—")
            self.end_reason_label.setText("—")
            self.mine_count_label.setText("—")
            self._clear_cell_editor()
            self.save_button.setEnabled(False)
        finally:
            self._updating = False
        self.frame_preview.set_placeholder("Select a round to load its source frame.")
        _set_tone(self.frame_status_label, "No frame loaded.", "muted")
        self.corrections_table.setRowCount(0)
        self.corrections_table.setVisible(False)
        _set_tone(self.corrections_hint, "No corrections yet.", "muted")
        _set_tone(
            self.detail_status,
            "No games to review yet." if not self._games else "No round selected.",
            "muted",
        )

    def _load_frame(self, game: Game) -> None:
        lookup = self._frame_service.load(game)
        if lookup.frame is not None:
            self.frame_preview.set_image(lookup.frame.image)
            _set_tone(
                self.frame_status_label,
                f"Source frame at {lookup.frame.time_sec:.2f} s.",
                "success",
            )
            return
        reason = " ".join(lookup.warnings) or "No frame is available for this game."
        self.frame_preview.set_placeholder(f"No frame preview available.\n{reason}")
        _set_tone(self.frame_status_label, reason, "warning")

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

    def _on_cell_selected(self, col: int, row: int) -> None:
        coord = CellCoord(col=col, row=row)
        self._selected_coord = coord
        board = self.board_editor.board()
        if board is None:
            return
        self._populate_cell_editor(board, coord)

    def _populate_cell_editor(self, board: Board, coord: CellCoord) -> None:
        cell = board.get_cell(coord)
        self._updating = True
        try:
            self.cell_label.setText(f"Cell ({coord.col}, {coord.row})")
            self._select_combo_data(self.state_combo, cell.state)
            self._select_combo_data(self.reward_combo, cell.reward)
            self.number_spin.setValue(
                UNKNOWN_NUMBER if cell.adjacent_mines is None else cell.adjacent_mines
            )
            self._set_cell_editor_enabled(True)
            editable = cell.state in (CellState.REVEALED, CellState.POST_LOSS)
            self.reward_combo.setEnabled(editable)
            self.number_spin.setEnabled(editable)
        finally:
            self._updating = False
        _set_tone(self.cell_status_label, "Edit the values to update the board.", "muted")

    def _clear_cell_editor(self) -> None:
        self._updating = True
        try:
            self.cell_label.setText("Select a cell on the board to edit it.")
            self._set_cell_editor_enabled(False)
            self._select_combo_data(self.state_combo, CellState.HIDDEN)
            self._select_combo_data(self.reward_combo, None)
            self.number_spin.setValue(UNKNOWN_NUMBER)
        finally:
            self._updating = False
        _set_tone(self.cell_status_label, "No cell selected.", "muted")

    def _set_cell_editor_enabled(self, enabled: bool) -> None:
        self.state_combo.setEnabled(enabled)
        self.reward_combo.setEnabled(enabled)
        self.number_spin.setEnabled(enabled)

    def _on_state_changed(self, _index: int) -> None:
        if self._updating or self._selected_coord is None:
            return
        state = _as_state(self.state_combo.currentData())
        if state is None:
            return
        editable = state in (CellState.REVEALED, CellState.POST_LOSS)
        self.reward_combo.setEnabled(editable)
        self.number_spin.setEnabled(editable)
        self._updating = True
        try:
            if not editable:
                self._select_combo_data(self.reward_combo, None)
                self.number_spin.setValue(UNKNOWN_NUMBER)
            elif self.reward_combo.currentData() is None:
                self._select_combo_data(self.reward_combo, RewardType.MONEY_BAG)
        finally:
            self._updating = False
        self._apply_cell_editor()

    def _apply_cell_editor(self, _value: object = None) -> None:
        if self._updating or self._selected_coord is None:
            return
        state = _as_state(self.state_combo.currentData())
        reward = _as_reward(self.reward_combo.currentData())
        if state is None:
            return
        number = self.number_spin.value()
        try:
            cell = build_cell(
                self._selected_coord,
                state,
                reward,
                None if number == UNKNOWN_NUMBER else number,
            )
        except ValueError as exc:
            _set_tone(self.cell_status_label, str(exc), "error")
            return
        if not self.board_editor.set_cell(cell):
            _set_tone(self.cell_status_label, "The board is read-only.", "error")
            return
        _set_tone(
            self.cell_status_label,
            f"Cell ({cell.coord.col}, {cell.coord.row}) updated.",
            "success",
        )
        self._refresh_derived()

    def _refresh_derived(self, _index: int = 0) -> None:
        if self._updating:
            return
        board = self.board_editor.board()
        outcome = _as_outcome(self.outcome_combo.currentData())
        if board is None or outcome is None:
            self.end_reason_label.setText("—")
            self.mine_count_label.setText("—")
            return
        self.end_reason_label.setText(derive_end_reason(board, outcome))
        mine_count = _mine_count_text(board, outcome)
        self.mine_count_label.setText(mine_count)

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: object) -> None:
        for index in range(combo.count()):
            if combo.itemData(index) == value:
                combo.setCurrentIndex(index)
                return

    def save_current(self) -> None:
        """Validate the edits, update the stored game, and append the correction audit."""
        original = self._current
        if original is None:
            _set_tone(self.detail_status, "Select a round before saving.", "error")
            return
        board = self.board_editor.board()
        if board is None:
            _set_tone(self.detail_status, "No board is loaded for this round.", "error")
            return
        outcome = _as_outcome(self.outcome_combo.currentData())
        if outcome is None:
            _set_tone(self.detail_status, "Choose an outcome before saving.", "error")
            return
        try:
            bet = _parse_bet(self.bet_edit.text())
            payout = _parse_payout(self.payout_edit.text())
            edited = apply_review(
                original,
                player=self.player_edit.text().strip() or None,
                bet=bet,
                payout=payout,
                outcome=outcome,
                notes=self.notes_edit.toPlainText().strip() or None,
                board=board,
            )
            changes = corrections_for(original, edited)
            with self.context.repository() as repository:
                repository.update_game(edited)
                for correction in changes:
                    repository.append_correction(
                        original.id,
                        correction.field,
                        correction.old_value,
                        correction.new_value,
                    )
        except (OSError, ValueError, SQLAlchemyError, ValidationError) as exc:
            _set_tone(self.detail_status, f"Could not save: {_error_message(exc)}", "error")
            return
        self._current = None
        self.refresh(select_id=original.id)
        _set_tone(
            self.detail_status,
            f"Saved. {len(changes)} correction(s) recorded.",
            "success",
        )


def _mine_count_text(board: Board, outcome: GameOutcome) -> str:
    mine_count = board_mine_count(board, outcome)
    if mine_count is None:
        return "unknown"
    return f"{mine_count}"


def _parse_bet(raw: str) -> Decimal:
    value = _parse_decimal(raw, "Bet")
    if value < MIN_BET or value > MAX_BET:
        raise ValueError(f"Bet must be between {MIN_BET} and {MAX_BET}.")
    return value


def _parse_payout(raw: str) -> Decimal | None:
    text = raw.strip()
    if not text:
        return None
    return _parse_decimal(text, "Payout")


def _parse_decimal(raw: str, label: str) -> Decimal:
    text = raw.strip()
    if not text:
        raise ValueError(f"{label} is required.")
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"{label} must be a number, for example 250.00.") from exc
    if not value.is_finite():
        raise ValueError(f"{label} must be a finite number.")
    if value < 0:
        raise ValueError(f"{label} must not be negative.")
    return value
