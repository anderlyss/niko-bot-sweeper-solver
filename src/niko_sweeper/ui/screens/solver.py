"""Live solver screen: detect a screenshot, correct the board, and solve it."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.ingest.live_board import LiveBoardObservation, detect_live_board
from niko_sweeper.solver import SolverError
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.live_analysis import (
    DEFAULT_LIVE_STRATEGY,
    LIVE_STRATEGIES,
    CashOutHint,
    LiveAnalysis,
    LiveStrategy,
    analyze_live_board,
    cash_out_hint,
)
from niko_sweeper.ui.live_session import (
    BET_MAX,
    BET_MIN,
    LIVE_SESSION_FILENAME,
    LiveSessionAction,
    LiveSessionEntry,
    LiveSessionStore,
)
from niko_sweeper.ui.widgets.board_editor import BoardEditor
from niko_sweeper.ui.widgets.frame_preview import FramePreview

PREVIEW_PLACEHOLDER = "Paste or open a live screenshot."
RESULT_COLUMNS = ("Cell", "Mine %", "Safe %", "Status")
METHOD_LABELS = {"h8_mcmc": "H8 MCMC", "exact_fallback": "Exact fallback"}
COMPLETED_ACTION_OPTIONS: tuple[tuple[str, LiveSessionAction], ...] = (
    ("Cash out", LiveSessionAction.CASH_OUT),
    ("Perfect clear", LiveSessionAction.PERFECT_CLEAR),
    ("Bomb", LiveSessionAction.BOMB),
)
FOLLOWED_OPTIONS: tuple[tuple[str, bool | None], ...] = (
    ("Not set", None),
    ("Followed", True),
    ("Not followed", False),
)
AUTO_SOLVE_DELAY_MS = 200
SAFE_PROBABILITY_THRESHOLD = 0.5
WARNING_LIMIT = 3
WARNING_CHARS = 120
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All files (*)"
GRAYSCALE_NDIM = 2
RGB_NDIM = 3
SINGLE_CHANNEL = 1
RGB_CHANNELS = 3
RGBA_CHANNELS = 4


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


def _format_coord(coord: CellCoord) -> str:
    return f"({coord.col}, {coord.row})"


def _parse_optional_money(text: str) -> tuple[Decimal | None, str | None]:
    """Parse an optional positive decimal input.

    Returns:
        ``(value, None)`` for a valid positive amount, ``(None, None)`` for blank input, and
        ``(None, message)`` for malformed or non-positive input.
    """
    stripped = text.strip()
    if not stripped:
        return None, None
    try:
        value = Decimal(stripped)
    except InvalidOperation:
        return None, "Enter a decimal amount."
    if not value.is_finite() or value <= 0:
        return None, "Enter a positive amount."
    return value, None


def _as_action(value: object) -> LiveSessionAction | None:
    if isinstance(value, LiveSessionAction):
        return value
    if isinstance(value, str):
        try:
            return LiveSessionAction(value)
        except ValueError:
            return None
    return None


def _parse_completed_payout(text: str) -> Decimal:
    """Parse the final payout for the completed-game card; it may be zero but not negative."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Enter the final payout, or use Set bomb.")
    try:
        value = Decimal(stripped)
    except InvalidOperation as exc:
        raise ValueError("Payout must be a number, for example 25000.") from exc
    if not value.is_finite():
        raise ValueError("Payout must be a finite number.")
    if value < 0:
        raise ValueError("Payout must be zero or greater.")
    return value


def _cashout_text(hint: CashOutHint, analysis: LiveAnalysis) -> str:
    if hint.recommend_cash_out:
        text = (
            f"Cash out now: current {hint.current_reward:,.2f} is at least the estimated "
            f"continue value {hint.continue_value:,.2f}."
        )
    else:
        target = (
            "the best click"
            if analysis.best_click is None
            else f"click {_format_coord(analysis.best_click)}"
        )
        text = (
            f"{target[:1].upper()}{target[1:]}: estimated continue value "
            f"{hint.continue_value:,.2f} vs cash out {hint.current_reward:,.2f}."
        )
    return f"{text} Approximate H8/fitted-reward estimate, not a guarantee."


def _cashout_tone(hint: CashOutHint) -> str:
    return "success" if hint.recommend_cash_out else "warning"


def _empty_board() -> Board:
    return Board(cells=tuple(Cell(coord=coord, state=CellState.HIDDEN) for coord in all_coords()))


def _card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(8)
    return frame, layout


def _normalize_image(image: np.ndarray) -> np.ndarray | None:
    """Coerce a screenshot into a contiguous RGB ``uint8`` array, or ``None`` if impossible."""
    if image.ndim == GRAYSCALE_NDIM:
        image = image[:, :, None]
    if image.ndim != RGB_NDIM:
        return None
    if image.shape[2] == SINGLE_CHANNEL:
        image = np.repeat(image, RGB_CHANNELS, axis=2)
    elif image.shape[2] == RGBA_CHANNELS:
        image = image[:, :, :RGB_CHANNELS]
    elif image.shape[2] != RGB_CHANNELS:
        return None
    return np.ascontiguousarray(image, dtype=np.uint8)


def _qimage_to_array(image: QImage) -> np.ndarray:
    """Convert a Qt image to a tightly packed RGB array without keeping Qt's buffer alive."""
    converted = image.convertToFormat(QImage.Format.Format_RGB888)
    width = converted.width()
    height = converted.height()
    if width == 0 or height == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    bytes_per_line = converted.bytesPerLine()
    raw = np.frombuffer(
        converted.constBits(),
        dtype=np.uint8,
        count=bytes_per_line * height,
    )
    rows = raw.reshape((height, bytes_per_line))[:, : width * 3]
    return rows.reshape((height, width, 3)).copy()


class SolverScreen(QWidget):
    """Detect the live board from a screenshot, allow manual fixes, and solve it.

    The screen never decides what the board contains on its own: detection fills the editable
    board, and the user can correct any cell before solving. Detection and solver failures are
    reported in labels instead of dialogs so the screen stays usable with a bad screenshot.

    Signals:
        liveModeRequested: Emitted with the selected :class:`LiveStrategy` when the user asks
            for the always-on-top live overlay.
    """

    liveModeRequested = Signal(object)

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self._image: np.ndarray | None = None
        self._observation: LiveBoardObservation | None = None
        self._selected_coord: CellCoord | None = None
        self._analysis: LiveAnalysis | None = None
        self._build_ui()
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(AUTO_SOLVE_DELAY_MS)
        self._auto_timer.timeout.connect(self._auto_solve)
        self._reset_board()
        _set_tone(self.detection_label, "No screenshot loaded.", "muted")

    @property
    def observation(self) -> LiveBoardObservation | None:
        """Return the most recent successful detection, if any."""
        return self._observation

    @property
    def selected_strategy(self) -> LiveStrategy:
        """Return the live strategy currently selected in the dropdown."""
        value = self.strategy_combo.currentData()
        if isinstance(value, LiveStrategy):
            return value
        try:
            return LiveStrategy(value)
        except (TypeError, ValueError):
            return DEFAULT_LIVE_STRATEGY

    def _request_live_mode(self) -> None:
        self.liveModeRequested.emit(self.selected_strategy)

    def _on_strategy_changed(self, _index: int) -> None:
        self._clear_result("Strategy changed. Solve again.")
        self._schedule_auto_solve()

    @property
    def result(self) -> LiveAnalysis | None:
        """Return the most recent H8/exact live analysis, if any."""
        return self._analysis

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # The page scrollbar is a fallback for very short screens, not a permanent layout
        # element. The result table has a fixed height, so AsNeeded is stable and normally
        # invisible; the horizontal bar is disabled to keep the three panes from reflowing.
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Live solver")
        title.setObjectName("Title")
        layout.addWidget(title)

        subtitle = QLabel(
            "Current live rules: exactly 8 mines per round, no flood fill, the first click "
            "opens three clear cells (H2), and safe numbers are 0/1/2/3 (0 shows no digit, "
            "1 is blue, 2 is purple, 3 is red; 3 is possible again in the current version). "
            "Historical recordings can still contain 9-mine boards. Probabilities come from the "
            "approximate H8-aware MCMC belief conditioned on the visible numbers; exact "
            "visible-number counting is the fallback. The board overlay shows safe (S) and "
            "bomb (B) percentages."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        layout.addLayout(self._build_toolbar())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_preview_card())
        splitter.addWidget(self._build_board_card())
        splitter.addWidget(self._build_result_card())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([400, 400, 350])
        layout.addWidget(splitter, 1)
        layout.addWidget(self._build_completed_card())
        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _build_toolbar(self) -> QHBoxLayout:
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.open_button = QPushButton("Open screenshot…")
        self.open_button.clicked.connect(self._open_screenshot)
        toolbar.addWidget(self.open_button)
        self.paste_button = QPushButton("Paste screenshot")
        self.paste_button.clicked.connect(self._paste_screenshot)
        toolbar.addWidget(self.paste_button)
        self.detect_button = QPushButton("Detect again")
        self.detect_button.clicked.connect(self._detect_again)
        toolbar.addWidget(self.detect_button)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear)
        toolbar.addWidget(self.clear_button)
        toolbar.addWidget(QLabel("Strategy"))
        self.strategy_combo = QComboBox()
        for strategy in LIVE_STRATEGIES:
            self.strategy_combo.addItem(strategy.label, strategy)
        default_index = self.strategy_combo.findData(DEFAULT_LIVE_STRATEGY)
        self.strategy_combo.setCurrentIndex(max(0, default_index))
        self.strategy_combo.setToolTip(
            "Click selection for manual solve and the live overlay. H8 EV compares the "
            "one-step expected value of each click against cashing out; it is not a POMDP."
        )
        self.strategy_combo.currentIndexChanged.connect(self._on_strategy_changed)
        toolbar.addWidget(self.strategy_combo)
        self.live_button = QPushButton("Enter live solver mode")
        self.live_button.setObjectName("PrimaryButton")
        self.live_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.live_button.setToolTip(
            "Hide this window and scan the screen with a small always-on-top overlay."
        )
        self.live_button.clicked.connect(self._request_live_mode)
        toolbar.addWidget(self.live_button)
        self.auto_solve_checkbox = QCheckBox("Auto-solve")
        self.auto_solve_checkbox.setToolTip(
            "Re-solve automatically after a successful detection or a board edit."
        )
        self.auto_solve_checkbox.toggled.connect(self._on_auto_solve_toggled)
        toolbar.addWidget(self.auto_solve_checkbox)
        toolbar.addStretch(1)
        return toolbar

    def _build_preview_card(self) -> QWidget:
        card, layout = _card()
        heading = QLabel("Screenshot")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        self.preview = FramePreview(PREVIEW_PLACEHOLDER)
        self.preview.setMaximumWidth(520)
        layout.addWidget(self.preview, 1)
        self.detection_label = QLabel("No screenshot loaded.")
        self.detection_label.setProperty("tone", "muted")
        self.detection_label.setWordWrap(True)
        layout.addWidget(self.detection_label)
        return card

    def _build_board_card(self) -> QWidget:
        card, layout = _card()
        heading = QLabel("Board")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        hint = QLabel(
            "Click a cell, choose its adjacent-mine number, then mark it opened or hidden. "
            "Opened cells keep their detected reward when one is present."
        )
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.board_editor = BoardEditor(read_only=False)
        self.board_editor.cellSelected.connect(self._on_cell_selected)
        layout.addWidget(self.board_editor, 1)
        layout.addWidget(self._build_cell_editor())
        return card

    def _build_cell_editor(self) -> QWidget:
        editor = QWidget()
        layout = QVBoxLayout(editor)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.coord_label = QLabel("Select a cell to edit it.")
        self.coord_label.setObjectName("SectionTitle")
        layout.addWidget(self.coord_label)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(QLabel("Number"))
        self.number_spin = QSpinBox()
        self.number_spin.setRange(0, 4)
        self.number_spin.setValue(0)
        row.addWidget(self.number_spin)
        row.addStretch(1)
        self.set_opened_button = QPushButton("Set opened")
        self.set_opened_button.clicked.connect(self._set_opened)
        row.addWidget(self.set_opened_button)
        self.set_hidden_button = QPushButton("Set hidden")
        self.set_hidden_button.clicked.connect(self._set_hidden)
        row.addWidget(self.set_hidden_button)
        layout.addLayout(row)

        self.edit_status_label = QLabel("No cell selected.")
        self.edit_status_label.setProperty("tone", "muted")
        self.edit_status_label.setWordWrap(True)
        layout.addWidget(self.edit_status_label)
        return editor

    def _build_result_card(self) -> QWidget:  # noqa: PLR0915 - one card, explicit layout
        card, layout = _card()
        heading = QLabel("Solve")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        self.solve_button = QPushButton("Solve")
        self.solve_button.setObjectName("PrimaryButton")
        self.solve_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.solve_button.clicked.connect(self.solve_current)
        layout.addWidget(self.solve_button)

        money_grid = QGridLayout()
        money_grid.setHorizontalSpacing(8)
        money_grid.setVerticalSpacing(2)
        money_grid.addWidget(QLabel("Bet"), 0, 0)
        self.bet_input = QLineEdit()
        self.bet_input.setPlaceholderText("optional")
        self.bet_input.setMaximumWidth(140)
        self.bet_input.textChanged.connect(self._on_money_changed)
        money_grid.addWidget(self.bet_input, 0, 1)
        money_grid.addWidget(QLabel("Current reward"), 1, 0)
        self.reward_input = QLineEdit()
        self.reward_input.setPlaceholderText("optional")
        self.reward_input.setMaximumWidth(140)
        self.reward_input.textChanged.connect(self._on_money_changed)
        money_grid.addWidget(self.reward_input, 1, 1)
        money_grid.setColumnStretch(1, 1)
        layout.addLayout(money_grid)

        self.money_status_label = QLabel(
            "Enter both a bet and the current reward to compare cashing out with the best click."
        )
        self.money_status_label.setProperty("tone", "muted")
        self.money_status_label.setWordWrap(True)
        self.money_status_label.setFixedHeight(self._two_line_height(self.money_status_label))
        layout.addWidget(self.money_status_label)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        self.best_click_value = self._add_metric(grid, 0, 0, "Best click")
        self.survival_value = self._add_metric(grid, 0, 2, "Best survival")
        self.safe_value = self._add_metric(grid, 1, 0, "Likely safe")
        self.mine_value = self._add_metric(grid, 1, 2, "Likely mine")
        self.method_value = self._add_metric(grid, 2, 0, "Method")
        self.samples_value = self._add_metric(grid, 2, 2, "Samples")
        self.elapsed_value = self._add_metric(grid, 3, 0, "Elapsed")
        layout.addLayout(grid)

        self.cashout_hint_label = QLabel("Solve the board to see a cash-out hint.")
        self.cashout_hint_label.setProperty("tone", "muted")
        self.cashout_hint_label.setWordWrap(True)
        self.cashout_hint_label.setFixedHeight(self._line_height(self.cashout_hint_label, 3))
        layout.addWidget(self.cashout_hint_label)

        self.status_label = QLabel("Ready to solve.")
        self.status_label.setProperty("tone", "muted")
        self.status_label.setWordWrap(True)
        self.status_label.setFixedHeight(self._two_line_height(self.status_label))
        layout.addWidget(self.status_label)

        self.results_hint = QLabel("Solve the board to see hidden-cell probabilities.")
        self.results_hint.setProperty("tone", "muted")
        self.results_hint.setWordWrap(True)
        self.results_hint.setFixedHeight(self._two_line_height(self.results_hint))
        layout.addWidget(self.results_hint)

        self.results_table = QTableWidget(0, len(RESULT_COLUMNS))
        self.results_table.setHorizontalHeaderLabels(list(RESULT_COLUMNS))
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.results_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row_height = max(22, self.results_table.fontMetrics().height() + 8)
        header_height = max(28, self.results_table.horizontalHeader().sizeHint().height())
        self.results_table.verticalHeader().setDefaultSectionSize(row_height)
        # A fixed viewport height is intentional: a minimum lets the table grow when the first
        # rows appear, which resizes the whole Solve card and makes the input fields jump.
        self.results_table.setFixedHeight(header_height + 5 * row_height)
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(RESULT_COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.results_table, 1)
        return card

    def _build_completed_card(self) -> QWidget:
        # Kept as one compact row so the card does not raise the window's minimum height past
        # the 1220x820 default; the instruction sits in the heading tooltip.
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(2)

        row = QHBoxLayout()
        row.setSpacing(8)
        heading = QLabel("Completed game")
        heading.setObjectName("SectionTitle")
        heading.setToolTip(
            "Record how this round ended and send it to the live session log. Advice is taken "
            "from the latest solve; the Bet field above is reused."
        )
        row.addWidget(heading)
        row.addWidget(QLabel("Payout"))
        self.completed_payout_input = QLineEdit()
        self.completed_payout_input.setPlaceholderText("final payout")
        self.completed_payout_input.setMaximumWidth(140)
        row.addWidget(self.completed_payout_input)
        row.addWidget(QLabel("Outcome"))
        self.completed_outcome_combo = QComboBox()
        for label, action in COMPLETED_ACTION_OPTIONS:
            self.completed_outcome_combo.addItem(label, action)
        row.addWidget(self.completed_outcome_combo)
        row.addWidget(QLabel("Followed"))
        self.completed_followed_combo = QComboBox()
        for label, value in FOLLOWED_OPTIONS:
            self.completed_followed_combo.addItem(label, value)
        self.completed_followed_combo.setToolTip(
            "Whether the actual action matched the advice from the latest solve."
        )
        row.addWidget(self.completed_followed_combo)
        row.addStretch(1)
        self.set_bomb_button = QPushButton("Set bomb")
        self.set_bomb_button.clicked.connect(self._set_bomb_outcome)
        row.addWidget(self.set_bomb_button)
        self.send_session_button = QPushButton("Send to session")
        self.send_session_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_session_button.clicked.connect(self.send_to_session)
        row.addWidget(self.send_session_button)
        layout.addLayout(row)

        self.session_status_label = QLabel("Ready to send.")
        self.session_status_label.setProperty("tone", "muted")
        self.session_status_label.setWordWrap(True)
        layout.addWidget(self.session_status_label)
        return card

    def _set_bomb_outcome(self) -> None:
        """Select the bomb outcome and a zero payout without logging anything."""
        self._select_completed_action(LiveSessionAction.BOMB)
        self.completed_payout_input.setText("0")
        _set_tone(
            self.session_status_label,
            'Outcome set to bomb with payout 0. Press "Send to session" to log it.',
            "muted",
        )

    def _select_completed_action(self, action: LiveSessionAction) -> None:
        for index in range(self.completed_outcome_combo.count()):
            if self.completed_outcome_combo.itemData(index) == action:
                self.completed_outcome_combo.setCurrentIndex(index)
                return

    def _advice_text(self) -> str | None:
        """Return the current solve advice for the session log."""
        if self._analysis is None:
            return "No analysis"
        if self._analysis.cashout is not None and self._analysis.cashout.recommend_cash_out:
            return "Cash out"
        if self._analysis.best_click is not None:
            coord = self._analysis.best_click
            return f"Click ({coord.col}, {coord.row})"
        return None

    def _followed_value(self) -> bool | None:
        value = self.completed_followed_combo.currentData()
        return None if value is None else bool(value)

    def _completed_entry(self) -> LiveSessionEntry:
        bet, bet_error = _parse_optional_money(self.bet_input.text())
        if bet_error is not None:
            raise ValueError(bet_error)
        if bet is None:
            raise ValueError("Enter the bet above to log a completed game.")
        if not BET_MIN <= bet <= BET_MAX:
            raise ValueError("Bet must be between 100 and 30,000.")
        payout = _parse_completed_payout(self.completed_payout_input.text())
        action = _as_action(self.completed_outcome_combo.currentData())
        if action is None:
            raise ValueError("Choose how the round ended.")
        return LiveSessionEntry.model_validate(
            {
                "bet": bet,
                "payout": payout,
                "action": action,
                "advice": self._advice_text(),
                "followed_advice": self._followed_value(),
            }
        )

    def send_to_session(self) -> bool:
        """Validate the completed-game fields and append one live session entry.

        Returns:
            ``True`` when the entry was persisted, ``False`` on validation or I/O failure.
        """
        try:
            entry = self._completed_entry()
        except ValueError as exc:
            _set_tone(self.session_status_label, str(exc), "error")
            return False
        store = LiveSessionStore(self.context.data_dir / LIVE_SESSION_FILENAME)
        try:
            store.append(entry)
        except OSError as exc:
            _set_tone(
                self.session_status_label,
                f"Could not send the game to the session: {exc}",
                "error",
            )
            return False
        _set_tone(
            self.session_status_label,
            "Sent one game to the live session log.",
            "success",
        )
        return True

    @staticmethod
    def _line_height(label: QLabel, lines: int) -> int:
        """Return a stable height for wrapped label text, with at least ``lines`` lines."""
        return max(label.fontMetrics().lineSpacing() * lines + 8, label.sizeHint().height())

    @classmethod
    def _two_line_height(cls, label: QLabel) -> int:
        return cls._line_height(label, 2)

    @staticmethod
    def _add_metric(grid: QGridLayout, row: int, column: int, caption: str) -> QLabel:
        label = QLabel(caption)
        label.setProperty("tone", "muted")
        grid.addWidget(label, row, column)
        value = QLabel("—")
        value.setWordWrap(True)
        font = value.font()
        font.setBold(True)
        value.setFont(font)
        grid.addWidget(value, row, column + 1)
        return value

    def load_image_array(self, image: np.ndarray, *, source: str = "image") -> None:
        """Show ``image``, run detection, and load a detected board when one is found.

        Args:
            image: A screenshot array. Grayscale, RGB, and RGBA inputs are normalized to RGB;
                any other shape is rejected with a warning.
            source: Short label used in the status text (a file name, ``"clipboard"``, or
                ``"image"``).

        The board is only replaced after a successful detection. A missing or unreadable board
        leaves the current board untouched so manual edits are never lost.
        """
        normalized = _normalize_image(image)
        if normalized is None:
            _set_tone(
                self.detection_label,
                "The screenshot must be an RGB image with a height and width.",
                "warning",
            )
            return
        self._image = normalized
        try:
            self.preview.set_image(normalized)
        except ValueError:
            self.preview.set_placeholder(PREVIEW_PLACEHOLDER)
        self._detect(source)

    def load_screenshot(self, path: Path) -> None:
        """Load a PNG/JPG screenshot from ``path`` and run detection on it."""
        image = QImage(str(path))
        if image.isNull():
            _set_tone(
                self.detection_label,
                f"Could not open {path.name}; choose a PNG or JPG screenshot.",
                "error",
            )
            return
        self.load_image_array(_qimage_to_array(image), source=path.name)

    def clear(self) -> None:
        """Forget the screenshot, the detection, and every board edit."""
        self._auto_timer.stop()
        self._image = None
        self._observation = None
        self.preview.set_placeholder(PREVIEW_PLACEHOLDER)
        self._reset_board()
        _set_tone(self.detection_label, "No screenshot loaded.", "muted")

    def solve_current(self) -> None:
        """Solve the board currently shown in the editor and display the result."""
        self._auto_timer.stop()
        self._solve_board()

    def _auto_solve(self) -> None:
        if not self.auto_solve_checkbox.isChecked():
            return
        self._solve_board()

    def _solve_board(self) -> None:
        board = self.board_editor.board()
        if board is None:
            self._clear_result()
            _set_tone(self.status_label, "Load a board before solving.", "warning")
            return
        hidden = [cell for cell in board.cells if cell.state is CellState.HIDDEN]
        if not hidden:
            self._clear_result()
            self.results_hint.setText("The board has no hidden cells.")
            _set_tone(
                self.status_label,
                "The board is complete; there is nothing left to solve.",
                "success",
            )
            return
        bet, reward = self._valid_money_inputs()
        try:
            analysis = analyze_live_board(
                board,
                bet=bet,
                current_reward=reward,
                strategy=self.selected_strategy,
            )
        except (SolverError, ValueError) as exc:
            self._clear_result()
            _set_tone(self.status_label, f"Could not solve the board: {exc}", "warning")
            return
        self._analysis = analysis
        self._populate_analysis(analysis, hidden)
        self._refresh_cashout_hint()

    def _open_screenshot(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Open live screenshot",
            "",
            IMAGE_FILTER,
        )
        if path:
            self.load_screenshot(Path(path))

    def _paste_screenshot(self) -> None:
        image = QGuiApplication.clipboard().image()
        if image.isNull():
            _set_tone(
                self.detection_label,
                "The clipboard does not contain an image.",
                "warning",
            )
            return
        self.load_image_array(_qimage_to_array(image), source="clipboard")

    def _detect_again(self) -> None:
        if self._image is None:
            _set_tone(
                self.detection_label,
                "No screenshot to detect. Paste or open one first.",
                "warning",
            )
            return
        self._detect("current screenshot")

    def _detect(self, source: str) -> None:
        if self._image is None:
            return
        try:
            observation = detect_live_board(self._image)
        except ValueError as exc:
            self._observation = None
            _set_tone(
                self.detection_label,
                f"Could not read the screenshot from {source}: {exc}",
                "error",
            )
            return
        if observation is None:
            self._observation = None
            _set_tone(
                self.detection_label,
                "No full 4x7 live board found; edit the board by hand.",
                "warning",
            )
            return
        self._observation = observation
        self.board_editor.select(None)
        self.board_editor.set_board(observation.to_board())
        self._reset_cell_editor()
        self._clear_result("Detected board ready. Press Solve.")
        self._show_detection(observation)
        self._schedule_auto_solve()

    def _show_detection(self, observation: LiveBoardObservation) -> None:
        opened = sum(cell.opened for cell in observation.cells)
        left, top, right, bottom = observation.bounds
        text = (
            f"Detected {opened} opened cell(s). Bounds ({left}, {top}, {right}, {bottom}), "
            f"confidence {observation.confidence:.0%}."
        )
        if observation.warnings:
            shown = [
                warning if len(warning) <= WARNING_CHARS else f"{warning[: WARNING_CHARS - 3]}…"
                for warning in observation.warnings[:WARNING_LIMIT]
            ]
            text += " Warnings: " + "; ".join(shown)
            if len(observation.warnings) > WARNING_LIMIT:
                text += f"; and {len(observation.warnings) - WARNING_LIMIT} more"
            _set_tone(self.detection_label, text, "warning")
            self.detection_label.setToolTip("\n".join(observation.warnings))
            return
        _set_tone(self.detection_label, text, "success")
        self.detection_label.setToolTip("")

    def _on_cell_selected(self, col: int, row: int) -> None:
        board = self.board_editor.board()
        if board is None:
            return
        coord = CellCoord(col=col, row=row)
        self._selected_coord = coord
        cell = board.get_cell(coord)
        self.coord_label.setText(f"Cell {_format_coord(coord)}")
        self.number_spin.setValue(0 if cell.adjacent_mines is None else cell.adjacent_mines)
        self.set_opened_button.setEnabled(True)
        self.set_hidden_button.setEnabled(True)
        _set_tone(
            self.edit_status_label,
            "Choose a number, then set the cell opened or hidden.",
            "muted",
        )

    def _set_opened(self) -> None:
        coord = self._selected_coord
        board = self.board_editor.board()
        if coord is None or board is None:
            _set_tone(self.edit_status_label, "Select a cell first.", "warning")
            return
        existing = board.get_cell(coord)
        reward = existing.reward if existing.reward is not None else RewardType.MONEY_BAG
        number = self.number_spin.value()
        cell = Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=number,
            reward=reward,
        )
        if not self.board_editor.set_cell(cell):
            _set_tone(self.edit_status_label, "The board is read-only.", "error")
            return
        self._clear_result("Board changed. Solve again.")
        self._schedule_auto_solve()
        _set_tone(
            self.edit_status_label,
            f"Cell {_format_coord(coord)} set opened with {number}.",
            "success",
        )

    def _set_hidden(self) -> None:
        coord = self._selected_coord
        board = self.board_editor.board()
        if coord is None or board is None:
            _set_tone(self.edit_status_label, "Select a cell first.", "warning")
            return
        cell = Cell(coord=coord, state=CellState.HIDDEN)
        if not self.board_editor.set_cell(cell):
            _set_tone(self.edit_status_label, "The board is read-only.", "error")
            return
        self._clear_result("Board changed. Solve again.")
        self._schedule_auto_solve()
        _set_tone(
            self.edit_status_label,
            f"Cell {_format_coord(coord)} set hidden.",
            "success",
        )

    def _populate_analysis(self, analysis: LiveAnalysis, hidden: list[Cell]) -> None:
        self.best_click_value.setText(
            "—" if analysis.best_click is None else _format_coord(analysis.best_click)
        )
        self.survival_value.setText(
            "—" if analysis.best_survival is None else f"{analysis.best_survival * 100:.1f}%"
        )
        self.safe_value.setText(str(analysis.safe_count))
        self.mine_value.setText(str(analysis.mine_count))
        method_label = METHOD_LABELS[analysis.method]
        self.method_value.setText(method_label)
        self.samples_value.setText(str(analysis.sample_count))
        self.elapsed_value.setText(f"{analysis.elapsed_ms:.1f} ms")

        self.board_editor.set_probabilities(analysis.probabilities)
        self.board_editor.set_best_click(analysis.best_click)

        ordered = sorted(
            hidden,
            key=lambda cell: (
                -analysis.probabilities.get(cell.coord, 0.0),
                cell.coord.index,
            ),
        )
        self.results_table.setRowCount(0)
        best_row: int | None = None
        for cell in ordered:
            probability = analysis.probabilities.get(cell.coord)
            if probability is None:
                continue
            row = self.results_table.rowCount()
            if cell.coord == analysis.best_click:
                status = "Best"
                best_row = row
            elif probability < SAFE_PROBABILITY_THRESHOLD:
                status = "Likely safe"
            else:
                status = "Likely mine"
            values = (
                _format_coord(cell.coord),
                f"{probability * 100:.1f}%",
                f"{(1.0 - probability) * 100:.1f}%",
                status,
            )
            self.results_table.insertRow(row)
            for column, value in enumerate(values):
                self.results_table.setItem(row, column, QTableWidgetItem(value))
        if best_row is not None:
            self.results_table.selectRow(best_row)
            item = self.results_table.item(best_row, 0)
            if item is not None:
                self.results_table.scrollToItem(
                    item,
                    QAbstractItemView.ScrollHint.PositionAtCenter,
                )

        self.results_hint.setText(
            f"{len(ordered)} hidden cell(s) sorted by mine probability, highest first. "
            "H8 probabilities are approximate."
        )
        if analysis.safe_count:
            _set_tone(
                self.status_label,
                f"Solved with {method_label} in {analysis.elapsed_ms:.1f} ms; "
                f"{analysis.safe_count} likely safe cell(s).",
                "success",
            )
        else:
            _set_tone(
                self.status_label,
                f"Solved with {method_label} in {analysis.elapsed_ms:.1f} ms. "
                "No cell is below 50% mine probability.",
                "warning",
            )

    def _on_auto_solve_toggled(self, checked: bool) -> None:
        if not checked:
            self._auto_timer.stop()
            return
        self._schedule_auto_solve()

    def _schedule_auto_solve(self) -> None:
        if not self.auto_solve_checkbox.isChecked():
            return
        if not self._has_solvable_board():
            return
        self._auto_timer.start()

    def _has_solvable_board(self) -> bool:
        board = self.board_editor.board()
        if board is None:
            return False
        has_hidden = any(cell.state is CellState.HIDDEN for cell in board.cells)
        has_opened = any(cell.state is CellState.REVEALED for cell in board.cells)
        return has_hidden and has_opened

    def _valid_money_inputs(self) -> tuple[Decimal | None, Decimal | None]:
        bet, bet_error = _parse_optional_money(self.bet_input.text())
        reward, reward_error = _parse_optional_money(self.reward_input.text())
        if bet_error is not None:
            bet = None
        if reward_error is not None:
            reward = None
        return bet, reward

    def _on_money_changed(self) -> None:
        self._refresh_cashout_hint()

    def _refresh_cashout_hint(self) -> None:
        bet, bet_error = _parse_optional_money(self.bet_input.text())
        reward, reward_error = _parse_optional_money(self.reward_input.text())
        errors = [error for error in (bet_error, reward_error) if error is not None]
        if errors:
            _set_tone(self.money_status_label, "; ".join(errors), "warning")
        elif bet is None and reward is None:
            _set_tone(
                self.money_status_label,
                "Enter both a bet and the current reward to compare cashing out with the "
                "best click.",
                "muted",
            )
        elif bet is None or reward is None:
            _set_tone(
                self.money_status_label,
                "Enter both a bet and the current reward for a cash-out hint.",
                "muted",
            )
        else:
            _set_tone(self.money_status_label, "Amounts are valid.", "success")

        if self._analysis is None:
            _set_tone(
                self.cashout_hint_label,
                "Solve the board to see a cash-out hint.",
                "muted",
            )
            return

        hint = cash_out_hint(
            bet=bet,
            current_reward=reward,
            best_survival=self._analysis.best_survival,
            perfect_probability=self._analysis.perfect_probability,
        )
        if hint is None:
            _set_tone(
                self.cashout_hint_label,
                "A cash-out hint needs a positive bet and current reward.",
                "muted",
            )
            return
        _set_tone(self.cashout_hint_label, _cashout_text(hint, self._analysis), _cashout_tone(hint))

    def _reset_board(self) -> None:
        self.board_editor.select(None)
        self.board_editor.set_board(_empty_board())
        self._reset_cell_editor()
        self._clear_result()

    def _reset_cell_editor(self) -> None:
        self._selected_coord = None
        self.coord_label.setText("Select a cell to edit it.")
        self.number_spin.setValue(0)
        self.set_opened_button.setEnabled(False)
        self.set_hidden_button.setEnabled(False)
        _set_tone(self.edit_status_label, "No cell selected.", "muted")

    def _clear_result(self, message: str = "Ready to solve.") -> None:
        self._analysis = None
        for label in (
            self.best_click_value,
            self.survival_value,
            self.safe_value,
            self.mine_value,
            self.method_value,
            self.samples_value,
            self.elapsed_value,
        ):
            label.setText("—")
        self.board_editor.clear_probabilities()
        self.results_table.setRowCount(0)
        self.results_hint.setText("Solve the board to see hidden-cell probabilities.")
        _set_tone(self.status_label, message, "muted")
        self._refresh_cashout_hint()
