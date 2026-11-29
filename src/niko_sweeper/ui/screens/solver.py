"""Live solver screen: detect a screenshot, correct the board, and solve it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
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
from niko_sweeper.solver import SolveRequest, SolverError, SolveResult, solve
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.widgets.board_editor import BoardEditor
from niko_sweeper.ui.widgets.frame_preview import FramePreview

PREVIEW_PLACEHOLDER = "Paste or open a live screenshot."
RESULT_COLUMNS = ("Cell", "Mine %", "Safe %", "Status")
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
    """

    def __init__(self, context: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.context = context
        self._image: np.ndarray | None = None
        self._observation: LiveBoardObservation | None = None
        self._selected_coord: CellCoord | None = None
        self._result: SolveResult | None = None
        self._build_ui()
        self._reset_board()
        _set_tone(self.detection_label, "No screenshot loaded.", "muted")

    @property
    def observation(self) -> LiveBoardObservation | None:
        """Return the most recent successful detection, if any."""
        return self._observation

    @property
    def result(self) -> SolveResult | None:
        """Return the most recent solve result, if any."""
        return self._result

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Live solver")
        title.setObjectName("Title")
        layout.addWidget(title)

        subtitle = QLabel(
            "Current hardened rules: no flood fill, the first click opens three clear cells, "
            "and safe numbers are 0/1/2 (0 shows no digit, 1 is blue, 2 is purple; an old "
            "version may show a red 3). The solver combines the visible numbers with a uniform "
            "8/9-mine prior."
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

    def _build_result_card(self) -> QWidget:
        card, layout = _card()
        heading = QLabel("Solve")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        self.solve_button = QPushButton("Solve")
        self.solve_button.setObjectName("PrimaryButton")
        self.solve_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.solve_button.clicked.connect(self.solve_current)
        layout.addWidget(self.solve_button)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        self.best_click_value = self._add_metric(grid, 0, "Best click")
        self.survival_value = self._add_metric(grid, 1, "Best survival")
        self.safe_value = self._add_metric(grid, 2, "Safe cells")
        self.mine_value = self._add_metric(grid, 3, "Mine cells")
        self.method_value = self._add_metric(grid, 4, "Method")
        self.feasible_value = self._add_metric(grid, 5, "Feasible mines")
        self.elapsed_value = self._add_metric(grid, 6, "Elapsed")
        layout.addLayout(grid)

        self.status_label = QLabel("Ready to solve.")
        self.status_label.setProperty("tone", "muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.results_hint = QLabel("Solve the board to see hidden-cell probabilities.")
        self.results_hint.setProperty("tone", "muted")
        self.results_hint.setWordWrap(True)
        layout.addWidget(self.results_hint)

        self.results_table = QTableWidget(0, len(RESULT_COLUMNS))
        self.results_table.setHorizontalHeaderLabels(list(RESULT_COLUMNS))
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.verticalHeader().setVisible(False)
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(RESULT_COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.results_table, 1)
        return card

    @staticmethod
    def _add_metric(grid: QGridLayout, row: int, caption: str) -> QLabel:
        label = QLabel(caption)
        label.setProperty("tone", "muted")
        grid.addWidget(label, row, 0)
        value = QLabel("—")
        value.setWordWrap(True)
        font = value.font()
        font.setBold(True)
        value.setFont(font)
        grid.addWidget(value, row, 1)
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
        self._image = None
        self._observation = None
        self.preview.set_placeholder(PREVIEW_PLACEHOLDER)
        self._reset_board()
        _set_tone(self.detection_label, "No screenshot loaded.", "muted")

    def solve_current(self) -> None:
        """Solve the board currently shown in the editor and display the result."""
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
        try:
            result = solve(SolveRequest(board=board, mine_prior=(0.5, 0.5)))
        except (SolverError, ValueError) as exc:
            self._clear_result()
            _set_tone(self.status_label, f"Could not solve the board: {exc}", "warning")
            return
        self._result = result
        self._populate_result(result, hidden)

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
        _set_tone(
            self.edit_status_label,
            f"Cell {_format_coord(coord)} set hidden.",
            "success",
        )

    def _populate_result(self, result: SolveResult, hidden: list[Cell]) -> None:
        self.best_click_value.setText(
            "—" if result.best_click is None else _format_coord(result.best_click)
        )
        self.survival_value.setText(
            "—"
            if result.best_click_survival is None
            else f"{result.best_click_survival * 100:.1f}%"
        )
        self.safe_value.setText(str(len(result.safe_cells)))
        self.mine_value.setText(str(len(result.mine_cells)))
        self.method_value.setText("Exact" if result.method == "exact" else "Monte Carlo")
        self.feasible_value.setText(
            ", ".join(str(count) for count in result.feasible_mine_counts) or "—"
        )
        self.elapsed_value.setText(f"{result.elapsed_ms:.1f} ms")

        ordered = sorted(
            hidden,
            key=lambda cell: (
                -result.probabilities.get(cell.coord, 0.0),
                cell.coord.index,
            ),
        )
        self.results_table.setRowCount(0)
        best_row: int | None = None
        for cell in ordered:
            probability = result.probabilities.get(cell.coord)
            if probability is None:
                continue
            row = self.results_table.rowCount()
            if cell.coord == result.best_click:
                status = "Best"
                best_row = row
            elif probability == 0.0:
                status = "Safe"
            elif probability == 1.0:
                status = "Mine"
            else:
                status = ""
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
            f"{len(ordered)} hidden cell(s) sorted by mine probability, highest first."
        )
        if result.safe_cells:
            _set_tone(
                self.status_label,
                f"Solved with {self.method_value.text()} in {result.elapsed_ms:.1f} ms; "
                f"{len(result.safe_cells)} safe cell(s).",
                "success",
            )
        else:
            _set_tone(
                self.status_label,
                f"Solved with {self.method_value.text()} in {result.elapsed_ms:.1f} ms. "
                "No guaranteed safe click.",
                "warning",
            )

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
        self._result = None
        for label in (
            self.best_click_value,
            self.survival_value,
            self.safe_value,
            self.mine_value,
            self.method_value,
            self.feasible_value,
            self.elapsed_value,
        ):
            label.setText("—")
        self.results_table.setRowCount(0)
        self.results_hint.setText("Solve the board to see hidden-cell probabilities.")
        _set_tone(self.status_label, message, "muted")
