"""Custom painted 4x7 board with selection, optional editing, and solver overlay."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from niko_sweeper.domain.board import BOARD_COLS, BOARD_ROWS, Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.ui.theme import DARK_TOKENS, ThemeTokens

PREFERRED_CELL_SIZE = 46
MIN_CELL_SIZE = 22
CELL_GAP = 6
BOARD_MARGIN = 12
CORNER_RADIUS = 6
SELECTION_WIDTH = 2.5
BEST_CLICK_WIDTH = 3.0
OVERLAY_FONT_FRACTION = 0.17


class BoardEditor(QWidget):
    """Paint a complete board and route cell selection to the review editor.

    The widget is presentation-only: it never changes a cell by itself. The Review screen
    builds a validated :class:`~niko_sweeper.domain.board.Cell` and calls :meth:`set_cell`;
    the Games screen keeps the widget read-only.

    Signals:
        cellSelected: Emitted with ``(col, row)`` when a cell is selected.
    """

    cellSelected = Signal(int, int)

    def __init__(
        self,
        *,
        read_only: bool = False,
        blank_zero: bool = False,
        cell_aspect: float = 1.0,
        tokens: ThemeTokens = DARK_TOKENS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if cell_aspect <= 0.0:
            raise ValueError("cell_aspect must be positive")
        self._tokens = tokens
        self._read_only = read_only
        # The live game draws zero as an empty cell; the manual editor keeps "0" visible so a
        # reviewer can distinguish a read zero from an unread number.
        self._blank_zero = blank_zero
        # The in-game cells are wider than tall; the overlay uses that aspect to stay compact.
        # The manual editor keeps square cells.
        self._cell_aspect = cell_aspect
        self._board: Board | None = None
        self._selected: CellCoord | None = None
        self._probabilities: dict[CellCoord, float] = {}
        self._best_click: CellCoord | None = None
        self.setMinimumSize(self._preferred_size())
        self.setToolTip("Click a cell to inspect or edit it.")

    @property
    def read_only(self) -> bool:
        """Return whether cell edits are ignored."""
        return self._read_only

    @property
    def blank_zero(self) -> bool:
        """Return whether a detected zero number is painted as an empty cell."""
        return self._blank_zero

    @property
    def cell_aspect(self) -> float:
        """Return the cell height-to-width ratio used by the painter."""
        return self._cell_aspect

    @property
    def selected_coord(self) -> CellCoord | None:
        """Return the selected coordinate, if any."""
        return self._selected

    @property
    def theme_tokens(self) -> ThemeTokens:
        """Return the palette currently used to paint the board."""
        return self._tokens

    def board(self) -> Board | None:
        """Return the board currently displayed."""
        return self._board

    @property
    def probabilities(self) -> dict[CellCoord, float]:
        """Return a copy of the current hidden-cell mine probabilities."""
        return dict(self._probabilities)

    @property
    def best_click(self) -> CellCoord | None:
        """Return the highlighted best click, if any."""
        return self._best_click

    def set_board(self, board: Board | None) -> None:
        """Show ``board`` and drop any overlay that belonged to the previous board."""
        self._board = board
        self._probabilities.clear()
        self._best_click = None
        if board is None:
            self._selected = None
        self.update()

    def set_probabilities(self, probabilities: dict[CellCoord, float]) -> None:
        """Overlay mine probabilities on hidden cells.

        Args:
            probabilities: Mapping from coordinate to mine probability in ``0..1``. Values for
                opened cells are accepted but never painted.

        Raises:
            ValueError: If a probability is not finite or outside ``0..1``.
        """
        for probability in probabilities.values():
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("probabilities must be finite and within 0..1")
        self._probabilities = dict(probabilities)
        self.update()

    def clear_probabilities(self) -> None:
        """Remove every probability and the best-click highlight."""
        self._probabilities.clear()
        self._best_click = None
        self.update()

    def set_best_click(self, coord: CellCoord | None) -> None:
        """Highlight ``coord`` as the solver's recommended click."""
        self._best_click = coord
        self.update()

    def set_read_only(self, read_only: bool) -> None:
        """Enable or disable cell edits."""
        self._read_only = read_only

    def set_tokens(self, tokens: ThemeTokens) -> None:
        """Use a different theme palette."""
        self._tokens = tokens
        self.update()

    def select(self, coord: CellCoord | None) -> None:
        """Select ``coord`` and emit :attr:`cellSelected` when a board is loaded."""
        self._selected = coord
        self.update()
        if coord is not None and self._board is not None:
            self.cellSelected.emit(coord.col, coord.row)

    def set_cell(self, cell: Cell) -> bool:
        """Replace one cell with a validated instance.

        Returns:
            ``True`` when the cell was replaced; ``False`` for a read-only widget, a missing
            board, or a coordinate the board does not contain.
        """
        if self._read_only or self._board is None:
            return False
        try:
            self._board.get_cell(cell.coord)
        except KeyError:
            return False
        cells = list(self._board.cells)
        cells[cell.coord.index] = cell
        self._board = Board(cells=tuple(cells))
        self._probabilities.clear()
        self._best_click = None
        self.update()
        return True

    def sizeHint(self) -> QSize:
        return self._preferred_size()

    def _preferred_size(self) -> QSize:
        cell_height = PREFERRED_CELL_SIZE * self._cell_aspect
        width = BOARD_COLS * PREFERRED_CELL_SIZE + (BOARD_COLS - 1) * CELL_GAP
        height = BOARD_ROWS * cell_height + (BOARD_ROWS - 1) * CELL_GAP
        return QSize(width + 2 * BOARD_MARGIN, round(height) + 2 * BOARD_MARGIN)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(self._tokens.background))
        if self._board is None:
            painter.setPen(QColor(self._tokens.text_muted))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No board loaded")
            return

        for coord in all_coords():
            self._paint_cell(painter, self._board.get_cell(coord))

    def _paint_cell(self, painter: QPainter, cell: Cell) -> None:
        rect = self._rect_for(cell.coord)
        fill, border = self._cell_colors(cell)
        painter.setBrush(QColor(fill))
        painter.setPen(QPen(QColor(border), 1.0))
        painter.drawRoundedRect(rect, CORNER_RADIUS, CORNER_RADIUS)

        text_color = QColor(self._tokens.background)
        if cell.reward is not None:
            painter.setFont(self._glyph_font(rect, size_fraction=0.20))
            painter.setPen(text_color)
            glyph = "M" if cell.reward is RewardType.MONEY_BAG else "D"
            painter.drawText(
                rect.adjusted(5.0, 0.0, -5.0, -4.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                glyph,
            )

        if cell.adjacent_mines is not None and not (self._blank_zero and cell.adjacent_mines == 0):
            painter.setFont(self._glyph_font(rect, size_fraction=0.38))
            painter.setPen(text_color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(cell.adjacent_mines))

        if cell.state is CellState.HIDDEN:
            self._paint_probability_overlay(painter, rect, cell.coord)

        if self._best_click == cell.coord:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(self._tokens.warning), BEST_CLICK_WIDTH))
            painter.drawRoundedRect(
                rect.adjusted(3.5, 3.5, -3.5, -3.5),
                CORNER_RADIUS,
                CORNER_RADIUS,
            )

        if self._selected == cell.coord:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(self._tokens.primary), SELECTION_WIDTH))
            painter.drawRoundedRect(
                rect.adjusted(1.5, 1.5, -1.5, -1.5),
                CORNER_RADIUS,
                CORNER_RADIUS,
            )

    def _paint_probability_overlay(
        self,
        painter: QPainter,
        rect: QRectF,
        coord: CellCoord,
    ) -> None:
        probability = self._probabilities.get(coord)
        if probability is None:
            return
        safe = max(0.0, min(1.0, 1.0 - probability))
        bomb = max(0.0, min(1.0, probability))
        top = QRectF(
            rect.left(), rect.top() + rect.height() * 0.12, rect.width(), rect.height() * 0.36
        )
        bottom = QRectF(
            rect.left(),
            rect.top() + rect.height() * 0.52,
            rect.width(),
            rect.height() * 0.36,
        )
        painter.setFont(self._glyph_font(rect, size_fraction=OVERLAY_FONT_FRACTION))
        painter.setPen(QColor(self._tokens.success))
        painter.drawText(top, Qt.AlignmentFlag.AlignCenter, f"S {round(safe * 100)}%")
        painter.setPen(QColor(self._tokens.error))
        painter.drawText(bottom, Qt.AlignmentFlag.AlignCenter, f"B {round(bomb * 100)}%")

    def _cell_colors(self, cell: Cell) -> tuple[str, str]:
        if cell.state is CellState.BOMB:
            return self._tokens.error, self._tokens.error
        if cell.state is CellState.REVEALED:
            return self._tokens.success, self._tokens.success
        if cell.state is CellState.POST_LOSS:
            return self._tokens.text_muted, self._tokens.text_muted
        return self._tokens.surface_alt, self._tokens.border

    @staticmethod
    def _glyph_font(rect: QRectF, *, size_fraction: float) -> QFont:
        font = QFont()
        font.setPointSizeF(max(7.0, rect.height() * size_fraction))
        font.setBold(True)
        return font

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() is Qt.MouseButton.LeftButton:
            coord = self._coord_at(event.position())
            if coord is not None:
                self.select(coord)
                return
        super().mousePressEvent(event)

    def _coord_at(self, point: QPointF) -> CellCoord | None:
        if self._board is None:
            return None
        for coord in all_coords():
            if self._rect_for(coord).contains(point):
                return coord
        return None

    def _rect_for(self, coord: CellCoord) -> QRectF:
        cell_width, cell_height, origin_x, origin_y = self._geometry()
        left = origin_x + coord.col * (cell_width + CELL_GAP)
        top = origin_y + coord.row * (cell_height + CELL_GAP)
        return QRectF(left, top, cell_width, cell_height)

    def _geometry(self) -> tuple[float, float, float, float]:
        available_width = self.width() - 2 * BOARD_MARGIN - (BOARD_COLS - 1) * CELL_GAP
        available_height = self.height() - 2 * BOARD_MARGIN - (BOARD_ROWS - 1) * CELL_GAP
        cell_width = max(
            MIN_CELL_SIZE,
            min(
                available_width / BOARD_COLS,
                available_height / (BOARD_ROWS * self._cell_aspect),
            ),
        )
        cell_height = cell_width * self._cell_aspect
        board_width = BOARD_COLS * cell_width + (BOARD_COLS - 1) * CELL_GAP
        board_height = BOARD_ROWS * cell_height + (BOARD_ROWS - 1) * CELL_GAP
        return (
            cell_width,
            cell_height,
            (self.width() - board_width) / 2,
            (self.height() - board_height) / 2,
        )
