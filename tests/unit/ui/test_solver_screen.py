from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QImage
from pytestqt.qtbot import QtBot

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.screens.solver import AUTO_SOLVE_DELAY_MS, SolverScreen

pytestmark = pytest.mark.ui
AUTO_SOLVE_WAIT_MS = AUTO_SOLVE_DELAY_MS + 150

IMAGE_WIDTH = 370
IMAGE_HEIGHT = 493
CELL_WIDTH = 60
CELL_HEIGHT = 32
CELL_X_ORIGINS = (42, 110, 178, 246)
CELL_Y_ORIGINS = (96, 136, 176, 216, 256, 296, 336)

BACKGROUND = (57, 58, 65)
HIDDEN = (68, 69, 76)
GREEN = (38, 101, 74)


def _make_live_image(opened: set[tuple[int, int]]) -> np.ndarray:
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BACKGROUND, dtype=np.uint8)
    for row in range(7):
        for col in range(4):
            fill = GREEN if (col, row) in opened else HIDDEN
            x = CELL_X_ORIGINS[col]
            y = CELL_Y_ORIGINS[row]
            image[y : y + CELL_HEIGHT, x : x + CELL_WIDTH] = fill
    return image


def _qimage(image: np.ndarray) -> QImage:
    contiguous = np.ascontiguousarray(image, dtype=np.uint8)
    return QImage(
        contiguous.data,
        contiguous.shape[1],
        contiguous.shape[0],
        int(contiguous.strides[0]),
        QImage.Format.Format_RGB888,
    ).copy()


def _board_with_zeroes() -> Board:
    zero_coords = {(0, 6), (0, 5), (1, 5)}
    cells = []
    for coord in all_coords():
        if (coord.col, coord.row) in zero_coords:
            cells.append(
                Cell(
                    coord=coord,
                    state=CellState.REVEALED,
                    adjacent_mines=0,
                    reward=RewardType.MONEY_BAG,
                )
            )
        else:
            cells.append(Cell(coord=coord, state=CellState.HIDDEN))
    return Board(cells=tuple(cells))


def test_screen_starts_with_an_empty_hidden_board(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)

    board = screen.board_editor.board()
    assert board is not None
    assert len(board.cells) == 28
    assert all(cell.state is CellState.HIDDEN for cell in board.cells)
    assert screen.solve_button.isEnabled()
    assert screen.result is None
    assert screen.results_table.rowCount() == 0
    assert "Paste or open" in screen.preview.text()


def test_load_image_array_detects_opened_cells(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    image = _make_live_image({(0, 6), (0, 5), (1, 5), (2, 2)})

    screen.load_image_array(image, source="synthetic")

    board = screen.board_editor.board()
    assert board is not None
    assert len(board.cells) == 28
    opened = [cell for cell in board.cells if cell.state is CellState.REVEALED]
    assert len(opened) == 4
    assert screen.observation is not None
    assert screen.preview.source_pixmap is not None
    assert not screen.preview.source_pixmap.isNull()
    assert "Detected 4 opened cell(s)" in screen.detection_label.text()
    assert "Bounds" in screen.detection_label.text()


def test_load_screenshot_round_trips_through_qimage(
    app_context: AppContext,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    path = tmp_path / "live.png"
    assert _qimage(_make_live_image({(0, 6), (0, 5), (1, 5)})).save(str(path))

    screen.load_screenshot(path)

    board = screen.board_editor.board()
    assert board is not None
    opened = [cell for cell in board.cells if cell.state is CellState.REVEALED]
    assert len(opened) == 3


def test_manual_cell_editing_sets_number_reward_and_hidden_state(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    coord = CellCoord(col=2, row=3)

    screen.board_editor.select(coord)

    assert screen.coord_label.text() == "Cell (2, 3)"
    assert screen.number_spin.value() == 0
    assert screen.set_opened_button.isEnabled()
    assert screen.set_hidden_button.isEnabled()

    screen.number_spin.setValue(2)
    screen.set_opened_button.click()

    board = screen.board_editor.board()
    assert board is not None
    opened = board.get_cell(coord)
    assert opened.state is CellState.REVEALED
    assert opened.adjacent_mines == 2
    assert opened.reward is RewardType.MONEY_BAG

    screen.set_hidden_button.click()

    board = screen.board_editor.board()
    assert board is not None
    hidden = board.get_cell(coord)
    assert hidden.state is CellState.HIDDEN
    assert hidden.adjacent_mines is None
    assert hidden.reward is None


def test_manual_edit_preserves_a_detected_reward(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    coord = CellCoord(col=1, row=1)
    diamond = Cell(
        coord=coord,
        state=CellState.REVEALED,
        adjacent_mines=1,
        reward=RewardType.DIAMOND,
    )
    board = _board_with_zeroes()
    cells = list(board.cells)
    cells[coord.index] = diamond
    screen.board_editor.set_board(Board(cells=tuple(cells)))

    screen.board_editor.select(coord)
    screen.number_spin.setValue(2)
    screen.set_opened_button.click()

    board = screen.board_editor.board()
    assert board is not None
    edited = board.get_cell(coord)
    assert edited.reward is RewardType.DIAMOND
    assert edited.adjacent_mines == 2


def test_solve_current_populates_summary_and_table(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.board_editor.set_board(_board_with_zeroes())

    screen.solve_current()

    result = screen.result
    assert result is not None
    assert result.method == "h6_mcmc"
    assert result.sample_count > 0
    assert screen.safe_value.text() == str(result.safe_count)
    assert screen.best_click_value.text().startswith("(")
    assert screen.method_value.text() == "H6 MCMC"
    assert screen.results_table.rowCount() > 0
    assert "safe cell(s)" in screen.status_label.text()
    assert screen.status_label.property("tone") == "success"


def test_edit_clears_a_previous_solve_result(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.board_editor.set_board(_board_with_zeroes())
    screen.solve_current()
    assert screen.result is not None
    assert screen.results_table.rowCount() > 0

    coord = CellCoord(col=3, row=0)
    screen.board_editor.select(coord)
    screen.number_spin.setValue(1)
    screen.set_opened_button.click()

    assert screen.result is None
    assert screen.results_table.rowCount() == 0
    assert screen.best_click_value.text() == "—"
    assert "Solve again" in screen.status_label.text()


def test_bad_image_keeps_the_manual_board_and_warns(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    coord = CellCoord(col=1, row=1)
    screen.board_editor.select(coord)
    screen.number_spin.setValue(1)
    screen.set_opened_button.click()
    manual_board = screen.board_editor.board()
    assert manual_board is not None
    assert manual_board.get_cell(coord).state is CellState.REVEALED

    screen.load_image_array(np.full((20, 20, 3), 255, dtype=np.uint8))

    assert screen.observation is None
    assert screen.board_editor.board() == manual_board
    assert screen.detection_label.property("tone") == "warning"
    assert "No full 4x7 live board found" in screen.detection_label.text()


def test_clear_resets_image_board_and_result(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.load_image_array(_make_live_image({(0, 6), (0, 5), (1, 5)}))
    assert screen.observation is not None
    screen.solve_current()
    assert screen.result is not None

    screen.clear()

    board = screen.board_editor.board()
    assert board is not None
    assert all(cell.state is CellState.HIDDEN for cell in board.cells)
    assert screen.observation is None
    assert screen.result is None
    assert screen.results_table.rowCount() == 0
    assert screen.preview.source_pixmap is None
    assert "No screenshot loaded" in screen.detection_label.text()


def test_solve_populates_the_board_overlay(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.board_editor.set_board(_board_with_zeroes())

    screen.solve_current()

    result = screen.result
    assert result is not None
    assert result.best_click is not None
    assert screen.board_editor.probabilities == result.probabilities
    assert screen.board_editor.best_click == result.best_click
    assert result.best_click in screen.board_editor.probabilities


def test_auto_solve_runs_after_detection(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.auto_solve_checkbox.setChecked(True)

    screen.load_image_array(_make_live_image({(0, 6), (0, 5), (1, 5)}))

    qtbot.waitUntil(lambda: screen.result is not None, timeout=5_000)
    result = screen.result
    assert result is not None
    assert result.method == "h6_mcmc"
    assert screen.board_editor.probabilities


def test_auto_solve_runs_after_a_board_edit(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.auto_solve_checkbox.setChecked(True)
    screen.board_editor.set_board(_board_with_zeroes())
    screen.solve_current()
    assert screen.result is not None

    coord = next(
        cell.coord for cell in screen.board_editor.board().cells if cell.state is CellState.HIDDEN
    )
    screen.board_editor.select(coord)
    screen.number_spin.setValue(0)
    screen.set_opened_button.click()

    assert screen.result is None
    assert screen.board_editor.probabilities == {}
    qtbot.waitUntil(lambda: screen.result is not None, timeout=5_000)
    assert screen.board_editor.probabilities


def test_auto_solve_off_does_not_solve_after_an_edit(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    assert screen.auto_solve_checkbox.isChecked() is False
    screen.board_editor.set_board(_board_with_zeroes())
    coord = CellCoord(col=3, row=0)

    screen.board_editor.select(coord)
    screen.number_spin.setValue(1)
    screen.set_opened_button.click()
    qtbot.wait(AUTO_SOLVE_WAIT_MS)

    assert screen.result is None
    assert screen.board_editor.probabilities == {}


def test_money_fields_show_a_cash_out_hint(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.board_editor.set_board(_board_with_zeroes())
    screen.solve_current()

    assert "cash-out hint" in screen.cashout_hint_label.text().lower()

    screen.bet_input.setText("1000")
    screen.reward_input.setText("1000000")
    assert "Cash out now" in screen.cashout_hint_label.text()
    assert screen.cashout_hint_label.property("tone") == "success"

    screen.reward_input.setText("1")
    assert "click" in screen.cashout_hint_label.text().lower()
    assert screen.cashout_hint_label.property("tone") == "warning"


def test_money_fields_validate_and_do_not_crash(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_input.setText("not money")
    screen.reward_input.setText("-5")

    assert screen.money_status_label.property("tone") == "warning"
    assert "decimal" in screen.money_status_label.text().lower()
    assert screen.result is None


def test_edit_clears_the_overlay_and_result(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.board_editor.set_board(_board_with_zeroes())
    screen.solve_current()
    assert screen.result is not None
    assert screen.board_editor.probabilities

    coord = next(
        cell.coord for cell in screen.board_editor.board().cells if cell.state is CellState.HIDDEN
    )
    screen.board_editor.select(coord)
    screen.number_spin.setValue(0)
    screen.set_opened_button.click()

    assert screen.result is None
    assert screen.board_editor.probabilities == {}
    assert screen.board_editor.best_click is None
