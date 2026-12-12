from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QLabel
from pytestqt.qtbot import QtBot

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.live_analysis import (
    DEFAULT_LIVE_STRATEGY,
    LIVE_STRATEGIES,
    LiveAnalysis,
    LiveStrategy,
)
from niko_sweeper.ui.live_session import LIVE_SESSION_FILENAME, LiveSessionAction
from niko_sweeper.ui.screens import solver as solver_module
from niko_sweeper.ui.screens.session import SessionScreen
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


def test_screen_copy_describes_the_h8_mixed_rules(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)

    labels = [label.text() for label in screen.findChildren(QLabel)]
    assert any("H8-aware" in text for text in labels)
    assert any("mixed 8/9" in text for text in labels)
    assert any("3 is possible" in text for text in labels)
    assert any("no flood fill" in text for text in labels)
    assert not any("H6" in text for text in labels)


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
    assert result.method == "h8_mcmc"
    assert result.sample_count > 0
    assert screen.safe_value.text() == str(result.safe_count)
    assert screen.best_click_value.text().startswith("(")
    assert screen.method_value.text() == "H8 MCMC"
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
    assert result.method == "h8_mcmc"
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
    assert screen.cashout_hint_label.height() >= (
        screen.cashout_hint_label.fontMetrics().lineSpacing() * 3
    )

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


def _select_outcome(screen: SolverScreen, action: LiveSessionAction) -> None:
    for index in range(screen.completed_outcome_combo.count()):
        if screen.completed_outcome_combo.itemData(index) == action:
            screen.completed_outcome_combo.setCurrentIndex(index)
            return
    raise AssertionError(f"outcome {action!r} is not in the combo")


def _sent_entries(context: AppContext):
    return SessionScreen(context).store.load()


def test_set_bomb_fills_outcome_and_zero_payout(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)

    screen.set_bomb_button.click()

    assert screen.completed_outcome_combo.currentData() == LiveSessionAction.BOMB
    assert screen.completed_payout_input.text() == "0"
    assert not (app_context.data_dir / LIVE_SESSION_FILENAME).exists()


def test_send_bomb_logs_action_payout_and_net(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_input.setText("25000")

    screen.set_bomb_button.click()
    assert screen.send_to_session() is True

    entries = _sent_entries(app_context)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.action is LiveSessionAction.BOMB
    assert entry.bet == Decimal("25000")
    assert entry.payout == Decimal("0")
    assert entry.net == Decimal("-25000")
    assert entry.advice == "No analysis"
    assert entry.followed_advice is None
    assert screen.session_status_label.property("tone") == "success"


def test_send_cash_out_logs_the_payout(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_input.setText("25000")
    screen.completed_payout_input.setText("31000")
    _select_outcome(screen, LiveSessionAction.CASH_OUT)

    assert screen.send_to_session() is True

    entry = _sent_entries(app_context)[0]
    assert entry.action is LiveSessionAction.CASH_OUT
    assert entry.payout == Decimal("31000")
    assert entry.net == Decimal("6000")


@pytest.mark.parametrize(
    ("bet", "payout", "message"),
    [
        ("", "0", "Enter the bet"),
        ("99", "0", "between 100 and 30,000"),
        ("30001", "0", "between 100 and 30,000"),
        ("not money", "0", "decimal amount"),
        ("25000", "", "final payout"),
        ("25000", "abc", "Payout must be a number"),
        ("25000", "-1", "zero or greater"),
    ],
)
def test_send_invalid_amounts_does_not_append(
    app_context: AppContext,
    qtbot: QtBot,
    bet: str,
    payout: str,
    message: str,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_input.setText(bet)
    screen.completed_payout_input.setText(payout)

    assert screen.send_to_session() is False

    assert screen.session_status_label.property("tone") == "error"
    assert message in screen.session_status_label.text()
    assert not (app_context.data_dir / LIVE_SESSION_FILENAME).exists()


def test_send_uses_click_advice_from_the_latest_solve(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_input.setText("25000")
    screen.board_editor.set_board(_board_with_zeroes())
    screen.solve_current()
    result = screen.result
    assert result is not None
    assert result.best_click is not None

    screen.completed_payout_input.setText("0")
    _select_outcome(screen, LiveSessionAction.BOMB)
    assert screen.send_to_session() is True

    entry = _sent_entries(app_context)[0]
    assert entry.advice == f"Click ({result.best_click.col}, {result.best_click.row})"


def test_send_uses_cash_out_advice_when_the_hint_recommends_it(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_input.setText("1000")
    screen.reward_input.setText("1000000")
    screen.board_editor.set_board(_board_with_zeroes())
    screen.solve_current()
    assert screen.result is not None
    assert screen.result.cashout is not None
    assert screen.result.cashout.recommend_cash_out is True

    screen.completed_payout_input.setText("1000000")
    _select_outcome(screen, LiveSessionAction.CASH_OUT)
    assert screen.send_to_session() is True

    entry = _sent_entries(app_context)[0]
    assert entry.advice == "Cash out"


@pytest.mark.parametrize("expected", [True, False, None])
def test_send_records_the_followed_advice_dropdown(
    app_context: AppContext,
    qtbot: QtBot,
    expected: bool | None,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_input.setText("25000")
    screen.completed_payout_input.setText("0")
    for index in range(screen.completed_followed_combo.count()):
        if screen.completed_followed_combo.itemData(index) is expected:
            screen.completed_followed_combo.setCurrentIndex(index)
            break

    assert screen.send_to_session() is True

    assert _sent_entries(app_context)[0].followed_advice is expected


def test_session_screen_sees_a_game_sent_from_the_solver(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    solver = SolverScreen(app_context)
    qtbot.addWidget(solver)
    solver.bet_input.setText("25000")
    solver.set_bomb_button.click()
    assert solver.send_to_session() is True

    session = SessionScreen(app_context)
    qtbot.addWidget(session)

    assert session.table.rowCount() == 1
    assert session.games_value.text() == "1"
    assert session.table.item(0, 4).text() == "Bomb"
    assert session.table.item(0, 3).text() == "-25,000.00"


def test_solve_does_not_change_the_result_table_height(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    screen.resize(1220, 820)
    screen.show()
    before = screen.results_table.height()

    screen.board_editor.set_board(_board_with_zeroes())
    screen.solve_current()

    assert screen.results_table.height() == before


def _select_strategy(screen: SolverScreen, strategy: LiveStrategy) -> None:
    index = screen.strategy_combo.findData(strategy)
    assert index >= 0
    screen.strategy_combo.setCurrentIndex(index)


def test_strategy_dropdown_lists_four_labels_and_defaults_to_h8_aware_200(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)

    labels = [
        screen.strategy_combo.itemText(index) for index in range(screen.strategy_combo.count())
    ]

    assert labels == [strategy.label for strategy in LIVE_STRATEGIES]
    assert screen.selected_strategy is DEFAULT_LIVE_STRATEGY


def test_strategy_selection_drives_manual_solve(
    app_context: AppContext,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    seen: list[LiveStrategy] = []

    def fake_analyze(
        _board: Board,
        *,
        bet: Decimal | None = None,
        current_reward: Decimal | None = None,
        strategy: LiveStrategy = DEFAULT_LIVE_STRATEGY,
    ) -> LiveAnalysis:
        seen.append(strategy)
        return LiveAnalysis(
            probabilities={},
            best_click=None,
            best_survival=None,
            safe_count=0,
            mine_count=0,
            method="h8_mcmc",
            elapsed_ms=1.0,
            sample_count=strategy.sample_count,
            strategy=strategy,
        )

    monkeypatch.setattr(solver_module, "analyze_live_board", fake_analyze)
    screen.board_editor.set_board(_board_with_zeroes())
    _select_strategy(screen, LiveStrategy.H8_EV_1000)

    screen.solve_current()

    assert seen == [LiveStrategy.H8_EV_1000]
    assert screen.result is not None
    assert screen.result.strategy is LiveStrategy.H8_EV_1000


def test_live_button_emits_the_selected_strategy(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SolverScreen(app_context)
    qtbot.addWidget(screen)
    _select_strategy(screen, LiveStrategy.H8_EV_200)

    with qtbot.waitSignal(screen.liveModeRequested) as blocker:
        screen.live_button.click()

    assert blocker.args == [LiveStrategy.H8_EV_200]
