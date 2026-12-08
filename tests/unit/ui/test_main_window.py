from uuid import UUID

import pytest
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.live_analysis import LiveStrategy
from niko_sweeper.ui.live_overlay import LiveOverlay
from niko_sweeper.ui.main_window import NAVIGATION, MainWindow
from niko_sweeper.ui.screens.review import ReviewScreen
from niko_sweeper.ui.screens.solver import SolverScreen
from niko_sweeper.ui.screens.verify import VerifyScreen

pytestmark = pytest.mark.ui


def _game_id_for(context: AppContext, player: str) -> UUID:
    with context.repository() as repository:
        game = next(game for game in repository.list_games() if game.player == player)
        return game.id


def test_shell_builds_every_screen(app_context: AppContext, qtbot: QtBot) -> None:
    window = MainWindow(app_context)
    qtbot.addWidget(window)

    assert window.windowTitle() == "Niko Sweeper Solver"
    assert len(window.screens) == len(NAVIGATION) == 8
    assert set(window.navigation_buttons) == {key for key, _label, _screen in NAVIGATION}
    assert "verify" in window.screens
    assert isinstance(window.screens["verify"], VerifyScreen)
    assert window.navigation_buttons["verify"].text() == "Verify"
    assert "session" in window.screens
    assert window.navigation_buttons["session"].text() == "Session"


def test_navigation_switches_all_screens(app_context: AppContext, qtbot: QtBot) -> None:
    window = MainWindow(app_context)
    qtbot.addWidget(window)

    for key, _label, _screen_type in NAVIGATION:
        button = window.navigation_buttons[key]
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        assert window.stack.currentWidget() is window.screens[key]
        assert window.navigation_buttons[key].isChecked()

    window.navigate("analytics")
    assert window.stack.currentWidget() is window.screens["analytics"]
    assert window.navigation_buttons["analytics"].isChecked()
    assert not window.navigation_buttons["import"].isChecked()


def test_open_review_selects_game(seeded_context: AppContext, qtbot: QtBot) -> None:
    window = MainWindow(seeded_context)
    qtbot.addWidget(window)
    bob_id = _game_id_for(seeded_context, "bob")

    assert window.open_review(bob_id) is True

    review = window.screens["review"]
    assert isinstance(review, ReviewScreen)
    assert window.stack.currentWidget() is review
    assert review.show_all_checkbox.isChecked()
    assert review.player_edit.text() == "bob"
    assert review.queue_table.rowCount() == 2


def test_live_mode_hides_and_restores_the_main_window(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    overlay = LiveOverlay(capture=lambda: None, scan_interval_ms=50)
    qtbot.addWidget(overlay)
    window = MainWindow(app_context, overlay_factory=lambda: overlay)
    qtbot.addWidget(window)
    window.show()

    solver = window.screens["solver"]
    assert isinstance(solver, SolverScreen)
    solver.auto_solve_checkbox.setChecked(True)
    board = solver.board_editor.board()
    assert board is not None

    solver.live_button.click()

    assert window.isVisible() is False
    assert overlay.isVisible() is True
    assert window.live_overlay is overlay

    overlay.exit_button.click()

    assert window.isVisible() is True
    assert overlay.isVisible() is False
    assert solver.auto_solve_checkbox.isChecked() is True
    assert solver.board_editor.board() == board


def test_live_mode_passes_and_updates_the_solver_strategy(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    overlay = LiveOverlay(capture=lambda: None, scan_interval_ms=50)
    qtbot.addWidget(overlay)
    window = MainWindow(app_context, overlay_factory=lambda: overlay)
    qtbot.addWidget(window)
    window.show()

    solver = window.screens["solver"]
    assert isinstance(solver, SolverScreen)
    index = solver.strategy_combo.findData(LiveStrategy.H8_EV_1000)
    assert index >= 0
    solver.strategy_combo.setCurrentIndex(index)

    solver.live_button.click()

    assert overlay.strategy is LiveStrategy.H8_EV_1000

    overlay.exit_button.click()
    assert window.isVisible() is True

    index = solver.strategy_combo.findData(LiveStrategy.H8_AWARE_1000)
    assert index >= 0
    solver.strategy_combo.setCurrentIndex(index)
    solver.live_button.click()

    assert window.isVisible() is False
    assert overlay.strategy is LiveStrategy.H8_AWARE_1000
    overlay.exit_button.click()


def test_repeated_live_mode_cycles_restore_the_main_window(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    overlay = LiveOverlay(capture=lambda: None, scan_interval_ms=50)
    qtbot.addWidget(overlay)
    window = MainWindow(app_context, overlay_factory=lambda: overlay)
    qtbot.addWidget(window)
    window.show()

    solver = window.screens["solver"]
    assert isinstance(solver, SolverScreen)

    for _ in range(5):
        assert window.isVisible() is True
        solver.live_button.click()
        assert window.isVisible() is False
        assert overlay.isVisible() is True
        overlay.exit_button.click()
        assert window.isVisible() is True
        assert overlay.isVisible() is False
