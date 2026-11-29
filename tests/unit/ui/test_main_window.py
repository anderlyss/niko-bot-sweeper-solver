import pytest
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.main_window import NAVIGATION, MainWindow

pytestmark = pytest.mark.ui


def test_shell_builds_every_screen(app_context: AppContext, qtbot: QtBot) -> None:
    window = MainWindow(app_context)
    qtbot.addWidget(window)

    assert window.windowTitle() == "Niko Sweeper Solver"
    assert len(window.screens) == len(NAVIGATION) == 6
    assert set(window.navigation_buttons) == {key for key, _label, _screen in NAVIGATION}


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
