import pytest
from PySide6.QtWidgets import QApplication, QLabel
from pytestqt.qtbot import QtBot

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.main_window import MainWindow
from niko_sweeper.ui.preferences import UserPreferences
from niko_sweeper.ui.screens.settings import SettingsScreen
from niko_sweeper.ui.theme import Theme, apply_theme_to_app, stylesheet, tokens
from niko_sweeper.ui.widgets.board_editor import BoardEditor

pytestmark = pytest.mark.ui


def _select_theme(screen: SettingsScreen, theme: Theme) -> None:
    for index in range(screen.theme_combo.count()):
        if str(screen.theme_combo.itemData(index)) == str(theme):
            screen.theme_combo.setCurrentIndex(index)
            return
    raise AssertionError(f"theme {theme!r} is not in the combo")


def test_settings_screen_loads_saved_preferences(app_context: AppContext, qtbot: QtBot) -> None:
    preferences = UserPreferences(
        theme=Theme.LIGHT,
        games_per_hour=33,
        simulations=900,
        review_threshold=0.7,
    )
    app_context.save_preferences(preferences)

    screen = SettingsScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.current_preferences() == preferences
    assert screen.status_label.property("tone") == "muted"


def test_settings_save_persists_values_and_applies_theme(
    app_context: AppContext, qtbot: QtBot, qapp: QApplication
) -> None:
    screen = SettingsScreen(app_context)
    qtbot.addWidget(screen)
    _select_theme(screen, Theme.LIGHT)
    screen.games_per_hour_spin.setValue(75)
    screen.simulations_spin.setValue(1500)
    screen.review_threshold_spin.setValue(0.55)

    screen.save_preferences()

    expected = UserPreferences(
        theme=Theme.LIGHT,
        games_per_hour=75,
        simulations=1500,
        review_threshold=0.55,
    )
    assert app_context.preferences == expected
    assert app_context.preferences_path.is_file()
    assert qapp.styleSheet() == stylesheet(Theme.LIGHT)
    assert screen.status_label.property("tone") == "success"


def test_settings_save_updates_existing_board_editor_tokens(
    app_context: AppContext, qtbot: QtBot
) -> None:
    screen = SettingsScreen(app_context)
    qtbot.addWidget(screen)
    editor = BoardEditor()
    qtbot.addWidget(editor)
    editor.show()
    assert editor.theme_tokens is tokens(Theme.DARK)

    try:
        _select_theme(screen, Theme.LIGHT)
        screen.save_preferences()

        assert editor.theme_tokens is tokens(Theme.LIGHT)
    finally:
        editor.close()


def test_settings_data_card_is_read_only_and_reports_database(
    seeded_context: AppContext, qtbot: QtBot
) -> None:
    screen = SettingsScreen(seeded_context)
    qtbot.addWidget(screen)

    assert isinstance(screen.data_dir_label, QLabel)
    assert isinstance(screen.db_path_label, QLabel)
    assert isinstance(screen.game_count_label, QLabel)
    assert screen.data_dir_label.text() == str(seeded_context.data_dir)
    assert str(seeded_context.database_path) in screen.db_path_label.text()
    assert "Exists" in screen.db_status_label.text()
    assert screen.game_count_label.text() == "2"


def test_settings_data_card_handles_missing_database(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SettingsScreen(app_context)
    qtbot.addWidget(screen)

    assert "Not created" in screen.db_status_label.text()
    assert screen.game_count_label.text() == "—"


def test_settings_crop_profiles_empty_state(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SettingsScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.crop_table.rowCount() == 0
    assert screen.crop_table.isHidden()
    assert not screen.crop_empty_label.isHidden()


def test_settings_crop_profiles_lists_saved_profiles(app_context: AppContext, qtbot: QtBot) -> None:
    app_context.init_db()
    with app_context.repository() as repository:
        repository.create_crop_profile(
            "sample",
            left_px=360,
            right_px=1245,
            top_px=290,
            bottom_px=130,
            start_sec=19.0,
            end_sec=223.0,
            source_width=1920,
            source_height=1080,
        )

    screen = SettingsScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.crop_table.rowCount() == 1
    assert not screen.crop_table.isHidden()
    assert screen.crop_empty_label.isHidden()
    assert screen.crop_table.item(0, 0).text() == "sample"
    assert screen.crop_table.item(0, 1).text() == "L360 R1245 T290 B130"
    assert screen.crop_table.item(0, 2).text() == "19.0 to 223.0 s"
    assert screen.crop_table.item(0, 3).text() == "1920x1080"


def test_settings_reset_restores_defaults_without_saving(
    app_context: AppContext, qtbot: QtBot
) -> None:
    screen = SettingsScreen(app_context)
    qtbot.addWidget(screen)
    _select_theme(screen, Theme.LIGHT)
    screen.games_per_hour_spin.setValue(80)
    screen.simulations_spin.setValue(2000)
    screen.review_threshold_spin.setValue(0.2)

    screen.reset_to_defaults()

    assert screen.current_preferences() == UserPreferences()
    assert app_context.preferences == UserPreferences()
    assert not app_context.preferences_path.exists()
    assert screen.status_label.property("tone") == "warning"


def test_main_window_board_editors_follow_the_theme(
    app_context: AppContext, qtbot: QtBot, qapp: QApplication
) -> None:
    window = MainWindow(app_context)
    qtbot.addWidget(window)

    apply_theme_to_app(qapp, Theme.LIGHT)

    review = window.screens["review"]
    assert review.board_editor.theme_tokens is tokens(Theme.LIGHT)
    assert qapp.styleSheet() == stylesheet(Theme.LIGHT)


def test_settings_save_updates_running_analytics_defaults(
    app_context: AppContext, qtbot: QtBot
) -> None:
    window = MainWindow(app_context)
    qtbot.addWidget(window)
    settings = window.screens["settings"]
    analytics = window.screens["analytics"]
    assert isinstance(settings, SettingsScreen)

    settings.games_per_hour_spin.setValue(64)
    settings.simulations_spin.setValue(640)
    settings.save_preferences()

    assert analytics.games_per_hour_spin.value() == 64
    assert analytics.simulations_spin.value() == 640
