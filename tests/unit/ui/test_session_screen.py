from __future__ import annotations

from decimal import Decimal

import pytest
from PySide6.QtWidgets import QLabel
from pytestqt.qtbot import QtBot

from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.live_session import LIVE_SESSION_FILENAME, LiveSessionAction
from niko_sweeper.ui.preferences import UserPreferences
from niko_sweeper.ui.screens.session import SessionScreen

pytestmark = pytest.mark.ui


def _fill_entry(  # noqa: PLR0913 - mirrors the form fields in tests
    screen: SessionScreen,
    *,
    bet: str = "25000",
    payout: str = "0",
    action: LiveSessionAction = LiveSessionAction.BOMB,
    advice: str = "",
    followed: bool | None = None,
) -> None:
    screen.bet_edit.setText(bet)
    screen.payout_edit.setText(payout)
    for index in range(screen.action_combo.count()):
        if screen.action_combo.itemData(index) == action:
            screen.action_combo.setCurrentIndex(index)
            break
    screen.advice_edit.setText(advice)
    for index in range(screen.followed_combo.count()):
        if screen.followed_combo.itemData(index) is followed:
            screen.followed_combo.setCurrentIndex(index)
            break


def test_session_screen_starts_empty_without_creating_a_database(
    app_context: AppContext, qtbot: QtBot
) -> None:
    screen = SessionScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.store.path == app_context.data_dir / LIVE_SESSION_FILENAME
    assert screen.games_value.text() == "0"
    assert screen.mean_value.text() == "—"
    assert screen.table.rowCount() == 0
    assert screen.table.isHidden()
    assert not screen.empty_label.isHidden()
    assert app_context.database_path is not None
    assert not app_context.database_path.exists()


def test_session_screen_describes_the_h8_target(
    app_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = SessionScreen(app_context)
    qtbot.addWidget(screen)

    labels = [label.text() for label in screen.findChildren(QLabel)]
    assert any("H8-aware 200-particle" in text for text in labels)
    assert any("mixed 8/9" in text for text in labels)
    assert any("first click (1,3)" in text for text in labels)
    assert any("4,856.27/game" in text for text in labels)
    assert not any("STALE" in text for text in labels)
    assert not any("all-9" in text for text in labels)


def test_session_screen_logs_a_game_and_persists_it(app_context: AppContext, qtbot: QtBot) -> None:
    screen = SessionScreen(app_context)
    qtbot.addWidget(screen)
    _fill_entry(
        screen,
        payout="0",
        action=LiveSessionAction.BOMB,
        advice="Click (0,3)",
        followed=True,
    )

    assert screen.log_game() is True

    assert screen.table.rowCount() == 1
    assert not screen.table.isHidden()
    assert screen.empty_label.isHidden()
    assert screen.games_value.text() == "1"
    assert screen.mean_value.text() == "-25,000.00"
    assert screen.hourly_value.text() == "-500,000.00"
    assert "20 games/hour" in screen.hourly_caption.text()
    assert screen.delta_value.property("tone") == "warning"
    assert screen.status_label.property("tone") == "success"
    assert [screen.table.horizontalHeaderItem(i).text() for i in range(7)] == [
        "Time (UTC)",
        "Bet",
        "Payout",
        "Net",
        "Action",
        "Advice",
        "Followed",
    ]
    assert screen.table.item(0, 1).text() == "25,000.00"
    assert screen.table.item(0, 2).text() == "0.00"
    assert screen.table.item(0, 3).text() == "-25,000.00"
    assert screen.table.item(0, 4).text() == "Bomb"
    assert screen.table.item(0, 5).text() == "Click (0,3)"
    assert screen.table.item(0, 6).text() == "Yes"

    entries = screen.store.load()
    assert len(entries) == 1
    assert entries[0].bet == Decimal("25000")
    assert entries[0].payout == Decimal("0")
    assert entries[0].net == Decimal("-25000")
    assert entries[0].action is LiveSessionAction.BOMB
    assert entries[0].advice == "Click (0,3)"
    assert entries[0].followed_advice is True


def test_session_screen_reopen_loads_persisted_entries(
    app_context: AppContext, qtbot: QtBot
) -> None:
    first = SessionScreen(app_context)
    qtbot.addWidget(first)
    _fill_entry(first, payout="18000", action=LiveSessionAction.CASH_OUT)
    assert first.log_game() is True

    reopened = SessionScreen(app_context)
    qtbot.addWidget(reopened)

    assert reopened.table.rowCount() == 1
    assert reopened.games_value.text() == "1"
    assert reopened.mean_value.text() == "-7,000.00"
    assert reopened.delta_value.text() == "-11,856.27"
    assert reopened.delta_value.property("tone") == "warning"


@pytest.mark.parametrize(
    ("bet", "payout", "message"),
    [
        ("99", "0", "between 100 and 30,000"),
        ("30001", "0", "between 100 and 30,000"),
        ("abc", "0", "Bet must be a number"),
        ("25000", "abc", "Payout must be a number"),
        ("25000", "-1", "zero or greater"),
        ("", "0", "Enter the bet"),
        ("25000", "", "Enter the payout"),
    ],
)
def test_session_screen_invalid_input_shows_error_and_does_not_append(
    app_context: AppContext,
    qtbot: QtBot,
    bet: str,
    payout: str,
    message: str,
) -> None:
    screen = SessionScreen(app_context)
    qtbot.addWidget(screen)
    screen.bet_edit.setText(bet)
    screen.payout_edit.setText(payout)

    assert screen.log_game() is False

    assert screen.status_label.property("tone") == "error"
    assert message in screen.status_label.text()
    assert screen.table.rowCount() == 0
    assert screen.store.load() == []
    assert not screen.store.path.exists()


def test_session_screen_clear_session_removes_entries(
    app_context: AppContext, qtbot: QtBot
) -> None:
    screen = SessionScreen(app_context)
    qtbot.addWidget(screen)
    _fill_entry(screen, payout="0", action=LiveSessionAction.BOMB)
    assert screen.log_game() is True
    _fill_entry(screen, payout="17000", action=LiveSessionAction.CASH_OUT)
    assert screen.log_game() is True
    assert screen.table.rowCount() == 2

    assert screen.clear_session() is True

    assert screen.table.rowCount() == 0
    assert screen.table.isHidden()
    assert not screen.empty_label.isHidden()
    assert screen.games_value.text() == "0"
    assert screen.store.load() == []
    assert screen.status_label.property("tone") == "success"


def test_session_screen_records_advice_and_followed_dropdown(
    app_context: AppContext, qtbot: QtBot
) -> None:
    screen = SessionScreen(app_context)
    qtbot.addWidget(screen)
    _fill_entry(screen, advice="", followed=False)
    assert screen.log_game() is True
    _fill_entry(screen, advice="Cash out", followed=None)
    assert screen.log_game() is True

    entries = screen.store.load()

    assert entries[0].advice is None
    assert entries[0].followed_advice is False
    assert entries[1].advice == "Cash out"
    assert entries[1].followed_advice is None
    assert screen.table.rowCount() == 2


def test_session_screen_uses_games_per_hour_preference(
    app_context: AppContext, qtbot: QtBot
) -> None:
    app_context.save_preferences(UserPreferences(games_per_hour=30))
    screen = SessionScreen(app_context)
    qtbot.addWidget(screen)
    _fill_entry(screen, payout="17000", action=LiveSessionAction.CASH_OUT)

    assert screen.log_game() is True

    assert screen.hourly_value.text() == "-240,000.00"
    assert "30 games/hour" in screen.hourly_caption.text()
