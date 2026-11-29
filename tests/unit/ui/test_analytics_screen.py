from pathlib import Path
from threading import Event

import pytest
from pytestqt.qtbot import QtBot

from niko_sweeper.ui.analytics_service import (
    AnalyticsRequest,
    AnalyticsSnapshot,
    ProgressCallback,
)
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.preferences import UserPreferences
from niko_sweeper.ui.screens.analytics import AnalyticsScreen
from niko_sweeper.ui.theme import Theme, stylesheet

pytestmark = pytest.mark.ui

SCREENSHOT_PATH = Path("/tmp/opencode/analytics.png")


class FakeAnalyticsService:
    def __init__(
        self,
        snapshot: AnalyticsSnapshot,
        *,
        error: Exception | None = None,
        started: Event | None = None,
        release: Event | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.error = error
        self.started = started
        self.release = release
        self.requests: list[AnalyticsRequest] = []

    def run(
        self,
        request: AnalyticsRequest,
        *,
        progress: ProgressCallback | None = None,
    ) -> AnalyticsSnapshot:
        self.requests.append(request)
        if progress is not None:
            progress("Loaded games")
        if self.started is not None:
            self.started.set()
        if self.release is not None and not self.release.wait(3):
            raise RuntimeError("test did not release the fake service")
        if self.error is not None:
            raise self.error
        return self.snapshot


def test_analytics_screen_constructs_with_empty_states(
    app_context: AppContext, qtbot: QtBot
) -> None:
    screen = AnalyticsScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.busy is False
    assert screen.bet_value_label.text() == "—"
    assert screen.payout_table.rowCount() == 0
    assert screen.generator_table.rowCount() == 0
    assert screen.strategy_table.rowCount() == 0
    assert screen.net_chart.has_data is False
    assert screen.end_reason_chart.has_data is False
    assert screen.strategy_chart.has_data is False
    assert screen.run_button.isEnabled() is True


def test_analytics_screen_run_populates_summary_tables_and_charts(
    app_context: AppContext,
    analytics_snapshot: AnalyticsSnapshot,
    qtbot: QtBot,
) -> None:
    service = FakeAnalyticsService(analytics_snapshot)
    screen = AnalyticsScreen(app_context, service=service)
    qtbot.addWidget(screen)
    screen.games_per_hour_spin.setValue(12)
    screen.simulations_spin.setValue(10)
    screen.seed_spin.setValue(7)

    screen.start_analysis()
    qtbot.waitUntil(lambda: not screen.busy, timeout=3000)

    assert service.requests
    request = service.requests[0]
    assert request.games_per_hour == 12
    assert request.simulations == 10
    assert request.seed == 7
    assert screen.snapshot is analytics_snapshot
    assert screen.bet_value_label.text() == "1,000.00"
    assert screen.games_card.value_label.text() == "16"
    assert screen.payout_known_card.value_label.text() == "16"
    assert screen.observed_net_card.value_label.text() != "—"
    assert screen.observed_hour_card.value_label.text() != "—"
    assert screen.best_strategy_card.value_label.text() != "—"
    assert screen.best_generator_card.value_label.text() == "H6"
    assert screen.payout_table.rowCount() == 9
    assert screen.generator_table.rowCount() == 6
    assert screen.strategy_table.rowCount() == 3
    assert screen.net_chart.has_data is True
    assert screen.end_reason_chart.has_data is True
    assert screen.strategy_chart.has_data is True
    assert not screen.warnings_label.isHidden()
    assert "Analyzed 16 games" in screen.status_label.text()
    assert screen.run_button.isEnabled() is True


def test_analytics_screen_disables_run_while_busy(
    app_context: AppContext,
    analytics_snapshot: AnalyticsSnapshot,
    qtbot: QtBot,
) -> None:
    started = Event()
    release = Event()
    service = FakeAnalyticsService(
        analytics_snapshot,
        started=started,
        release=release,
    )
    screen = AnalyticsScreen(app_context, service=service)
    qtbot.addWidget(screen)

    try:
        screen.start_analysis()
        assert screen.busy is True
        assert screen.run_button.isEnabled() is False
        assert screen.refresh_button.isEnabled() is False
        qtbot.waitUntil(started.is_set, timeout=2000)
    finally:
        release.set()

    qtbot.waitUntil(lambda: not screen.busy, timeout=3000)
    assert screen.run_button.isEnabled() is True
    assert screen.refresh_button.isEnabled() is True


def test_analytics_screen_reports_worker_error(
    app_context: AppContext,
    analytics_snapshot: AnalyticsSnapshot,
    qtbot: QtBot,
) -> None:
    service = FakeAnalyticsService(analytics_snapshot, error=ValueError("bad data"))
    screen = AnalyticsScreen(app_context, service=service)
    qtbot.addWidget(screen)

    screen.start_analysis()
    qtbot.waitUntil(lambda: not screen.busy, timeout=3000)

    assert screen.status_label.property("tone") == "error"
    assert "Analysis failed" in screen.status_label.text()
    assert "bad data" in screen.status_label.text()
    assert screen.run_button.isEnabled() is True


def test_analytics_screen_renders_screenshot(
    app_context: AppContext,
    analytics_snapshot: AnalyticsSnapshot,
    qtbot: QtBot,
) -> None:
    service = FakeAnalyticsService(analytics_snapshot)
    screen = AnalyticsScreen(app_context, service=service)
    qtbot.addWidget(screen)
    screen.setStyleSheet(stylesheet(Theme.DARK))
    screen.resize(1400, 900)
    screen.games_per_hour_spin.setValue(analytics_snapshot.games_per_hour)
    screen.simulations_spin.setValue(analytics_snapshot.simulations)
    screen.seed_spin.setValue(analytics_snapshot.seed)

    screen.start_analysis()
    qtbot.waitUntil(lambda: not screen.busy, timeout=3000)

    screen.show()
    qtbot.wait(100)
    SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    saved = screen.grab().save(str(SCREENSHOT_PATH))
    assert saved is True
    assert SCREENSHOT_PATH.is_file()
    assert SCREENSHOT_PATH.stat().st_size > 0


def test_analytics_defaults_follow_preferences(app_context: AppContext, qtbot: QtBot) -> None:
    app_context.save_preferences(UserPreferences(games_per_hour=7, simulations=42))

    screen = AnalyticsScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.games_per_hour_spin.value() == 7
    assert screen.simulations_spin.value() == 42
