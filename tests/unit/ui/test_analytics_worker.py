import pytest
from pytestqt.qtbot import QtBot

from niko_sweeper.ui.analytics_service import (
    AnalyticsRequest,
    AnalyticsSnapshot,
    ProgressCallback,
)
from niko_sweeper.ui.workers import AnalyticsWorker

pytestmark = pytest.mark.ui


class FakeRunner:
    def __init__(
        self,
        snapshot: AnalyticsSnapshot,
        *,
        error: Exception | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.error = error

    def run(
        self,
        request: AnalyticsRequest,
        *,
        progress: ProgressCallback | None = None,
    ) -> AnalyticsSnapshot:
        if progress is not None:
            progress("Working")
        if self.error is not None:
            raise self.error
        return self.snapshot


def test_worker_emits_progress_and_finished(
    qtbot: QtBot,
    analytics_snapshot: AnalyticsSnapshot,
) -> None:
    worker = AnalyticsWorker(FakeRunner(analytics_snapshot), AnalyticsRequest())
    progress: list[str] = []
    worker.signals.progress.connect(progress.append)

    with qtbot.waitSignal(worker.signals.finished, timeout=1000) as blocker:
        worker.run()

    assert progress == ["Working"]
    emitted = blocker.args[0]
    assert emitted is analytics_snapshot


def test_worker_turns_exceptions_into_failed_signal(
    qtbot: QtBot,
    analytics_snapshot: AnalyticsSnapshot,
) -> None:
    runner = FakeRunner(analytics_snapshot, error=ValueError("bad database"))
    worker = AnalyticsWorker(runner, AnalyticsRequest())

    with qtbot.waitSignal(worker.signals.failed, timeout=1000) as blocker:
        worker.run()

    message = blocker.args[0]
    assert isinstance(message, str)
    assert "ValueError" in message
    assert "bad database" in message
