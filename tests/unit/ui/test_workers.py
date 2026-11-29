from dataclasses import replace
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from niko_sweeper.ingest.pipeline import CancelCheck, IngestResult, ProgressCallback
from niko_sweeper.ui.services import (
    CropInputs,
    IngestOutcome,
    IngestRunRequest,
    build_ingest_config,
)
from niko_sweeper.ui.workers import IngestWorker

pytestmark = pytest.mark.ui


def make_request(tmp_path: Path) -> IngestRunRequest:
    config = build_ingest_config(Path("clip.mkv"), CropInputs())
    return IngestRunRequest(config=config, jsonl_path=tmp_path / "games.jsonl")


def make_outcome(tmp_path: Path) -> IngestOutcome:
    result = IngestResult(
        games=[],
        rejected=[],
        frames_seen=4,
        boards_found=1,
        duplicates=0,
    )
    return IngestOutcome(result=result, jsonl_path=tmp_path / "games.jsonl", elapsed_sec=0.25)


class FakeRunner:
    def __init__(self, outcome: IngestOutcome, *, error: Exception | None = None) -> None:
        self.outcome = outcome
        self.error = error

    def run(
        self,
        request: IngestRunRequest,
        *,
        progress: ProgressCallback | None = None,
        should_cancel: CancelCheck | None = None,
    ) -> IngestOutcome:
        if self.error is not None:
            raise self.error
        if progress is not None:
            progress(7)
        cancelled = should_cancel is not None and should_cancel()
        return replace(self.outcome, cancelled=cancelled)


def test_worker_emits_progress_and_finished(qtbot: QtBot, tmp_path: Path) -> None:
    outcome = make_outcome(tmp_path)
    worker = IngestWorker(FakeRunner(outcome), make_request(tmp_path))
    progress: list[int] = []
    worker.signals.progress.connect(progress.append)

    with qtbot.waitSignal(worker.signals.finished, timeout=1000) as blocker:
        worker.run()

    assert progress == [7]
    emitted = blocker.args[0]
    assert isinstance(emitted, IngestOutcome)
    assert emitted.result.frames_seen == 4


def test_worker_turns_exceptions_into_failed_signal(qtbot: QtBot, tmp_path: Path) -> None:
    runner = FakeRunner(make_outcome(tmp_path), error=ValueError("bad video"))
    worker = IngestWorker(runner, make_request(tmp_path))

    with qtbot.waitSignal(worker.signals.failed, timeout=1000) as blocker:
        worker.run()

    message = blocker.args[0]
    assert isinstance(message, str)
    assert "ValueError" in message
    assert "bad video" in message


def test_worker_reports_cooperative_cancellation(qtbot: QtBot, tmp_path: Path) -> None:
    worker = IngestWorker(FakeRunner(make_outcome(tmp_path)), make_request(tmp_path))
    worker.cancel()
    cancelled: list[bool] = []
    worker.signals.cancelled.connect(lambda: cancelled.append(True))

    with qtbot.waitSignal(worker.signals.finished, timeout=1000) as blocker:
        worker.run()

    finished = blocker.args[0]
    assert isinstance(finished, IngestOutcome)
    assert finished.cancelled is True
    assert cancelled == [True]
