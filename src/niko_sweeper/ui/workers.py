"""Background workers that keep long ingest and analytics jobs off the UI thread."""

from __future__ import annotations

from threading import Event

from PySide6.QtCore import QObject, QRunnable, Signal

from niko_sweeper.ui.analytics_service import (
    AnalyticsRequest,
    AnalyticsRunner,
    AnalyticsSnapshot,
)
from niko_sweeper.ui.services import IngestOutcome, IngestRunner, IngestRunRequest


class IngestWorkerSignals(QObject):
    """Signals emitted by :class:`IngestWorker` on the worker thread."""

    progress = Signal(int)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()


class IngestWorker(QRunnable):
    """Run one ingest job in a thread pool and report the outcome through signals.

    Cancellation is cooperative: :meth:`cancel` sets an event that the worker passes into the
    ingest pipeline. A cancelled run still emits :attr:`IngestWorkerSignals.finished` with the
    partial outcome, after the :attr:`IngestWorkerSignals.cancelled` notice.
    """

    def __init__(
        self,
        runner: IngestRunner,
        request: IngestRunRequest,
        *,
        cancel_event: Event | None = None,
    ) -> None:
        super().__init__()
        self._runner = runner
        self._request = request
        self._cancel_event = cancel_event if cancel_event is not None else Event()
        self.signals = IngestWorkerSignals()
        self.setAutoDelete(False)

    @property
    def cancel_event(self) -> Event:
        """Return the event used to request cancellation."""
        return self._cancel_event

    def cancel(self) -> None:
        """Ask the running job to stop after the current frame."""
        self._cancel_event.set()

    def dispose(self) -> None:
        """Release the signal object before the caller drops the worker.

        ``QRunnable`` is not a ``QObject`` and has no ``deleteLater``; its signal holder is a
        ``QObject`` and is safe to release once the final signal has been delivered.
        """
        self.signals.deleteLater()

    def _emit_progress(self, frames_seen: int) -> None:
        self.signals.progress.emit(frames_seen)

    def run(self) -> None:
        """Execute the job; called by the Qt thread pool."""
        try:
            outcome: IngestOutcome = self._runner.run(
                self._request,
                progress=self._emit_progress,
                should_cancel=self._cancel_event.is_set,
            )
        except Exception as exc:  # surfaced to the UI as an error signal
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return

        if outcome.cancelled or self._cancel_event.is_set():
            self.signals.cancelled.emit()
        self.signals.finished.emit(outcome)


class AnalyticsWorkerSignals(QObject):
    """Signals emitted by :class:`AnalyticsWorker` on the worker thread."""

    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)


class AnalyticsWorker(QRunnable):
    """Run one analytics job in a thread pool and report progress through signals.

    The worker owns no database session; the service opens its own short-lived repository.
    ``setAutoDelete(False)`` keeps the runnable alive until the screen has handled the final
    signal and called :meth:`dispose`.
    """

    def __init__(self, runner: AnalyticsRunner, request: AnalyticsRequest) -> None:
        super().__init__()
        self._runner = runner
        self._request = request
        self.signals = AnalyticsWorkerSignals()
        self.setAutoDelete(False)

    def dispose(self) -> None:
        """Release the signal object once the final signal has been delivered."""
        self.signals.deleteLater()

    def run(self) -> None:
        """Execute the analysis; called by the Qt thread pool."""
        try:
            snapshot: AnalyticsSnapshot = self._runner.run(
                self._request,
                progress=self.signals.progress.emit,
            )
        except Exception as exc:  # surfaced to the UI as an error signal
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.finished.emit(snapshot)
