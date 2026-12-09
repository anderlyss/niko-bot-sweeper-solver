"""Frameless always-on-top overlay that scans the screen and auto-solves the live board.

The overlay owns no business logic: capture, detection, OCR, and solving are injected. Each scan
runs in the Qt thread pool so a slow screenshot OCR or an H8 solve never blocks the event loop.
A single worker at a time provides backpressure: ticks that arrive while a scan is running are
dropped, so a slow machine degrades the refresh rate instead of piling up work.

The overlay is a top-level window, not a child of the main window, so hiding the main window
does not hide it. It is hidden (not destroyed) on exit and reused on the next entry; keeping the
object alive also lets an in-flight worker deliver its result safely.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import numpy as np
import shiboken6
from PySide6.QtCore import QObject, QPoint, QRect, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QCursor, QGuiApplication, QImage, QMouseEvent, QScreen
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from niko_sweeper.ingest.live_board import detect_live_boards
from niko_sweeper.ui.live_analysis import (
    DEFAULT_LIVE_STRATEGY,
    LiveAnalysis,
    LiveAnalysisCache,
    LiveStrategy,
    analyze_live_board,
)
from niko_sweeper.ui.live_scan import (
    Analyzer,
    BetRewardReader,
    CapturedScreen,
    Detector,
    LiveScanResult,
    Rect,
    compute_overlay_position,
    default_bet_reward_reader,
    scan_captured_frame,
)
from niko_sweeper.ui.widgets.board_editor import BoardEditor

SCAN_INTERVAL_MS: Final = 1200
OVERLAY_WIDTH: Final = 380
OVERLAY_GAP: Final = 12
WINDOW_OPACITY: Final = 0.6
METHOD_LABELS: Final = {"h8_mcmc": "H8 MCMC", "exact_fallback": "Exact fallback"}
INITIAL_MARGIN: Final = 40

ScanCapture = Callable[[], CapturedScreen | None]


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


def _qimage_to_array(image: QImage) -> np.ndarray:
    """Copy a Qt image into a tightly packed RGB ``uint8`` array."""
    converted = image.convertToFormat(QImage.Format.Format_RGB888)
    width = converted.width()
    height = converted.height()
    if width == 0 or height == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    bytes_per_line = converted.bytesPerLine()
    raw = np.frombuffer(
        converted.constBits(),
        dtype=np.uint8,
        count=bytes_per_line * height,
    )
    rows = raw.reshape((height, bytes_per_line))[:, : width * 3]
    return rows.reshape((height, width, 3)).copy()


def _rect_from_qrect(rect: QRect) -> Rect:
    # QRect's right()/bottom() are inclusive; live_scan uses half-open rectangles so edge
    # touching does not count as an overlap.
    return (
        float(rect.left()),
        float(rect.top()),
        float(rect.right()) + 1.0,
        float(rect.bottom()) + 1.0,
    )


class LiveScanSignals(QObject):
    """Signals for one background scan."""

    finished = Signal(object)
    failed = Signal(str)


class LiveScanWorker(QRunnable):
    """Run one capture-to-analysis scan in the Qt thread pool."""

    def __init__(  # noqa: PLR0913 - explicit scan dependencies
        self,
        frame: CapturedScreen,
        overlay_rect: Rect,
        *,
        detector: Detector,
        bet_reward_reader: BetRewardReader,
        analyzer: Analyzer,
        strategy: LiveStrategy,
        cache: LiveAnalysisCache,
    ) -> None:
        super().__init__()
        self._frame = frame
        self._overlay_rect = overlay_rect
        self._detector = detector
        self._bet_reward_reader = bet_reward_reader
        self._analyzer = analyzer
        self._strategy = strategy
        self._cache = cache
        self.signals = LiveScanSignals()
        self.setAutoDelete(False)

    def dispose(self) -> None:
        """Release the signals and the runnable after the final signal is delivered.

        ``QThreadPool`` only deletes a runnable when auto-delete is enabled. This worker keeps
        auto-delete off so its signals stay valid until the result arrives, which leaves the
        C++-owned Python wrapper alive forever; the wrapper holds the full-screen capture.
        Deleting the wrapper here releases the frame with it.
        """
        self.signals.deleteLater()
        shiboken6.delete(self)

    def run(self) -> None:
        try:
            result = scan_captured_frame(
                self._frame,
                self._overlay_rect,
                detector=self._detector,
                bet_reward_reader=self._bet_reward_reader,
                analyzer=self._analyzer,
                strategy=self._strategy,
                cache=self._cache,
            )
        except Exception as exc:  # reported to the overlay; never silently swallowed
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.finished.emit(result)


class LiveOverlay(QWidget):
    """Compact semi-transparent overlay with the parsed board and its live analysis."""

    exitRequested = Signal()

    def __init__(  # noqa: PLR0913 - explicit injected dependencies
        self,
        *,
        capture: ScanCapture | None = None,
        detector: Detector = detect_live_boards,
        bet_reward_reader: BetRewardReader = default_bet_reward_reader,
        analyzer: Analyzer = analyze_live_board,
        strategy: LiveStrategy = DEFAULT_LIVE_STRATEGY,
        scan_interval_ms: int = SCAN_INTERVAL_MS,
        parent: QWidget | None = None,
    ) -> None:
        flags = (
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        super().__init__(parent, flags)
        self._capture = capture if capture is not None else self._grab_current_screen
        self._detector = detector
        self._bet_reward_reader = bet_reward_reader
        self._analyzer = analyzer
        self._strategy = strategy
        self._cache = LiveAnalysisCache()
        self._worker: LiveScanWorker | None = None
        self._analysis: LiveAnalysis | None = None
        self._stopped = True
        self._positioned = False
        self._dragging = False
        self._drag_offset = QPoint(0, 0)

        self.setObjectName("LiveOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowTitle("Live solver")
        self.setWindowOpacity(WINDOW_OPACITY)
        self.setFixedWidth(OVERLAY_WIDTH)
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(max(50, scan_interval_ms))
        self._timer.timeout.connect(self._request_scan)
        self._show_searching()

    @property
    def analysis(self) -> LiveAnalysis | None:
        """Return the analysis currently displayed, if any."""
        return self._analysis

    @property
    def strategy(self) -> LiveStrategy:
        """Return the strategy used for the next scan."""
        return self._strategy

    def set_strategy(self, strategy: LiveStrategy) -> None:
        """Select the strategy for subsequent scans and show it in the header."""
        self._strategy = strategy
        # Keys already include the strategy; clearing keeps the cache scoped to one selection
        # so switching never retains results from another.
        self._cache.clear()
        self.strategy_label.setText(strategy.label)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(7)

        header = QHBoxLayout()
        title = QLabel("Live solver")
        title.setObjectName("SectionTitle")
        header.addWidget(title)
        self.strategy_label = QLabel(self._strategy.label)
        self.strategy_label.setProperty("tone", "muted")
        header.addWidget(self.strategy_label)
        header.addStretch(1)
        layout.addLayout(header)
        layout.addLayout(self._build_placement_row())

        self.status_label = QLabel("Searching for board…")
        self.status_label.setProperty("tone", "muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.board_editor = BoardEditor(read_only=True, blank_zero=True, cell_aspect=0.55)
        self.board_editor.setFixedSize(260, 270)
        layout.addWidget(self.board_editor, 0, Qt.AlignmentFlag.AlignHCenter)

        money = QHBoxLayout()
        money.setSpacing(12)
        self.bet_value = QLabel("Bet: —")
        self.reward_value = QLabel("Reward: —")
        money.addWidget(self.bet_value)
        money.addWidget(self.reward_value)
        money.addStretch(1)
        layout.addLayout(money)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.best_click_value = self._add_metric(grid, 0, 0, "Best click")
        self.survival_value = self._add_metric(grid, 0, 2, "Survival")
        self.method_value = self._add_metric(grid, 1, 0, "Method")
        self.counts_value = self._add_metric(grid, 1, 2, "Safe / mine")
        layout.addLayout(grid)

        self.hint_label = QLabel("")
        self.hint_label.setProperty("tone", "muted")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

        self.exit_button = QPushButton("Exit live solver mode")
        self.exit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.exit_button.clicked.connect(self.exitRequested.emit)
        layout.addWidget(self.exit_button)

        # Labels and bare background ignore mouse presses, so those presses bubble up to the
        # overlay and start a window drag. Buttons, the checkbox, and the board editor accept
        # their own presses, so they keep working normally. The hand cursor advertises the drag
        # affordance only where it is safe.
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.board_editor.setCursor(Qt.CursorShape.ArrowCursor)

    def _build_placement_row(self) -> QHBoxLayout:
        """Build the Auto-position checkbox row and its placement feedback label."""
        self.auto_position_checkbox = QCheckBox("Auto-position")
        self.auto_position_checkbox.setChecked(True)
        self.auto_position_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto_position_checkbox.setToolTip(
            "Keep the overlay beside the detected board. Uncheck to drag it anywhere."
        )
        self.auto_position_checkbox.toggled.connect(self._on_auto_position_toggled)
        self.side_label = QLabel("")
        self.side_label.setProperty("tone", "muted")
        row = QHBoxLayout()
        row.addWidget(self.auto_position_checkbox)
        row.addStretch(1)
        row.addWidget(self.side_label)
        return row

    def _on_auto_position_toggled(self, checked: bool) -> None:
        """Switch between board-relative placement and free manual dragging."""
        self.side_label.setText("auto" if checked else "manual")

    @staticmethod
    def _add_metric(grid: QGridLayout, row: int, column: int, caption: str) -> QLabel:
        label = QLabel(caption)
        label.setProperty("tone", "muted")
        grid.addWidget(label, row, column)
        value = QLabel("—")
        font = value.font()
        font.setBold(True)
        value.setFont(font)
        grid.addWidget(value, row, column + 1)
        return value

    def start_scanning(self) -> None:
        """Show the searching state and begin periodic scans."""
        self._stopped = False
        self._cache.clear()
        self._place_initially_if_needed()
        self._show_searching()
        if not self._timer.isActive():
            self._timer.start()
        self._request_scan()

    def stop_scanning(self) -> None:
        """Stop periodic scans and discard in-flight results when they arrive."""
        self._stopped = True
        self._timer.stop()
        self._cache.clear()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.stop_scanning()
        super().closeEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Begin a manual window drag on a left press that reached the background or a label."""
        if event.button() is Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Move the frameless window with the cursor while a manual drag is active."""
        if self._dragging:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """End the manual drag and restore the open-hand cursor."""
        if self._dragging and event.button() is Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _place_initially_if_needed(self) -> None:
        if self._positioned:
            return
        self.adjustSize()
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        if screen is None:
            self._positioned = True
            return
        available = screen.availableGeometry()
        x = max(available.left(), available.right() - self.width() - INITIAL_MARGIN)
        y = available.top() + INITIAL_MARGIN
        self.move(x, y)
        self._positioned = True

    def _request_scan(self) -> None:
        if self._stopped or not self.isVisible():
            return
        if self._worker is not None:
            return
        try:
            frame = self._capture()
        except Exception as exc:  # platform capture failure must not crash the overlay
            self._show_searching()
            _set_tone(self.status_label, f"Screen capture failed: {exc}", "error")
            return
        if frame is None:
            self._show_searching()
            return
        worker = LiveScanWorker(
            frame,
            self._global_rect(),
            detector=self._detector,
            bet_reward_reader=self._bet_reward_reader,
            analyzer=self._analyzer,
            strategy=self._strategy,
            cache=self._cache,
        )
        worker.signals.finished.connect(self._on_scan_finished)
        worker.signals.failed.connect(self._on_scan_failed)
        self._worker = worker
        QThreadPool.globalInstance().start(worker)

    def _on_scan_finished(self, result: object) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.dispose()
        if self._stopped or not self.isVisible() or not isinstance(result, LiveScanResult):
            return
        self._apply_result(result)

    def _on_scan_failed(self, message: str) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.dispose()
        if self._stopped or not self.isVisible():
            return
        self._show_searching()
        _set_tone(self.status_label, f"Screen scan failed: {message}", "error")

    def _apply_result(self, result: LiveScanResult) -> None:
        if result.observation is None or result.board_rect is None:
            self._show_searching()
            return

        self._analysis = result.analysis
        self.board_editor.set_board(result.observation.to_board())
        if result.analysis is not None:
            self.board_editor.set_probabilities(result.analysis.probabilities)
            self.board_editor.set_best_click(result.analysis.best_click)

        self.bet_value.setText("Bet: " + ("—" if result.bet is None else f"{result.bet:,}"))
        self.reward_value.setText(
            "Reward: " + ("—" if result.reward is None else f"{result.reward:,}")
        )
        self._populate_metrics(result.analysis)
        self._populate_hint(result)
        self._update_status(result)
        # Automatic placement stays off while the user drags or has unchecked Auto-position, so
        # scanning keeps running without fighting the user's chosen window position.
        if self.auto_position_checkbox.isChecked() and not self._dragging:
            self._position_beside(result.board_rect, result.available_geometry)

    def _populate_metrics(self, analysis: LiveAnalysis | None) -> None:
        if analysis is None:
            for label in (
                self.best_click_value,
                self.survival_value,
                self.method_value,
                self.counts_value,
            ):
                label.setText("—")
            return
        self.best_click_value.setText(
            "—"
            if analysis.best_click is None
            else f"({analysis.best_click.col}, {analysis.best_click.row})"
        )
        self.survival_value.setText(
            "—" if analysis.best_survival is None else f"{analysis.best_survival * 100:.1f}%"
        )
        self.method_value.setText(METHOD_LABELS.get(analysis.method, analysis.method))
        self.counts_value.setText(f"{analysis.safe_count} / {analysis.mine_count}")

    def _populate_hint(self, result: LiveScanResult) -> None:
        analysis = result.analysis
        if analysis is None:
            _set_tone(self.hint_label, "No cash-out hint.", "muted")
            return
        hint = analysis.cashout
        if hint is None:
            if result.bet is None or result.reward is None:
                _set_tone(
                    self.hint_label,
                    "Bet or reward unreadable, so no cash-out hint. Values are not guessed.",
                    "muted",
                )
            else:
                _set_tone(self.hint_label, "No cash-out hint for this board.", "muted")
            return
        if hint.recommend_cash_out:
            _set_tone(
                self.hint_label,
                f"Cash out: {hint.current_reward:,.0f} is at least the estimated continue "
                f"value {hint.continue_value:,.0f}.",
                "success",
            )
            return
        target = (
            "the best click"
            if analysis.best_click is None
            else f"click ({analysis.best_click.col}, {analysis.best_click.row})"
        )
        _set_tone(
            self.hint_label,
            f"{target[:1].upper()}{target[1:]}: continue value {hint.continue_value:,.0f} "
            f"vs cash out {hint.current_reward:,.0f}. Approximate.",
            "warning",
        )

    def _update_status(self, result: LiveScanResult) -> None:
        analysis = result.analysis
        if result.warning is not None:
            _set_tone(self.status_label, result.warning, "warning")
            return
        if analysis is None:
            _set_tone(self.status_label, "Board detected, but it could not be analyzed.", "warning")
            return
        method = METHOD_LABELS.get(analysis.method, analysis.method)
        cache_note = " (cached)" if result.cached else ""
        _set_tone(
            self.status_label,
            f"Board solved with {method} in {analysis.elapsed_ms:.0f} ms{cache_note}. "
            "Screen capture is local; probabilities are approximate.",
            "success",
        )

    def _position_beside(self, board_rect: Rect, available: Rect) -> None:
        self.adjustSize()
        placement = compute_overlay_position(
            board_rect,
            (self.width(), self.height()),
            available,
            gap=OVERLAY_GAP,
        )
        self.move(placement.x, placement.y)
        self.side_label.setText(f"placed {placement.side}")

    def _show_searching(self) -> None:
        self._analysis = None
        self.board_editor.set_board(None)
        self._populate_metrics(None)
        self.bet_value.setText("Bet: —")
        self.reward_value.setText("Reward: —")
        _set_tone(self.hint_label, "No cash-out hint.", "muted")
        _set_tone(self.status_label, "Searching for board…", "muted")

    def _global_rect(self) -> Rect:
        return _rect_from_qrect(self.frameGeometry())

    def _target_screen(self) -> QScreen | None:
        center = self.frameGeometry().center()
        return (
            QGuiApplication.screenAt(center)
            or QGuiApplication.screenAt(QCursor.pos())
            or QGuiApplication.primaryScreen()
        )

    def _grab_current_screen(self) -> CapturedScreen | None:
        screen = self._target_screen()
        if screen is None:
            return None
        pixmap = screen.grabWindow(0)
        if pixmap.isNull():
            return None
        image = _qimage_to_array(pixmap.toImage())
        if image.size == 0:
            return None
        geometry = screen.geometry()
        available = screen.availableGeometry()
        return CapturedScreen(
            image=image,
            screen_geometry=_rect_from_qrect(geometry),
            available_geometry=_rect_from_qrect(available),
        )


__all__ = [
    "OVERLAY_GAP",
    "OVERLAY_WIDTH",
    "SCAN_INTERVAL_MS",
    "WINDOW_OPACITY",
    "LiveOverlay",
    "LiveScanWorker",
]
