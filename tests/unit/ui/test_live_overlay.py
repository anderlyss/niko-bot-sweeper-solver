from __future__ import annotations

import weakref
from decimal import Decimal

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from pytestqt.qtbot import QtBot

from niko_sweeper.domain.board import CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.ingest.live_board import LiveBoardObservation, LiveCellObservation
from niko_sweeper.ingest.ocr import BetRewardInfo
from niko_sweeper.ui.live_analysis import (
    DEFAULT_LIVE_STRATEGY,
    CashOutHint,
    LiveAnalysis,
    LiveAnalysisKey,
    LiveStrategy,
)
from niko_sweeper.ui.live_overlay import WINDOW_OPACITY, LiveOverlay
from niko_sweeper.ui.live_scan import CapturedScreen, LiveScanResult

pytestmark = pytest.mark.ui

SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080


def _frame() -> CapturedScreen:
    return CapturedScreen(
        image=np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8),
        screen_geometry=(0.0, 0.0, float(SCREEN_WIDTH), float(SCREEN_HEIGHT)),
        available_geometry=(0.0, 0.0, float(SCREEN_WIDTH), float(SCREEN_HEIGHT)),
    )


def _observation(
    *,
    opened_zero: bool = False,
    bounds: tuple[int, int, int, int] = (10, 10, 274, 282),
) -> LiveBoardObservation:
    cells = []
    for coord in all_coords():
        if opened_zero and coord == CellCoord(col=0, row=0):
            cells.append(
                LiveCellObservation(
                    coord=coord,
                    opened=True,
                    adjacent_mines=0,
                    reward=RewardType.MONEY_BAG,
                    confidence=1.0,
                )
            )
        else:
            cells.append(
                LiveCellObservation(
                    coord=coord,
                    opened=False,
                    adjacent_mines=None,
                    reward=None,
                    confidence=1.0,
                )
            )
    return LiveBoardObservation(
        cells=tuple(cells),
        bounds=bounds,
        warnings=(),
        confidence=1.0,
    )


def _analysis() -> LiveAnalysis:
    best = CellCoord(col=1, row=1)
    return LiveAnalysis(
        probabilities={best: 0.1},
        best_click=best,
        best_survival=0.9,
        safe_count=1,
        mine_count=27,
        method="h8_mcmc",
        elapsed_ms=12.0,
        sample_count=200,
        cashout=CashOutHint(
            recommend_cash_out=True,
            current_reward=Decimal(47),
            continue_value=Decimal(10),
            mean_reward=Decimal(1),
            perfect_bonus=Decimal(2),
            perfect_probability=0.0,
        ),
    )


def _bet_reward(_image: np.ndarray, _observation: LiveBoardObservation):
    return BetRewardInfo(
        bet=100,
        reward=47,
        raw_text="Bet: 100 | Current Reward: 47",
        confidence=0.9,
    )


def _make_overlay(
    *,
    boards: list[LiveBoardObservation],
    analyzer,
    detector=None,
) -> LiveOverlay:
    return LiveOverlay(
        capture=_frame,
        detector=detector if detector is not None else (lambda _image, _ignore: list(boards)),
        bet_reward_reader=_bet_reward,
        analyzer=analyzer,
        scan_interval_ms=50,
    )


def test_overlay_is_transparent_frameless_and_on_top(qtbot: QtBot) -> None:
    overlay = _make_overlay(boards=[], analyzer=lambda _board, **_kwargs: _analysis())
    qtbot.addWidget(overlay)
    overlay.show()

    assert overlay.windowOpacity() == pytest.approx(WINDOW_OPACITY)
    flags = overlay.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert overlay.board_editor.read_only is True
    assert overlay.board_editor.blank_zero is True
    assert overlay.board_editor.cell_aspect == pytest.approx(0.55)
    assert overlay.strategy is DEFAULT_LIVE_STRATEGY
    assert overlay.strategy_label.text() == DEFAULT_LIVE_STRATEGY.label
    assert overlay.auto_position_checkbox.text() == "Auto-position"
    assert overlay.auto_position_checkbox.isChecked() is True
    assert overlay.side_label.text() == ""


def test_unchecking_auto_position_keeps_manual_drag_across_scans(qtbot: QtBot) -> None:
    boards = [_observation(opened_zero=True)]
    scans: list[None] = []

    def detector(_image, _ignore):
        scans.append(None)
        return list(boards)

    overlay = _make_overlay(
        boards=boards,
        analyzer=lambda _board, **_kwargs: _analysis(),
        detector=detector,
    )
    qtbot.addWidget(overlay)
    overlay.show()
    overlay.start_scanning()
    qtbot.waitUntil(lambda: overlay.side_label.text() == "placed right", timeout=5_000)

    overlay.auto_position_checkbox.setChecked(False)
    assert overlay.side_label.text() == "manual"

    start = QPoint(4, 4)
    delta = QPoint(60, 40)
    before = overlay.pos()
    qtbot.mousePress(overlay, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(overlay, pos=start + delta)
    qtbot.mouseRelease(overlay, Qt.MouseButton.LeftButton, pos=start + delta)
    dragged = overlay.pos()
    assert dragged == before + delta

    boards[:] = [_observation(opened_zero=True, bounds=(900, 10, 1164, 282))]
    scans_before = len(scans)
    qtbot.waitUntil(lambda: len(scans) >= scans_before + 2, timeout=5_000)
    assert overlay.pos() == dragged
    overlay.stop_scanning()


def test_rechecking_auto_position_snaps_to_the_next_board(qtbot: QtBot) -> None:
    boards = [_observation(opened_zero=True)]
    scans: list[None] = []

    def detector(_image, _ignore):
        scans.append(None)
        return list(boards)

    overlay = _make_overlay(
        boards=boards,
        analyzer=lambda _board, **_kwargs: _analysis(),
        detector=detector,
    )
    qtbot.addWidget(overlay)
    overlay.show()
    overlay.start_scanning()
    qtbot.waitUntil(lambda: overlay.side_label.text() == "placed right", timeout=5_000)

    auto_position = overlay.pos()
    overlay.auto_position_checkbox.setChecked(False)
    manual = auto_position + QPoint(100, 50)
    overlay.move(manual)
    scans_before = len(scans)
    qtbot.waitUntil(lambda: len(scans) >= scans_before + 1, timeout=5_000)
    assert overlay.pos() == manual

    boards[:] = [_observation(opened_zero=True, bounds=(900, 10, 1164, 282))]
    overlay.auto_position_checkbox.setChecked(True)
    assert overlay.side_label.text() == "auto"

    qtbot.waitUntil(
        lambda: overlay.pos().x() == 1176 and overlay.side_label.text() == "placed right",
        timeout=5_000,
    )
    overlay.stop_scanning()


def test_auto_position_checkbox_and_exit_button_still_work(qtbot: QtBot) -> None:
    overlay = _make_overlay(boards=[], analyzer=lambda _board, **_kwargs: _analysis())
    qtbot.addWidget(overlay)
    overlay.show()

    qtbot.mouseClick(overlay.auto_position_checkbox, Qt.MouseButton.LeftButton)
    assert overlay.auto_position_checkbox.isChecked() is False
    assert overlay.side_label.text() == "manual"

    qtbot.mouseClick(overlay.auto_position_checkbox, Qt.MouseButton.LeftButton)
    assert overlay.auto_position_checkbox.isChecked() is True
    assert overlay.side_label.text() == "auto"

    with qtbot.waitSignal(overlay.exitRequested, timeout=1_000):
        qtbot.mouseClick(overlay.exit_button, Qt.MouseButton.LeftButton)


def test_overlay_enters_searching_state_and_later_solves(qtbot: QtBot) -> None:
    boards: list[LiveBoardObservation] = []
    overlay = _make_overlay(boards=boards, analyzer=lambda _board, **_kwargs: _analysis())
    qtbot.addWidget(overlay)
    overlay.show()
    overlay.start_scanning()

    assert "Searching for board" in overlay.status_label.text()
    assert overlay.board_editor.board() is None
    assert overlay.bet_value.text() == "Bet: —"

    boards.append(_observation(opened_zero=True))
    qtbot.waitUntil(lambda: overlay.board_editor.board() is not None, timeout=5_000)

    assert overlay.analysis is not None
    assert overlay.bet_value.text() == "Bet: 100"
    assert overlay.reward_value.text() == "Reward: 47"
    assert overlay.method_value.text() == "H8 MCMC"
    assert overlay.survival_value.text() == "90.0%"
    assert overlay.hint_label.property("tone") == "success"
    assert "Cash out" in overlay.hint_label.text()
    assert "solved" in overlay.status_label.text()
    assert overlay.side_label.text() == "placed right"

    boards.clear()
    qtbot.waitUntil(
        lambda: "Searching for board" in overlay.status_label.text(),
        timeout=5_000,
    )
    assert overlay.board_editor.board() is None
    assert overlay.bet_value.text() == "Bet: —"
    assert overlay.analysis is None


def test_overlay_reports_a_scan_failure_without_stale_board(qtbot: QtBot) -> None:
    def failing_detector(_image: np.ndarray, _ignore: object) -> list[LiveBoardObservation]:
        raise ValueError("boom")

    overlay = LiveOverlay(
        capture=_frame,
        detector=failing_detector,
        bet_reward_reader=_bet_reward,
        analyzer=lambda _board, **_kwargs: _analysis(),
        scan_interval_ms=50,
    )
    qtbot.addWidget(overlay)
    overlay.show()
    overlay.start_scanning()

    qtbot.waitUntil(
        lambda: "Screen scan failed" in overlay.status_label.text(),
        timeout=5_000,
    )
    assert overlay.status_label.property("tone") == "error"
    assert overlay.board_editor.board() is None


def test_overlay_scans_with_the_selected_strategy_and_updates_it(qtbot: QtBot) -> None:
    seen: list[LiveStrategy | None] = []
    boards = [_observation(opened_zero=True)]

    def analyzer(_board, **kwargs):
        seen.append(kwargs.get("strategy"))
        return _analysis()

    overlay = _make_overlay(boards=boards, analyzer=analyzer)
    qtbot.addWidget(overlay)
    overlay.set_strategy(LiveStrategy.H8_EV_1000)
    overlay.show()
    overlay.start_scanning()

    qtbot.waitUntil(lambda: bool(seen), timeout=5_000)
    assert seen[0] is LiveStrategy.H8_EV_1000
    assert overlay.strategy_label.text() == LiveStrategy.H8_EV_1000.label

    overlay.stop_scanning()
    seen.clear()
    overlay.set_strategy(LiveStrategy.H8_AWARE_1000)
    overlay.start_scanning()

    qtbot.waitUntil(lambda: bool(seen), timeout=5_000)
    assert seen[0] is LiveStrategy.H8_AWARE_1000
    overlay.stop_scanning()


def _track_current_worker(overlay: LiveOverlay):
    overlay.start_scanning()
    worker = overlay._worker
    assert worker is not None
    refs = (weakref.ref(worker), weakref.ref(worker.signals))
    del worker
    return refs


def test_scan_releases_worker_signals_and_captured_frame(qtbot: QtBot) -> None:
    overlay = _make_overlay(
        boards=[_observation(opened_zero=True)],
        analyzer=lambda _board, **_kwargs: _analysis(),
    )
    qtbot.addWidget(overlay)
    overlay.show()

    worker_ref, signals_ref = _track_current_worker(overlay)
    qtbot.waitUntil(lambda: overlay.analysis is not None, timeout=5_000)

    qtbot.waitUntil(lambda: worker_ref() is None, timeout=5_000)
    qtbot.waitUntil(lambda: signals_ref() is None, timeout=5_000)
    overlay.stop_scanning()


def test_repeated_scan_cycles_do_not_retain_workers(qtbot: QtBot) -> None:
    overlay = _make_overlay(
        boards=[_observation(opened_zero=True)],
        analyzer=lambda _board, **_kwargs: _analysis(),
    )
    qtbot.addWidget(overlay)
    overlay.show()
    refs = []

    for _ in range(10):
        worker_ref, signals_ref = _track_current_worker(overlay)
        refs.extend((worker_ref, signals_ref))
        qtbot.waitUntil(lambda: overlay.analysis is not None, timeout=5_000)
        overlay.stop_scanning()
        qtbot.waitUntil(lambda: overlay._worker is None, timeout=5_000)

    qtbot.waitUntil(
        lambda: all(ref() is None for ref in refs),
        timeout=5_000,
    )


def test_overlay_cache_is_cleared_on_strategy_change_and_enter_exit(qtbot: QtBot) -> None:
    overlay = _make_overlay(boards=[], analyzer=lambda _board, **_kwargs: _analysis())
    qtbot.addWidget(overlay)
    key = LiveAnalysisKey.from_board(
        _observation(opened_zero=True).to_board(),
        bet=Decimal(100),
        current_reward=Decimal(47),
        strategy=DEFAULT_LIVE_STRATEGY,
    )
    sentinel = _analysis()

    overlay.set_strategy(LiveStrategy.H8_EV_200)
    overlay._cache.store(key, sentinel)
    overlay.set_strategy(LiveStrategy.H8_AWARE_200)
    assert overlay._cache.get(key) is None

    overlay._cache.store(key, sentinel)
    overlay.start_scanning()
    assert overlay._cache.get(key) is None
    overlay._cache.store(key, sentinel)
    overlay.stop_scanning()
    assert overlay._cache.get(key) is None


def test_overlay_status_marks_a_cached_analysis(qtbot: QtBot) -> None:
    overlay = _make_overlay(boards=[], analyzer=lambda _board, **_kwargs: _analysis())
    qtbot.addWidget(overlay)
    overlay.show()
    observation = _observation(opened_zero=True)

    overlay._apply_result(
        LiveScanResult(
            observation=observation,
            analysis=_analysis(),
            bet=100,
            reward=47,
            board_rect=(10.0, 10.0, 274.0, 282.0),
            available_geometry=(0.0, 0.0, float(SCREEN_WIDTH), float(SCREEN_HEIGHT)),
            warning=None,
            cached=True,
        )
    )

    assert "(cached)" in overlay.status_label.text()
    assert overlay.analysis is not None
