from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from niko_sweeper.domain.board import CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.ingest.live_board import LiveBoardObservation, LiveCellObservation
from niko_sweeper.ingest.ocr import BetRewardInfo
from niko_sweeper.solver import SolverError
from niko_sweeper.ui.live_analysis import LiveAnalysis, LiveAnalysisCache, LiveStrategy
from niko_sweeper.ui.live_scan import (
    CapturedScreen,
    compute_overlay_position,
    rects_intersect,
    scan_captured_frame,
    select_lowest_board,
)

IMAGE_WIDTH = 100
IMAGE_HEIGHT = 100


def _observation(
    left: int,
    top: int,
    *,
    warnings: tuple[str, ...] = (),
) -> LiveBoardObservation:
    cells = tuple(
        LiveCellObservation(
            coord=coord,
            opened=False,
            adjacent_mines=None,
            reward=None,
            confidence=1.0,
        )
        for coord in all_coords()
    )
    return LiveBoardObservation(
        cells=cells,
        bounds=(left, top, left + 264, top + 272),
        warnings=warnings,
        confidence=1.0,
    )


def _observation_with_cell(
    *,
    coord: CellCoord | None = None,
    adjacent_mines: int = 0,
    reward: RewardType = RewardType.MONEY_BAG,
) -> LiveBoardObservation:
    coord = CellCoord(col=0, row=0) if coord is None else coord
    cells = []
    for cell_coord in all_coords():
        if cell_coord == coord:
            cells.append(
                LiveCellObservation(
                    coord=cell_coord,
                    opened=True,
                    adjacent_mines=adjacent_mines,
                    reward=reward,
                    confidence=1.0,
                )
            )
        else:
            cells.append(
                LiveCellObservation(
                    coord=cell_coord,
                    opened=False,
                    adjacent_mines=None,
                    reward=None,
                    confidence=1.0,
                )
            )
    return LiveBoardObservation(
        cells=tuple(cells),
        bounds=(10, 5, 274, 277),
        warnings=(),
        confidence=1.0,
    )


def _frame(width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> CapturedScreen:
    return CapturedScreen(
        image=np.zeros((height, width, 3), dtype=np.uint8),
        screen_geometry=(0.0, 0.0, float(width), float(height)),
        available_geometry=(0.0, 0.0, float(width), float(height)),
    )


def _analysis() -> LiveAnalysis:
    return LiveAnalysis(
        probabilities={},
        best_click=None,
        best_survival=None,
        safe_count=0,
        mine_count=0,
        method="h8_mcmc",
        elapsed_ms=1.0,
        sample_count=10,
    )


def test_scan_passes_the_overlay_rect_to_the_detector() -> None:
    seen: list[tuple[float, float, float, float] | None] = []

    def detector(
        _image: np.ndarray,
        ignore_rect: tuple[float, float, float, float] | None,
    ) -> list[LiveBoardObservation]:
        seen.append(ignore_rect)
        return []

    result = scan_captured_frame(_frame(), (10.0, 20.0, 50.0, 60.0), detector=detector)

    assert result.observation is None
    assert seen == [(10.0, 20.0, 50.0, 60.0)]


def test_selects_the_lowest_board() -> None:
    top = _observation(10, 10)
    bottom = _observation(10, 500)
    middle = _observation(10, 250)

    assert select_lowest_board([top, middle, bottom]) is bottom


def test_ignores_boards_that_intersect_the_overlay() -> None:
    lower = _observation(10, 300)
    covered = _observation(10, 600)
    overlay = (0.0, 590.0, 400.0, 900.0)

    selected = select_lowest_board([lower, covered], ignore_rect=overlay)

    assert selected is lower
    assert select_lowest_board([covered], ignore_rect=overlay) is None


def test_rects_intersect_treats_touching_edges_as_separate() -> None:
    assert rects_intersect((0, 0, 10, 10), (10, 0, 20, 10)) is False
    assert rects_intersect((0, 0, 10, 10), (9, 0, 20, 10)) is True


def test_overlay_prefers_the_right_side() -> None:
    placement = compute_overlay_position(
        board=(100.0, 100.0, 364.0, 472.0),
        overlay_size=(200, 300),
        screen=(0.0, 0.0, 1920.0, 1080.0),
    )

    assert placement.side == "right"
    assert placement.x == 376
    assert placement.y == 136


def test_overlay_uses_the_left_side_when_the_right_has_no_room() -> None:
    placement = compute_overlay_position(
        board=(1600.0, 100.0, 1864.0, 472.0),
        overlay_size=(300, 300),
        screen=(0.0, 0.0, 1920.0, 1080.0),
    )

    assert placement.side == "left"
    assert placement.x == 1288


def test_overlay_is_clamped_inside_a_small_screen() -> None:
    placement = compute_overlay_position(
        board=(10.0, 10.0, 100.0, 200.0),
        overlay_size=(400, 300),
        screen=(0.0, 0.0, 500.0, 400.0),
    )

    assert 0 <= placement.x <= 100
    assert 0 <= placement.y <= 100


def test_captured_screen_maps_dpi_scaled_pixels_both_ways() -> None:
    frame = CapturedScreen(
        image=np.zeros((200, 200, 3), dtype=np.uint8),
        screen_geometry=(0.0, 0.0, 100.0, 100.0),
        available_geometry=(0.0, 0.0, 100.0, 100.0),
    )

    image_rect = frame.global_rect_to_image((10.0, 20.0, 50.0, 60.0))

    assert image_rect == (20.0, 40.0, 100.0, 120.0)
    assert frame.image_rect_to_global(image_rect) == (10.0, 20.0, 50.0, 60.0)


def test_scan_reads_bet_reward_and_returns_the_lowest_board() -> None:
    captured: list[Decimal | None] = []

    def analyzer(
        _board: object,
        *,
        bet: Decimal | None = None,
        current_reward: Decimal | None = None,
    ) -> LiveAnalysis:
        captured.extend((bet, current_reward))
        return _analysis()

    top = _observation(10, 5)
    bottom = _observation(10, 45)
    result = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [top, bottom],
        bet_reward_reader=lambda _image, _observation: BetRewardInfo(
            bet=100,
            reward=47,
            raw_text="Bet: 100 | Current Reward: 47",
            confidence=0.9,
        ),
        analyzer=analyzer,
    )

    assert result.observation is bottom
    assert result.bet == 100
    assert result.reward == 47
    assert captured == [Decimal(100), Decimal(47)]
    assert result.board_rect == (10.0, 45.0, 274.0, 317.0)
    assert result.warning is None


def test_scan_does_not_treat_informational_nonzero_notes_as_warnings() -> None:
    result = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [
            _observation(10, 5, warnings=("cell (0, 0): non-zero number 1",))
        ],
        bet_reward_reader=lambda _image, _observation: None,
        analyzer=lambda _board, **_kwargs: _analysis(),
    )

    assert result.observation is not None
    assert result.warning is None


def test_scan_reports_no_board_without_stale_data() -> None:
    result = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [],
    )

    assert result.observation is None
    assert result.analysis is None
    assert result.board_rect is None
    assert result.bet is None
    assert result.reward is None


def test_scan_turns_a_solver_rejection_into_a_warning() -> None:
    def failing_analyzer(_board: object, **_kwargs: object) -> LiveAnalysis:
        raise SolverError("no consistent assignment")

    result = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [_observation(10, 5)],
        bet_reward_reader=lambda _image, _observation: None,
        analyzer=failing_analyzer,
    )

    assert result.observation is not None
    assert result.analysis is None
    assert result.warning is not None
    assert "no consistent assignment" in result.warning


@pytest.mark.parametrize("bad_shape", [(10, 10), (10, 10, 4)])
def test_captured_screen_rejects_non_rgb(bad_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="RGB"):
        CapturedScreen(
            image=np.zeros(bad_shape, dtype=np.uint8),
            screen_geometry=(0.0, 0.0, 10.0, 10.0),
            available_geometry=(0.0, 0.0, 10.0, 10.0),
        )


def test_scan_forwards_the_strategy_to_the_analyzer() -> None:
    seen: list[LiveStrategy | None] = []

    def analyzer(_board: object, *, strategy: LiveStrategy | None = None, **_kwargs: object):
        seen.append(strategy)
        return _analysis()

    scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [_observation(10, 5)],
        bet_reward_reader=lambda _image, _observation: None,
        analyzer=analyzer,
        strategy=LiveStrategy.H8_EV_200,
    )

    assert seen == [LiveStrategy.H8_EV_200]


def _bet_reward(bet: int = 100, reward: int = 47) -> BetRewardInfo:
    return BetRewardInfo(
        bet=bet,
        reward=reward,
        raw_text=f"Bet: {bet} | Current Reward: {reward}",
        confidence=0.9,
    )


def test_scan_reuses_analysis_for_an_identical_board_and_amounts() -> None:
    cache = LiveAnalysisCache()
    calls: list[object] = []

    def analyzer(board: object, **_kwargs: object) -> LiveAnalysis:
        calls.append(board)
        return _analysis()

    observation = _observation(10, 5)

    def scan():
        return scan_captured_frame(
            _frame(),
            (0.0, 0.0, 0.0, 0.0),
            detector=lambda _image, _ignore: [observation],
            bet_reward_reader=lambda _image, _observation: _bet_reward(),
            analyzer=analyzer,
            cache=cache,
        )

    first = scan()
    second = scan()

    assert len(calls) == 1
    assert first.cached is False
    assert second.cached is True
    assert second.analysis is first.analysis


def test_scan_recomputes_for_each_changed_analysis_input() -> None:
    cache = LiveAnalysisCache()
    calls: list[object] = []

    def analyzer(board: object, **_kwargs: object) -> LiveAnalysis:
        calls.append(board)
        return _analysis()

    states = [
        (_observation_with_cell(coord=CellCoord(col=0, row=0)), 100, 47, None),
        (_observation_with_cell(coord=CellCoord(col=1, row=0)), 100, 47, None),
        (
            _observation_with_cell(coord=CellCoord(col=1, row=0), adjacent_mines=1),
            100,
            47,
            None,
        ),
        (
            _observation_with_cell(
                coord=CellCoord(col=1, row=0),
                adjacent_mines=1,
                reward=RewardType.DIAMOND,
            ),
            100,
            47,
            None,
        ),
        (
            _observation_with_cell(
                coord=CellCoord(col=1, row=0),
                adjacent_mines=1,
                reward=RewardType.DIAMOND,
            ),
            101,
            47,
            None,
        ),
        (
            _observation_with_cell(
                coord=CellCoord(col=1, row=0),
                adjacent_mines=1,
                reward=RewardType.DIAMOND,
            ),
            100,
            48,
            None,
        ),
        (
            _observation_with_cell(
                coord=CellCoord(col=1, row=0),
                adjacent_mines=1,
                reward=RewardType.DIAMOND,
            ),
            100,
            47,
            LiveStrategy.H8_EV_200,
        ),
    ]

    for index, (observation, bet, reward, strategy) in enumerate(states):
        result = scan_captured_frame(
            _frame(),
            (0.0, 0.0, 0.0, 0.0),
            detector=lambda _image, _ignore, observed=observation: [observed],
            bet_reward_reader=lambda _image, _observation, bet=bet, reward=reward: _bet_reward(
                bet, reward
            ),
            analyzer=analyzer,
            strategy=strategy,
            cache=cache,
        )
        assert result.cached is False
        assert len(calls) == index + 1


def test_scan_does_not_reuse_a_numeric_reward_analysis_for_unreadable_ocr() -> None:
    cache = LiveAnalysisCache()
    calls: list[object] = []

    def analyzer(board: object, **_kwargs: object) -> LiveAnalysis:
        calls.append(board)
        return _analysis()

    observation = _observation(10, 5)
    readable = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [observation],
        bet_reward_reader=lambda _image, _observation: _bet_reward(),
        analyzer=analyzer,
        cache=cache,
    )
    unreadable = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [observation],
        bet_reward_reader=lambda _image, _observation: None,
        analyzer=analyzer,
        cache=cache,
    )

    assert readable.cached is False
    assert unreadable.cached is False
    assert unreadable.bet is None
    assert unreadable.reward is None
    assert len(calls) == 2


def test_scan_does_not_show_stale_probabilities_after_a_board_change() -> None:
    cache = LiveAnalysisCache()
    calls: list[object] = []

    def analyzer(board: object, **_kwargs: object) -> LiveAnalysis:
        calls.append(board)
        return _analysis()

    first_observation = _observation_with_cell(coord=CellCoord(col=0, row=0))
    second_observation = _observation_with_cell(coord=CellCoord(col=1, row=0))

    first = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [first_observation],
        bet_reward_reader=lambda _image, _observation: None,
        analyzer=analyzer,
        cache=cache,
    )
    second = scan_captured_frame(
        _frame(),
        (0.0, 0.0, 0.0, 0.0),
        detector=lambda _image, _ignore: [second_observation],
        bet_reward_reader=lambda _image, _observation: None,
        analyzer=analyzer,
        cache=cache,
    )

    assert first.cached is False
    assert second.cached is False
    assert second.analysis is not first.analysis
    assert len(calls) == 2
