from __future__ import annotations

import numpy as np
import pytest

from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    Board,
    CellCoord,
    all_coords,
)
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.ingest.live_board import detect_live_board, detect_live_boards

IMAGE_HEIGHT = 493
IMAGE_WIDTH = 370
CELL_WIDTH = 60
CELL_HEIGHT = 32
CELL_X_ORIGINS = (42, 110, 178, 246)
CELL_Y_ORIGINS = (96, 136, 176, 216, 256, 296, 336)

BACKGROUND = (57, 58, 65)
HIDDEN = (68, 69, 76)
GREEN = (28, 96, 67)
GOLD = (154, 138, 101)
CYAN = (45, 175, 225)
CYAN_DIGIT = (60, 140, 240)
PURPLE_DIGIT = (135, 55, 175)
RED_DIGIT = (220, 50, 50)
BLUE_BORDER = (88, 101, 242)
BUTTON = (68, 69, 76)

# The 2026-12 UI skin: the hidden fill is much darker than the old skin, and both the 1px gap
# and the page background are darker still. The detector must still tell the fill from both.
DARK_HIDDEN = (50, 50, 55)
DARK_HIDDEN_CALIBRATED = (43, 42, 47)
DARK_GAP = (36, 36, 41)
DARK_BACKGROUND = (26, 26, 30)

OpenedCell = tuple[RewardType, int]


def _draw_rect(
    image: np.ndarray,
    position: tuple[int, int],
    size: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    x, y = position
    width, height = size
    image[y : y + height, x : x + width] = color


def _draw_cell(
    image: np.ndarray,
    coord: tuple[int, int],
    fill: tuple[int, int, int],
    reward: RewardType | None = None,
    digit: int = 0,
) -> None:
    col, row = coord
    x = CELL_X_ORIGINS[col]
    y = CELL_Y_ORIGINS[row]
    _draw_rect(image, (x, y), (CELL_WIDTH, CELL_HEIGHT), fill)
    if reward is RewardType.DIAMOND:
        _draw_rect(image, (x + 18, y + 9), (10, 14), CYAN)
    elif reward is RewardType.MONEY_BAG:
        _draw_rect(image, (x + 18, y + 9), (10, 14), GOLD)
    if digit:
        colour = {1: CYAN_DIGIT, 2: PURPLE_DIGIT, 3: RED_DIGIT}[digit]
        _draw_rect(image, (x + 34, y + 8), (12, 16), colour)


def _make_live_image(opened: dict[tuple[int, int], OpenedCell]) -> np.ndarray:
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BACKGROUND, dtype=np.uint8)
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            if (col, row) in opened:
                reward, digit = opened[(col, row)]
                _draw_cell(image, (col, row), GREEN, reward, digit)
            else:
                _draw_cell(image, (col, row), HIDDEN)
    _draw_rect(image, (26, 52), (4, 430), BLUE_BORDER)
    _draw_rect(image, (42, 376), (103, 32), BUTTON)
    return image


def test_detects_synthetic_live_board() -> None:
    opened: dict[tuple[int, int], OpenedCell] = {
        (0, 4): (RewardType.MONEY_BAG, 0),
        (0, 5): (RewardType.MONEY_BAG, 0),
        (0, 6): (RewardType.DIAMOND, 0),
        (1, 5): (RewardType.MONEY_BAG, 0),
        (2, 2): (RewardType.MONEY_BAG, 1),
        (3, 3): (RewardType.DIAMOND, 2),
        (2, 4): (RewardType.MONEY_BAG, 3),
    }
    image = _make_live_image(opened)

    observation = detect_live_board(image)

    assert observation is not None
    assert len(observation.cells) == CELL_COUNT
    assert tuple(cell.coord for cell in observation.cells) == all_coords()
    assert observation.bounds == (42, 96, 306, 368)
    assert observation.confidence > 0.6

    by_coord = {cell.coord: cell for cell in observation.cells}
    for (col, row), (reward, digit) in opened.items():
        cell = by_coord[CellCoord(col=col, row=row)]
        assert cell.opened
        assert cell.adjacent_mines == digit
        assert cell.reward is reward

    assert sum(cell.opened for cell in observation.cells) == len(opened)
    hidden = by_coord[CellCoord(col=1, row=0)]
    assert not hidden.opened
    assert hidden.adjacent_mines is None
    assert hidden.reward is None
    assert any("non-zero number" in warning for warning in observation.warnings)


def test_to_board_round_trip_preserves_opened_and_hidden_cells() -> None:
    opened: dict[tuple[int, int], OpenedCell] = {
        (0, 4): (RewardType.MONEY_BAG, 0),
        (1, 3): (RewardType.DIAMOND, 2),
        (2, 1): (RewardType.MONEY_BAG, 1),
    }
    observation = detect_live_board(_make_live_image(opened))
    assert observation is not None

    board = observation.to_board()

    assert len(board.cells) == CELL_COUNT
    for (col, row), (reward, digit) in opened.items():
        cell = board.get_cell(CellCoord(col=col, row=row))
        assert cell.state is CellState.REVEALED
        assert cell.adjacent_mines == digit
        assert cell.reward is reward

    hidden = board.get_cell(CellCoord(col=0, row=0))
    assert hidden.state is CellState.HIDDEN
    assert hidden.adjacent_mines is None
    assert hidden.reward is None

    assert Board.from_json(board.to_json()) == board


@pytest.mark.parametrize(
    "shape",
    [
        (IMAGE_HEIGHT, IMAGE_WIDTH),
        (IMAGE_HEIGHT, IMAGE_WIDTH, 4),
    ],
)
def test_non_rgb_image_raises_value_error(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="RGB"):
        detect_live_board(np.zeros(shape, dtype=np.uint8))


def test_image_without_28_cells_returns_none() -> None:
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BACKGROUND, dtype=np.uint8)
    for row in range(2):
        for col in range(BOARD_COLS):
            _draw_cell(image, (col, row), HIDDEN)

    assert detect_live_board(image) is None


SCALED_CELL_WIDTH = 75
SCALED_CELL_HEIGHT = 40
SCALED_GAP = 10
SCALED_ORIGIN_X = 50
SCALED_PITCH_X = SCALED_CELL_WIDTH + SCALED_GAP
SCALED_PITCH_Y = SCALED_CELL_HEIGHT + SCALED_GAP


def _scaled_origin(col: int, row: int, top: int) -> tuple[int, int]:
    return (
        SCALED_ORIGIN_X + col * SCALED_PITCH_X,
        top + row * SCALED_PITCH_Y,
    )


def _draw_scaled_board(
    image: np.ndarray,
    top: int,
    opened: set[tuple[int, int]],
) -> None:
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            x, y = _scaled_origin(col, row, top)
            fill = GREEN if (col, row) in opened else HIDDEN
            _draw_rect(image, (x, y), (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT), fill)


def _scaled_image(tops: tuple[int, ...]) -> np.ndarray:
    board_height = (BOARD_ROWS - 1) * SCALED_PITCH_Y + SCALED_CELL_HEIGHT
    width = SCALED_ORIGIN_X + (BOARD_COLS - 1) * SCALED_PITCH_X + SCALED_CELL_WIDTH + 50
    height = max(tops) + board_height + 50
    image = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    for top in tops:
        _draw_scaled_board(image, top, {(0, 6), (0, 5), (1, 5)})
    return image


def test_detects_the_1_25x_live_ui_scale() -> None:
    observation = detect_live_board(_scaled_image((40,)))

    assert observation is not None
    assert observation.scale == pytest.approx(1.25, abs=0.01)
    assert observation.bounds == (50, 40, 380, 380)
    assert sum(cell.opened for cell in observation.cells) == 3


def _dark_scaled_image(
    *,
    hidden: tuple[int, int, int] = DARK_HIDDEN,
    background: tuple[int, int, int] = DARK_GAP,
    top: int = 40,
) -> np.ndarray:
    width = SCALED_ORIGIN_X + (BOARD_COLS - 1) * SCALED_PITCH_X + SCALED_CELL_WIDTH + 50
    height = top + (BOARD_ROWS - 1) * SCALED_PITCH_Y + SCALED_CELL_HEIGHT + 50
    image = np.full((height, width, 3), background, dtype=np.uint8)
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            x, y = _scaled_origin(col, row, top)
            fill = GREEN if (col, row) in {(0, 6), (0, 5), (1, 5)} else hidden
            _draw_rect(image, (x, y), (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT), fill)
    return image


@pytest.mark.parametrize("hidden", [DARK_HIDDEN, DARK_HIDDEN_CALIBRATED])
def test_detects_the_dark_1_25x_live_ui_skin(hidden: tuple[int, int, int]) -> None:
    observation = detect_live_board(_dark_scaled_image(hidden=hidden))

    assert observation is not None
    assert observation.scale == pytest.approx(1.25, abs=0.01)
    assert observation.bounds == (50, 40, 380, 380)
    assert sum(cell.opened for cell in observation.cells) == 3
    hidden_cell = observation.cells[0]
    assert not hidden_cell.opened


def test_dark_gap_and_background_are_not_hidden_cells() -> None:
    image = _dark_scaled_image(hidden=DARK_GAP, background=DARK_BACKGROUND)

    assert detect_live_boards(image) == ()


def test_dark_hidden_fill_is_separate_from_the_page_background() -> None:
    image = np.full((120, 120, 3), DARK_BACKGROUND, dtype=np.uint8)
    _draw_rect(image, (20, 20), (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT), DARK_HIDDEN)

    observation = detect_live_board(image)

    assert observation is None


def test_detects_multiple_boards_and_returns_the_lowest_from_the_single_board_api() -> None:
    image = _scaled_image((40, 470))

    boards = detect_live_boards(image)

    assert len(boards) == 2
    assert [board.bounds[1] for board in boards] == [40, 470]
    assert all(board.scale == pytest.approx(1.25, abs=0.01) for board in boards)

    lowest = detect_live_board(image)
    assert lowest is not None
    assert lowest.bounds == boards[-1].bounds
