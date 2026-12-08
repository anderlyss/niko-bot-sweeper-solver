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
# The 2026-12 UI marks the most recently opened cell with a blue/purple fill, and its diamond glyph
# is a translucent light-blue/white rather than saturated cyan (measured from a live screenshot).
HIGHLIGHT = (62, 69, 142)
LIGHT_DIAMOND = (108, 128, 144)
# Measured over the real highlighted diamond: the translucent glyph is this lighter blue, whose
# blue-red gap is wide enough to pass the cyan digit test. A synthetic glyph must use it to
# reproduce the "diamond read as 1" regression.
HIGHLIGHT_DIAMOND = (89, 119, 143)
CYAN_DIGIT = (60, 140, 240)
PURPLE_DIGIT = (135, 55, 175)
RED_DIGIT = (220, 50, 50)
# Measured saturated cores of the live digit glyphs. The 1 core is dark blue, close enough to the
# translucent diamond's cyan family that its light fringe merges with the icon; 2 and 3 have their
# own hue and never join the icon component.
DEEP_BLUE_DIGIT = (18, 86, 147)
PURPLE_DIGIT_CORE = (112, 18, 148)
RED_DIGIT_CORE = (145, 18, 40)
BLUE_BORDER = (88, 101, 242)
BUTTON = (68, 69, 76)

# The 2026-12 UI skin: the hidden fill is much darker than the old skin, and both the 1px gap
# and the page background are darker still. The detector must still tell the fill from both.
DARK_HIDDEN = (50, 50, 55)
DARK_HIDDEN_CALIBRATED = (43, 42, 47)
DARK_GAP = (36, 36, 41)
DARK_BACKGROUND = (26, 26, 30)
DARK_HOVER = (54, 53, 60)
DIM_GREEN = (30, 60, 49)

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
        # The live diamond glyph is muted over the blue/purple highlight and saturated cyan over
        # a green fill.
        diamond_color = HIGHLIGHT_DIAMOND if fill == HIGHLIGHT else CYAN
        _draw_rect(image, (x + 18, y + 9), (10, 14), diamond_color)
    elif reward is RewardType.MONEY_BAG:
        _draw_rect(image, (x + 18, y + 9), (10, 14), GOLD)
    if digit:
        colour = {1: CYAN_DIGIT, 2: PURPLE_DIGIT, 3: RED_DIGIT}[digit]
        _draw_rect(image, (x + 34, y + 8), (12, 16), colour)


def _draw_centered_diamond(
    image: np.ndarray,
    coord: tuple[int, int],
    fill: tuple[int, int, int],
    digit: int = 0,
) -> None:
    # The live diamond glyph is centred and crosses the 60px midline (x = 30), unlike the bag
    # icon which stays entirely on the left. The number, when present, is drawn to its right.
    col, row = coord
    x = CELL_X_ORIGINS[col]
    y = CELL_Y_ORIGINS[row]
    _draw_rect(image, (x, y), (CELL_WIDTH, CELL_HEIGHT), fill)
    diamond_color = HIGHLIGHT_DIAMOND if fill == HIGHLIGHT else CYAN
    _draw_rect(image, (x + 21, y + 8), (14, 16), diamond_color)
    if digit:
        colour = {1: CYAN_DIGIT, 2: PURPLE_DIGIT, 3: RED_DIGIT}[digit]
        _draw_rect(image, (x + 40, y + 8), (12, 16), colour)


def _draw_digit_glyph(
    image: np.ndarray,
    position: tuple[int, int],
    size: tuple[int, int],
    digit: int,
    fringe_colour: tuple[int, int, int],
) -> None:
    # The live 1 is drawn with a light fringe over the diamond and a saturated dark-blue core.
    # Both parts must be present to reproduce the merged icon/digit component of the real UI.
    x, y = position
    width, height = size
    if digit == 1:
        _draw_rect(image, (x, y), (width, height), fringe_colour)
        _draw_rect(image, (x + 1, y + 1), (width - 2, height - 2), DEEP_BLUE_DIGIT)
        return
    colour = PURPLE_DIGIT_CORE if digit == 2 else RED_DIGIT_CORE
    _draw_rect(image, (x, y), (width, height), colour)


def _draw_overlapping_diamond(
    image: np.ndarray,
    coord: tuple[int, int],
    fill: tuple[int, int, int],
    digit: int = 0,
) -> None:
    # The digit is drawn over the diamond's right edge, matching the real 1.25x screenshot where
    # the cyan fringe of the 1 merges into the icon component.
    col, row = coord
    x = CELL_X_ORIGINS[col]
    y = CELL_Y_ORIGINS[row]
    _draw_rect(image, (x, y), (CELL_WIDTH, CELL_HEIGHT), fill)
    diamond_color = HIGHLIGHT_DIAMOND if fill == HIGHLIGHT else CYAN
    _draw_rect(image, (x + 21, y + 8), (14, 16), diamond_color)
    if digit:
        _draw_digit_glyph(image, (x + 30, y + 8), (6, 16), digit, diamond_color)


def _draw_bag_with_digit(image: np.ndarray, coord: tuple[int, int], digit: int) -> None:
    _draw_cell(image, coord, GREEN, RewardType.MONEY_BAG)
    x = CELL_X_ORIGINS[coord[0]]
    y = CELL_Y_ORIGINS[coord[1]]
    _draw_digit_glyph(image, (x + 34, y + 8), (12, 16), digit, CYAN)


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


def test_detects_a_highlighted_diamond_cell_at_the_reference_scale() -> None:
    # The most recently opened cell is filled blue/purple instead of green and carries the muted
    # light-blue diamond glyph. It must still count as one opened cell and read as a diamond.
    image = _make_live_image({})
    _draw_cell(image, (0, 0), HIGHLIGHT, RewardType.DIAMOND)

    observation = detect_live_board(image)

    assert observation is not None
    assert observation.bounds == (42, 96, 306, 368)
    by_coord = {cell.coord: cell for cell in observation.cells}
    diamond = by_coord[CellCoord(col=0, row=0)]
    assert diamond.opened
    assert diamond.reward is RewardType.DIAMOND
    assert sum(cell.opened for cell in observation.cells) == 1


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


def _draw_scaled_icon_cell(
    image: np.ndarray,
    coord: tuple[int, int],
    top: int,
    fill: tuple[int, int, int],
    reward: RewardType,
) -> None:
    col, row = coord
    x, y = _scaled_origin(col, row, top)
    _draw_rect(image, (x, y), (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT), fill)
    if reward is RewardType.MONEY_BAG:
        colour = GOLD
    else:
        colour = LIGHT_DIAMOND if fill == HIGHLIGHT else CYAN
    icon_x = x + SCALED_CELL_WIDTH * 3 // 10
    icon_y = y + SCALED_CELL_HEIGHT * 3 // 10
    _draw_rect(image, (icon_x, icon_y), (13, 18), colour)


def _scaled_icon_image(top: int) -> np.ndarray:
    width = SCALED_ORIGIN_X + (BOARD_COLS - 1) * SCALED_PITCH_X + SCALED_CELL_WIDTH + 50
    height = top + (BOARD_ROWS - 1) * SCALED_PITCH_Y + SCALED_CELL_HEIGHT + 50
    image = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            x, y = _scaled_origin(col, row, top)
            _draw_rect(image, (x, y), (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT), HIDDEN)
    _draw_scaled_icon_cell(image, (0, 0), top, HIGHLIGHT, RewardType.DIAMOND)
    _draw_scaled_icon_cell(image, (1, 0), top, GREEN, RewardType.DIAMOND)
    _draw_scaled_icon_cell(image, (2, 0), top, GREEN, RewardType.MONEY_BAG)
    return image


def _draw_scaled_centered_diamond(
    image: np.ndarray,
    coord: tuple[int, int],
    top: int,
    fill: tuple[int, int, int],
    digit: int = 0,
) -> None:
    # Mirrors the real 1.25x glyph measured from the bug screenshot: x 26..44 of a 75px cell,
    # i.e. it spans the vertical midline (x = 37) and leaks into the digit half. The number,
    # when present, sits to its right.
    col, row = coord
    x, y = _scaled_origin(col, row, top)
    _draw_rect(image, (x, y), (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT), fill)
    diamond_color = HIGHLIGHT_DIAMOND if fill == HIGHLIGHT else CYAN
    _draw_rect(image, (x + 26, y + 10), (18, 18), diamond_color)
    if digit:
        colour = {1: CYAN_DIGIT, 2: PURPLE_DIGIT, 3: RED_DIGIT}[digit]
        _draw_rect(image, (x + 50, y + 10), (14, 18), colour)


def _draw_scaled_overlapping_diamond(
    image: np.ndarray,
    coord: tuple[int, int],
    top: int,
    fill: tuple[int, int, int],
    digit: int = 0,
) -> None:
    col, row = coord
    x, y = _scaled_origin(col, row, top)
    _draw_rect(image, (x, y), (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT), fill)
    diamond_color = HIGHLIGHT_DIAMOND if fill == HIGHLIGHT else CYAN
    _draw_rect(image, (x + 26, y + 10), (18, 18), diamond_color)
    if digit:
        _draw_digit_glyph(image, (x + 37, y + 10), (7, 18), digit, diamond_color)


def _draw_scaled_digit(
    image: np.ndarray,
    coord: tuple[int, int],
    top: int,
    digit: int,
) -> None:
    col, row = coord
    x, y = _scaled_origin(col, row, top)
    _draw_digit_glyph(image, (x + 50, y + 10), (14, 18), digit, CYAN)


def _draw_scaled_bag_with_digit(
    image: np.ndarray,
    coord: tuple[int, int],
    top: int,
    digit: int,
) -> None:
    _draw_scaled_icon_cell(image, coord, top, GREEN, RewardType.MONEY_BAG)
    _draw_scaled_digit(image, coord, top, digit)


def test_detects_highlighted_and_green_rewards_at_the_1_25x_scale() -> None:
    observation = detect_live_board(_scaled_icon_image(40))

    assert observation is not None
    assert observation.scale == pytest.approx(1.25, abs=0.01)
    assert observation.bounds == (50, 40, 380, 380)
    by_coord = {cell.coord: cell for cell in observation.cells}
    highlighted = by_coord[CellCoord(col=0, row=0)]
    assert highlighted.opened
    assert highlighted.reward is RewardType.DIAMOND
    green_diamond = by_coord[CellCoord(col=1, row=0)]
    assert green_diamond.opened
    assert green_diamond.reward is RewardType.DIAMOND
    green_bag = by_coord[CellCoord(col=2, row=0)]
    assert green_bag.opened
    assert green_bag.reward is RewardType.MONEY_BAG
    assert sum(cell.opened for cell in observation.cells) == 3


def test_detects_the_1_25x_live_ui_scale() -> None:
    observation = detect_live_board(_scaled_image((40,)))

    assert observation is not None
    assert observation.scale == pytest.approx(1.25, abs=0.01)
    assert observation.bounds == (50, 40, 380, 380)
    assert sum(cell.opened for cell in observation.cells) == 3


def test_highlighted_diamond_without_a_digit_reads_zero() -> None:
    # Regression: a centred highlighted diamond has no number, but its cyan glyph crosses the
    # midline and used to be counted as a digit 1.
    image = _make_live_image({})
    _draw_centered_diamond(image, (0, 0), HIGHLIGHT)

    observation = detect_live_board(image)

    assert observation is not None
    by_coord = {cell.coord: cell for cell in observation.cells}
    diamond = by_coord[CellCoord(col=0, row=0)]
    assert diamond.opened
    assert diamond.reward is RewardType.DIAMOND
    assert diamond.adjacent_mines == 0


def test_highlighted_diamond_without_a_digit_reads_zero_at_the_1_25x_scale() -> None:
    image = _scaled_icon_image(40)
    _draw_scaled_centered_diamond(image, (0, 0), 40, HIGHLIGHT)

    observation = detect_live_board(image)

    assert observation is not None
    by_coord = {cell.coord: cell for cell in observation.cells}
    diamond = by_coord[CellCoord(col=0, row=0)]
    assert diamond.opened
    assert diamond.reward is RewardType.DIAMOND
    assert diamond.adjacent_mines == 0


def test_highlighted_diamond_with_a_real_digit_one_reads_one() -> None:
    image = _scaled_icon_image(40)
    _draw_scaled_centered_diamond(image, (0, 0), 40, HIGHLIGHT, digit=1)

    observation = detect_live_board(image)

    assert observation is not None
    by_coord = {cell.coord: cell for cell in observation.cells}
    diamond = by_coord[CellCoord(col=0, row=0)]
    assert diamond.opened
    assert diamond.reward is RewardType.DIAMOND
    assert diamond.adjacent_mines == 1


def test_green_diamond_without_a_digit_reads_zero() -> None:
    image = _make_live_image({})
    _draw_centered_diamond(image, (0, 0), GREEN)

    observation = detect_live_board(image)

    assert observation is not None
    by_coord = {cell.coord: cell for cell in observation.cells}
    diamond = by_coord[CellCoord(col=0, row=0)]
    assert diamond.opened
    assert diamond.reward is RewardType.DIAMOND
    assert diamond.adjacent_mines == 0


@pytest.mark.parametrize("digit", [2, 3])
def test_green_diamond_with_a_real_digit_two_or_three_reads_it(digit: int) -> None:
    image = _make_live_image({})
    _draw_centered_diamond(image, (0, 0), GREEN, digit=digit)

    observation = detect_live_board(image)

    assert observation is not None
    by_coord = {cell.coord: cell for cell in observation.cells}
    diamond = by_coord[CellCoord(col=0, row=0)]
    assert diamond.opened
    assert diamond.reward is RewardType.DIAMOND
    assert diamond.adjacent_mines == digit


def test_bag_digit_reading_is_unaffected_by_diamond_handling() -> None:
    opened: dict[tuple[int, int], OpenedCell] = {
        (0, 0): (RewardType.MONEY_BAG, 1),
        (1, 0): (RewardType.MONEY_BAG, 2),
        (2, 0): (RewardType.MONEY_BAG, 3),
    }

    observation = detect_live_board(_make_live_image(opened))

    assert observation is not None
    by_coord = {cell.coord: cell for cell in observation.cells}
    for (col, row), (reward, digit) in opened.items():
        cell = by_coord[CellCoord(col=col, row=row)]
        assert cell.opened
        assert cell.reward is reward
        assert cell.adjacent_mines == digit


@pytest.mark.parametrize("digit", [0, 1, 2, 3])
def test_highlighted_diamond_reads_each_digit_at_the_reference_scale(digit: int) -> None:
    image = _make_live_image({})
    _draw_overlapping_diamond(image, (0, 0), HIGHLIGHT, digit=digit)

    observation = detect_live_board(image)

    assert observation is not None
    cell = {item.coord: item for item in observation.cells}[CellCoord(col=0, row=0)]
    assert cell.opened
    assert cell.reward is RewardType.DIAMOND
    assert cell.adjacent_mines == digit


@pytest.mark.parametrize("digit", [0, 1, 2, 3])
def test_highlighted_diamond_reads_each_digit_at_the_1_25x_scale(digit: int) -> None:
    image = _scaled_icon_image(40)
    _draw_scaled_overlapping_diamond(image, (0, 0), 40, HIGHLIGHT, digit=digit)

    observation = detect_live_board(image)

    assert observation is not None
    cell = {item.coord: item for item in observation.cells}[CellCoord(col=0, row=0)]
    assert cell.opened
    assert cell.reward is RewardType.DIAMOND
    assert cell.adjacent_mines == digit


@pytest.mark.parametrize("digit", [0, 1, 2, 3])
def test_green_diamond_reads_each_digit_at_the_reference_scale(digit: int) -> None:
    image = _make_live_image({})
    _draw_overlapping_diamond(image, (0, 0), GREEN, digit=digit)

    observation = detect_live_board(image)

    assert observation is not None
    cell = {item.coord: item for item in observation.cells}[CellCoord(col=0, row=0)]
    assert cell.opened
    assert cell.reward is RewardType.DIAMOND
    assert cell.adjacent_mines == digit


@pytest.mark.parametrize("digit", [0, 1, 2, 3])
def test_green_diamond_reads_each_digit_at_the_1_25x_scale(digit: int) -> None:
    image = _scaled_icon_image(40)
    _draw_scaled_overlapping_diamond(image, (0, 0), 40, GREEN, digit=digit)

    observation = detect_live_board(image)

    assert observation is not None
    cell = {item.coord: item for item in observation.cells}[CellCoord(col=0, row=0)]
    assert cell.opened
    assert cell.reward is RewardType.DIAMOND
    assert cell.adjacent_mines == digit


@pytest.mark.parametrize("digit", [1, 2, 3])
def test_bag_reads_each_digit_at_the_reference_scale(digit: int) -> None:
    image = _make_live_image({})
    _draw_bag_with_digit(image, (0, 0), digit)

    observation = detect_live_board(image)

    assert observation is not None
    cell = {item.coord: item for item in observation.cells}[CellCoord(col=0, row=0)]
    assert cell.opened
    assert cell.reward is RewardType.MONEY_BAG
    assert cell.adjacent_mines == digit


@pytest.mark.parametrize("digit", [1, 2, 3])
def test_bag_reads_each_digit_at_the_1_25x_scale(digit: int) -> None:
    image = _scaled_icon_image(40)
    _draw_scaled_bag_with_digit(image, (2, 0), 40, digit)

    observation = detect_live_board(image)

    assert observation is not None
    cell = {item.coord: item for item in observation.cells}[CellCoord(col=2, row=0)]
    assert cell.opened
    assert cell.reward is RewardType.MONEY_BAG
    assert cell.adjacent_mines == digit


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


def _draw_dark_board(
    image: np.ndarray,
    *,
    origin_x: int,
    top: int,
    fills: dict[tuple[int, int], tuple[int, int, int]],
) -> None:
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            x = origin_x + col * SCALED_PITCH_X
            y = top + row * SCALED_PITCH_Y
            _draw_rect(
                image,
                (x, y),
                (SCALED_CELL_WIDTH, SCALED_CELL_HEIGHT),
                fills.get((col, row), DARK_HIDDEN),
            )


def _dark_board_image(
    fills: dict[tuple[int, int], tuple[int, int, int]],
    *,
    width: int = 430,
    height: int = 450,
    background: tuple[int, int, int] = DARK_GAP,
) -> np.ndarray:
    image = np.full((height, width, 3), background, dtype=np.uint8)
    _draw_dark_board(image, origin_x=SCALED_ORIGIN_X, top=40, fills=fills)
    return image


def test_detects_a_top_row_open_with_a_dim_reveal_and_hovered_neighbour() -> None:
    # Reproduces the live report: the player opens a top-row cell, the fill is still in its dim
    # reveal fade, and the cursor rests on a hidden neighbour at the same time. The board must
    # stay detected through both transient colours.
    image = _dark_board_image(
        {
            (0, 0): GREEN,
            (1, 0): DIM_GREEN,
            (2, 1): DARK_HOVER,
        }
    )

    observation = detect_live_board(image)

    assert observation is not None
    assert observation.bounds == (50, 40, 380, 380)
    by_coord = {cell.coord: cell for cell in observation.cells}
    assert by_coord[CellCoord(col=0, row=0)].opened
    assert by_coord[CellCoord(col=1, row=0)].opened
    assert not by_coord[CellCoord(col=2, row=1)].opened


def test_top_row_open_states_do_not_drop_the_board_on_repeat_scans() -> None:
    base = _dark_board_image({})
    opened_top = _dark_board_image({(0, 0): GREEN})
    fading_top = _dark_board_image({(0, 0): DIM_GREEN, (1, 0): GREEN, (2, 1): DARK_HOVER})
    hovered = _dark_board_image({(0, 0): GREEN, (3, 2): DARK_HOVER})

    for image in (base, opened_top, fading_top, hovered, base, opened_top):
        boards = detect_live_boards(image)
        assert len(boards) == 1
        assert boards[0].bounds == (50, 40, 380, 380)


def test_ignore_rect_keeps_the_overlay_board_from_poisoning_the_grid() -> None:
    # A complete second board sits inside the overlay footprint, offset by half a row. Without
    # filtering it interleaves row centres and both grids are rejected; the real board must still
    # be returned when its footprint is supplied as the ignore rectangle.
    width = 860
    height = 520
    image = np.full((height, width, 3), DARK_GAP, dtype=np.uint8)
    _draw_dark_board(
        image,
        origin_x=SCALED_ORIGIN_X,
        top=40,
        fills={(0, 6): GREEN, (0, 5): GREEN, (1, 5): GREEN},
    )
    _draw_dark_board(image, origin_x=500, top=65, fills={})
    overlay_rect = (480.0, 50.0, 850.0, 520.0)

    assert detect_live_boards(image) == ()
    boards = detect_live_boards(image, overlay_rect)

    assert len(boards) == 1
    assert boards[0].bounds == (50, 40, 380, 380)
    assert sum(cell.opened for cell in boards[0].cells) == 3


def test_detects_multiple_boards_and_returns_the_lowest_from_the_single_board_api() -> None:
    image = _scaled_image((40, 470))

    boards = detect_live_boards(image)

    assert len(boards) == 2
    assert [board.bounds[1] for board in boards] == [40, 470]
    assert all(board.scale == pytest.approx(1.25, abs=0.01) for board in boards)

    lowest = detect_live_board(image)
    assert lowest is not None
    assert lowest.bounds == boards[-1].bounds
