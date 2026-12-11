import json
from pathlib import Path

import numpy as np
import pytest

from niko_sweeper.domain.board import CellCoord
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.ingest.board import (
    BOARD_HEIGHT,
    CELL_HEIGHT,
    CELL_PITCH_Y,
    CELL_WIDTH,
    CELL_X_ORIGINS,
    DEFAULT_GEOMETRY,
    BoardGeometry,
    BoardObservation,
    DetectedState,
    _read_board,
    _refine_horizontal_read,
    _state_signature,
    _unknown_reward_count,
    annotate_detections,
    classify_cell,
    detect_boards,
)

BROKEN_GRID = ("XXXX", "XXXR", "RRXX", "RXXR", "GXXX", "GRRX", "GRRX")
PERFECT_GRID = ("GGGG", "RGRG", "RGGR", "GRGR", "GGGG", "GRGG", "RGGR")
LOW_RED_GRID = ("XXXX", "XXGX", "GRXX", "RXXR", "GXXX", "GRRX", "GRRX")

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "vision"

FILL_COLORS = {
    "G": (30, 150, 70),
    "B": (60, 85, 220),
    "R": (180, 60, 60),
    "X": (80, 80, 90),
}
BACKGROUND = (50, 52, 60)
DIAMOND_PATCH = (40, 170, 220)
BAG_PATCH = (220, 180, 80)


def solid_tile(color: tuple[int, int, int]) -> np.ndarray:
    return np.full((CELL_HEIGHT, CELL_WIDTH, 3), color, dtype=np.uint8)


def tile_with_patch(
    fill: tuple[int, int, int],
    patch: tuple[int, int, int],
    count: int,
) -> np.ndarray:
    tile = solid_tile(fill)
    tile.reshape(-1, 3)[:count] = patch
    return tile


def draw_board(
    image: np.ndarray,
    grid: tuple[str, ...],
    *,
    top: int,
    icons: bool = True,
) -> None:
    for row, line in enumerate(grid):
        for col, symbol in enumerate(line):
            tile = solid_tile(FILL_COLORS[symbol])
            if icons and symbol in ("G", "X"):
                patch = DIAMOND_PATCH if (row + col) % 2 == 0 else BAG_PATCH
                tile.reshape(-1, 3)[:20] = patch
            x = CELL_X_ORIGINS[col]
            y = top + row * CELL_PITCH_Y
            image[y : y + CELL_HEIGHT, x : x + CELL_WIDTH] = tile


def make_board_image(
    grid: tuple[str, ...],
    *,
    top: int = 40,
    icons: bool = True,
) -> np.ndarray:
    height = top + (len(grid) - 1) * CELL_PITCH_Y + CELL_HEIGHT + 20
    width = max(CELL_X_ORIGINS) + CELL_WIDTH
    image = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)
    draw_board(image, grid, top=top, icons=icons)
    return image


def expected_boards() -> dict[str, dict[str, object]]:
    payload = json.loads((FIXTURE_DIR / "expected_boards.json").read_text(encoding="utf-8"))
    return payload


@pytest.mark.parametrize(
    ("color", "state", "highlighted"),
    [
        ((30, 150, 70), DetectedState.OPENED, False),
        ((60, 85, 220), DetectedState.OPENED, True),
        ((180, 60, 60), DetectedState.BOMB, False),
        ((80, 80, 90), DetectedState.POST_LOSS, False),
    ],
)
def test_classify_cell_backgrounds(
    color: tuple[int, int, int],
    state: DetectedState,
    highlighted: bool,
) -> None:
    observation = classify_cell(solid_tile(color), CellCoord(col=1, row=2))

    assert observation.state is state
    assert observation.highlighted is highlighted
    assert observation.reward is None
    assert observation.fill_confidence > 0.95


def test_green_cell_with_diamond_content() -> None:
    observation = classify_cell(
        tile_with_patch((30, 150, 70), DIAMOND_PATCH, 20),
        CellCoord(col=0, row=0),
    )

    assert observation.state is DetectedState.OPENED
    assert observation.reward is RewardType.DIAMOND
    assert observation.reward_confidence > 0.5


def test_blue_one_digit_does_not_turn_a_bag_into_a_diamond() -> None:
    tile = solid_tile((30, 150, 70))
    tile[10:22, 6:20] = BAG_PATCH
    tile[8:24, 34:38] = (60, 140, 240)

    observation = classify_cell(tile, CellCoord(col=0, row=0))

    assert observation.state is DetectedState.OPENED
    assert observation.reward is RewardType.MONEY_BAG
    assert observation.reward_confidence > 0.5


def test_cyan_diamond_slightly_right_of_centre_is_a_diamond() -> None:
    tile = solid_tile((30, 150, 70))
    tile[8:24, 34:46] = (40, 170, 220)

    observation = classify_cell(tile, CellCoord(col=0, row=0))

    assert observation.reward is RewardType.DIAMOND


def test_purple_diamond_without_gold_is_a_diamond() -> None:
    tile = solid_tile((30, 150, 70))
    tile[10:22, 8:20] = (140, 70, 200)

    observation = classify_cell(tile, CellCoord(col=0, row=0))

    assert observation.reward is RewardType.DIAMOND


def test_bag_with_purple_two_stays_a_bag() -> None:
    tile = solid_tile((30, 150, 70))
    tile[10:22, 6:20] = BAG_PATCH
    tile[8:24, 34:38] = (140, 60, 200)

    observation = classify_cell(tile, CellCoord(col=0, row=0))

    assert observation.reward is RewardType.MONEY_BAG


def test_gray_cell_with_bag_content() -> None:
    observation = classify_cell(
        tile_with_patch((80, 80, 90), BAG_PATCH, 12),
        CellCoord(col=2, row=5),
    )

    assert observation.state is DetectedState.POST_LOSS
    assert observation.reward is RewardType.MONEY_BAG
    assert observation.reward_confidence > 0.5


def test_low_content_is_flagged_not_guessed() -> None:
    observation = classify_cell(
        tile_with_patch((30, 150, 70), BAG_PATCH, 4),
        CellCoord(col=3, row=6),
    )

    assert observation.state is DetectedState.OPENED
    assert observation.reward is None
    assert observation.reward_confidence == 0.0


def test_unknown_fill_is_reported_instead_of_invented() -> None:
    observation = classify_cell(solid_tile(BACKGROUND), CellCoord(col=0, row=0))

    assert observation.state is DetectedState.UNKNOWN
    assert observation.reward is None
    assert observation.fill_confidence == 0.0
    assert observation.fill_symbol == "?"


def test_thin_fill_below_pixel_threshold_is_unknown() -> None:
    tile = solid_tile(BACKGROUND)
    tile.reshape(-1, 3)[:100] = FILL_COLORS["G"]

    observation = classify_cell(tile, CellCoord(col=0, row=0))

    assert observation.state is DetectedState.UNKNOWN
    assert observation.fill_confidence < 0.2


def test_detect_boards_finds_a_synthetic_board() -> None:
    image = make_board_image(BROKEN_GRID, top=40)

    boards = detect_boards(image)

    assert len(boards) == 1
    board = boards[0]
    assert board.top == 40
    assert board.grid_rows() == BROKEN_GRID
    assert board.red_count == 9
    assert board.cells == tuple(sorted(board.cells, key=lambda cell: cell.coord.index))
    assert all(cell.state is not DetectedState.UNKNOWN for cell in board.cells)
    assert board.confidence > 0.5


def test_detect_boards_handles_a_shifted_board_top() -> None:
    image = make_board_image(PERFECT_GRID, top=63)

    boards = detect_boards(image)

    assert len(boards) == 1
    assert boards[0].top == 63
    assert boards[0].grid_rows() == PERFECT_GRID


def test_detect_boards_finds_stacked_boards_and_sorts_by_top() -> None:
    width = max(CELL_X_ORIGINS) + CELL_WIDTH
    image = np.full((640, width, 3), BACKGROUND, dtype=np.uint8)
    draw_board(image, BROKEN_GRID, top=30)
    draw_board(image, PERFECT_GRID, top=332)

    boards = detect_boards(image)

    assert [board.top for board in boards] == [30, 332]
    assert [board.grid_rows() for board in boards] == [BROKEN_GRID, PERFECT_GRID]


def test_detect_boards_rejects_an_empty_frame() -> None:
    image = np.full((367, 315, 3), BACKGROUND, dtype=np.uint8)

    assert detect_boards(image) == []


@pytest.mark.parametrize("grid", [LOW_RED_GRID, ("RXXX", *BROKEN_GRID[1:])])
def test_detect_boards_rejects_red_counts_outside_the_rule(grid: tuple[str, ...]) -> None:
    image = make_board_image(grid, top=40)

    assert detect_boards(image) == []


def test_detect_boards_is_deterministic() -> None:
    image = make_board_image(BROKEN_GRID, top=40)

    first = detect_boards(image)
    second = detect_boards(image)

    assert [(board.top, board.grid_string(), board.red_count) for board in first] == [
        (board.top, board.grid_string(), board.red_count) for board in second
    ]


def test_non_rgb_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="RGB"):
        detect_boards(np.zeros((100, 100), dtype=np.uint8))
    with pytest.raises(ValueError, match="RGB cell tile"):
        classify_cell(np.zeros((32, 60), dtype=np.uint8), CellCoord(col=0, row=0))


@pytest.mark.vision
@pytest.mark.parametrize("filename", ["board_boom.png", "board_perfect.png"])
def test_detects_committed_fixture_boards(filename: str) -> None:
    from PIL import Image  # noqa: PLC0415

    expected = expected_boards()[filename]
    image = np.asarray(Image.open(FIXTURE_DIR / filename).convert("RGB"))

    boards = detect_boards(image)

    assert len(boards) == 1
    board: BoardObservation = boards[0]
    assert board.grid_rows() == tuple(expected["grid"])
    assert board.red_count == expected["red_count"]
    assert board.red_count in (8, 9)
    assert all(cell.state is not DetectedState.UNKNOWN for cell in board.cells)
    assert board.confidence > 0.6

    rewards = expected["rewards"]
    assert isinstance(rewards, dict)
    for key, reward_name in rewards.items():
        col_text, row_text = key.split(",")
        cell = board.cells[int(row_text) * 4 + int(col_text)]
        assert cell.reward is not None
        assert cell.reward.value == reward_name

    annotated = annotate_detections(image, boards)
    assert annotated.shape == image.shape


def draw_board_with_geometry(
    image: np.ndarray,
    grid: tuple[str, ...],
    geometry: BoardGeometry,
    *,
    top: int,
) -> None:
    for row, line in enumerate(grid):
        for col, symbol in enumerate(line):
            tile = np.full(
                (geometry.cell_height, geometry.cell_width, 3),
                FILL_COLORS[symbol],
                dtype=np.uint8,
            )
            if symbol in ("G", "X"):
                patch = DIAMOND_PATCH if (row + col) % 2 == 0 else BAG_PATCH
                tile.reshape(-1, 3)[:60] = patch
            x = geometry.cell_x_origins[col]
            y = top + row * geometry.cell_pitch_y
            image[
                y : y + geometry.cell_height,
                x : x + geometry.cell_width,
            ] = tile


def test_geometry_from_scale_matches_measured_new_board() -> None:
    geometry = BoardGeometry.from_scale(1.25)

    assert geometry.cell_x_origins == (33, 118, 203, 288)
    assert geometry.cell_pitch_y == 50
    assert geometry.cell_width == 75
    assert geometry.cell_height == 40
    assert geometry.board_height == 340
    assert geometry.wallet_y_offset == 340


def test_detect_boards_supports_scaled_geometry() -> None:
    geometry = BoardGeometry.from_scale(1.25)
    width = geometry.board_width
    with pytest.raises(ValueError, match="positive"):
        BoardGeometry.from_scale(0)
    image = np.full((520, width, 3), BACKGROUND, dtype=np.uint8)
    draw_board_with_geometry(image, BROKEN_GRID, geometry, top=70)

    boards = detect_boards(image, geometry)

    assert len(boards) == 1
    assert boards[0].top == 70
    assert boards[0].grid_rows() == BROKEN_GRID
    assert boards[0].red_count == 9


def test_dark_neutral_gray_is_post_loss_not_background() -> None:
    coord = CellCoord(col=0, row=0)
    dark_gray = classify_cell(
        np.full((40, 75, 3), (43, 42, 47), dtype=np.uint8),
        coord,
    )
    gap = classify_cell(np.full((40, 75, 3), (36, 35, 40), dtype=np.uint8), coord)

    assert dark_gray.state is DetectedState.POST_LOSS
    assert gap.state is DetectedState.UNKNOWN


def test_small_new_diamond_beside_a_purple_digit_is_a_diamond() -> None:
    tile = solid_tile((43, 42, 47))
    tile.reshape(-1, 3)[:5] = DIAMOND_PATCH
    tile[8:32, 40:60] = (140, 70, 200)

    observation = classify_cell(tile, CellCoord(col=0, row=0))

    assert observation.state is DetectedState.POST_LOSS
    assert observation.reward is RewardType.DIAMOND


def test_horizontal_refinement_recovers_an_indented_board() -> None:
    shift = 20
    width = CELL_X_ORIGINS[-1] + CELL_WIDTH + shift + 20
    image = np.full((BOARD_HEIGHT, width, 3), BACKGROUND, dtype=np.uint8)
    for row, line in enumerate(PERFECT_GRID):
        for col, symbol in enumerate(line):
            x = CELL_X_ORIGINS[col] + shift
            y = row * CELL_PITCH_Y
            image[y : y + CELL_HEIGHT, x : x + CELL_WIDTH] = FILL_COLORS[symbol]
            if symbol == "G":
                image[y + 10 : y + 30, x + 10 : x + 30] = BAG_PATCH

    baseline = _read_board(image, 0, DEFAULT_GEOMETRY)
    assert baseline is not None
    assert _unknown_reward_count(baseline) > 0

    refined = _refine_horizontal_read(image, 0, DEFAULT_GEOMETRY, baseline)

    assert _unknown_reward_count(refined) == 0
    assert _state_signature(refined) == _state_signature(baseline)
