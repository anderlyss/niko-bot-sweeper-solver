"""Detect the live in-game sweeper board from a full screenshot.

The live board is the same hardened version as the recorded videos: it has four columns and
seven rows, a hidden cell uses a neutral dark fill, and a player-opened cell uses a green fill.
Numbers are colour codes (blue 1, purple 2, red 3); zero is shown as no digit at all. Rewards
are gold money bags or cyan diamonds.

The detector deliberately requires a complete, clean 28-cell grid. A partially visible board,
a post-bomb board with red mines, or a screenshot containing extra button/border components is
rejected instead of guessed, because a wrong number or reward silently corrupts the solver.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import ndimage  # type: ignore[import-untyped]

from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    Board,
    Cell,
    CellCoord,
    all_coords,
)
from niko_sweeper.domain.enums import CellState, RewardType

CELL_WIDTH: Final = 60
CELL_HEIGHT: Final = 32

MIN_CELL_AREA: Final = 900
MAX_CELL_AREA: Final = 2400
MIN_CELL_WIDTH: Final = 48
MAX_CELL_WIDTH: Final = 72
MIN_CELL_HEIGHT: Final = 26
MAX_CELL_HEIGHT: Final = 38

CLUSTER_TOLERANCE: Final = 15.0
RGB_NDIM: Final = 3
RGB_CHANNELS: Final = 3

# The neutral hidden fill is close to (68, 69, 76); the outer page background is (57, 58, 65).
# A second neutral-dark fallback admits slightly different skins while staying far from both
# the background and the bright text/icons.
REFERENCE_BACKGROUND: Final = (57, 58, 65)
REFERENCE_HIDDEN: Final = (68, 69, 76)
HIDDEN_COLOR_TOLERANCE: Final = 9.0
BACKGROUND_MIN_DISTANCE: Final = 10.0
NEUTRAL_MIN_SUM: Final = 205
NEUTRAL_MAX_SUM: Final = 285
NEUTRAL_MAX_SPREAD: Final = 12

GREEN_RED_EXCESS: Final = 18
GREEN_BLUE_EXCESS: Final = 8
GREEN_MIN_VALUE: Final = 60

BLUE_MIN_VALUE: Final = 170
BLUE_MIN_RED_EXCESS: Final = 100
BLUE_MIN_GREEN_EXCESS: Final = 80
PURPLE_MIN_RED: Final = 80
PURPLE_MIN_BLUE: Final = 120
PURPLE_MIN_BLUE_OVER_GREEN: Final = 30
PURPLE_MIN_RED_OVER_GREEN: Final = 20
RED_MIN_RED: Final = 140
RED_MIN_RED_OVER_GREEN: Final = 80
RED_MAX_BLUE: Final = 100

CYAN_DIGIT_MIN_GREEN: Final = 90
CYAN_DIGIT_MIN_BLUE: Final = 140
CYAN_DIGIT_MIN_BLUE_OVER_RED: Final = 40
CYAN_DIGIT_MIN_GREEN_OVER_RED: Final = 20
CYAN_DIGIT_MAX_RED: Final = 120

GOLD_MIN_RED: Final = 100
GOLD_MIN_GREEN: Final = 80
GOLD_MAX_BLUE: Final = 160
GOLD_MIN_RED_OVER_BLUE: Final = 15
GOLD_MIN_GREEN_OVER_BLUE: Final = 5
CYAN_MIN_GREEN: Final = 90
CYAN_MIN_BLUE: Final = 110
CYAN_MIN_BLUE_OVER_RED: Final = 40
CYAN_MIN_GREEN_OVER_RED: Final = 30
CYAN_MAX_RED: Final = 90

DIGIT_MIN_PIXELS: Final = 8
DIAMOND_MIN_CYAN_PIXELS: Final = 8
DIAMOND_MIN_CYAN_TO_GOLD_RATIO: Final = 0.5
WHOLE_FILL_PIXELS: Final = int(CELL_WIDTH * CELL_HEIGHT * 0.35)
DIGIT_INTERIOR_MARGIN: Final = 2


@dataclass(frozen=True, slots=True)
class LiveCellObservation:
    """One live cell: visibility, optional number, optional reward, and confidence."""

    coord: CellCoord
    opened: bool
    adjacent_mines: int | None
    reward: RewardType | None
    confidence: float


@dataclass(frozen=True, slots=True)
class LiveBoardObservation:
    """A complete live 4x7 board with row-major cells and pixel bounds.

    Attributes:
        cells: Exactly 28 observations in row-major order.
        bounds: ``(left, top, right, bottom)`` of the detected cell grid in pixels.
        warnings: Human-readable notes about uncertain or non-zero numbers.
        confidence: Mean per-cell fill consistency, in ``0.0..1.0``.
    """

    cells: tuple[LiveCellObservation, ...]
    bounds: tuple[int, int, int, int]
    warnings: tuple[str, ...]
    confidence: float

    def to_board(self) -> Board:
        """Convert the live observation into a domain board.

        Hidden cells remain :attr:`CellState.HIDDEN` without a number or reward. Opened cells
        become :attr:`CellState.REVEALED` with the detected number (which may be ``None`` for an
        unreadable digit) and reward. ``MONEY_BAG`` is used as the last-resort reward because the
        domain requires every revealed cell to carry one.

        Returns:
            A validated :class:`Board` with 28 row-major cells.
        """
        cells: list[Cell] = []
        for observation in self.cells:
            if observation.opened:
                cells.append(
                    Cell(
                        coord=observation.coord,
                        state=CellState.REVEALED,
                        adjacent_mines=observation.adjacent_mines,
                        reward=observation.reward or RewardType.MONEY_BAG,
                        confidence=observation.confidence,
                    )
                )
            else:
                cells.append(
                    Cell(
                        coord=observation.coord,
                        state=CellState.HIDDEN,
                        confidence=observation.confidence,
                    )
                )
        return Board(cells=tuple(cells))


@dataclass(frozen=True, slots=True)
class _ColorMasks:
    hidden: np.ndarray
    green: np.ndarray
    blue: np.ndarray


@dataclass(frozen=True, slots=True)
class _CellComponent:
    left: int
    top: int
    right: int
    bottom: int
    area: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center_x(self) -> float:
        return (self.left + self.right - 1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom - 1) / 2.0


def detect_live_board(image: np.ndarray) -> LiveBoardObservation | None:
    """Detect the live 4x7 board in a full RGB screenshot.

    Args:
        image: RGB screenshot with shape ``(height, width, 3)``.

    Returns:
        A complete board observation, or ``None`` when the screenshot does not contain exactly
        28 cell-sized components that cluster into four columns and seven rows.

    Raises:
        ValueError: If ``image`` is not an ``HxWx3`` RGB array.
    """
    if image.ndim != RGB_NDIM or image.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an RGB frame, got shape {image.shape}")

    rgb = image.astype(np.int32, copy=False)
    masks = _ColorMasks(
        hidden=_hidden_mask(rgb),
        green=_green_mask(rgb),
        blue=_blue_mask(rgb),
    )

    labels, label_count = ndimage.label(masks.hidden | masks.green | masks.blue)
    components = _cell_components(labels, int(label_count))
    if len(components) != CELL_COUNT:
        return None

    column_centers = _cluster_centers(
        [component.center_x for component in components], BOARD_COLS, CLUSTER_TOLERANCE
    )
    row_centers = _cluster_centers(
        [component.center_y for component in components], BOARD_ROWS, CLUSTER_TOLERANCE
    )
    if column_centers is None or row_centers is None:
        return None

    assigned: dict[CellCoord, _CellComponent] = {}
    for component in components:
        col = _nearest_index(component.center_x, column_centers, CLUSTER_TOLERANCE)
        row = _nearest_index(component.center_y, row_centers, CLUSTER_TOLERANCE)
        if col is None or row is None:
            return None
        coord = CellCoord(col=col, row=row)
        if coord in assigned:
            return None
        assigned[coord] = component
    if len(assigned) != CELL_COUNT:
        return None

    warnings: list[str] = []
    observations = [
        _observe_cell(rgb, masks, assigned[coord], coord, warnings) for coord in all_coords()
    ]

    left = min(component.left for component in components)
    top = min(component.top for component in components)
    right = max(component.right for component in components)
    bottom = max(component.bottom for component in components)
    confidence = round(
        sum(observation.confidence for observation in observations) / CELL_COUNT,
        4,
    )
    return LiveBoardObservation(
        cells=tuple(observations),
        bounds=(left, top, right, bottom),
        warnings=tuple(warnings),
        confidence=confidence,
    )


def _hidden_mask(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    spread = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
    color_sum = red + green + blue
    background_distance = np.sqrt(
        (red - REFERENCE_BACKGROUND[0]) ** 2
        + (green - REFERENCE_BACKGROUND[1]) ** 2
        + (blue - REFERENCE_BACKGROUND[2]) ** 2
    )
    hidden_distance = np.sqrt(
        (red - REFERENCE_HIDDEN[0]) ** 2
        + (green - REFERENCE_HIDDEN[1]) ** 2
        + (blue - REFERENCE_HIDDEN[2]) ** 2
    )
    near_hidden = hidden_distance <= HIDDEN_COLOR_TOLERANCE
    neutral_dark = (
        (spread <= NEUTRAL_MAX_SPREAD)
        & (color_sum >= NEUTRAL_MIN_SUM)
        & (color_sum <= NEUTRAL_MAX_SUM)
        & (background_distance >= BACKGROUND_MIN_DISTANCE)
    )
    hidden: np.ndarray = near_hidden | neutral_dark
    return hidden


def _green_mask(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    green_fill: np.ndarray = (
        ((green - red) > GREEN_RED_EXCESS)
        & ((green - blue) > GREEN_BLUE_EXCESS)
        & (green > GREEN_MIN_VALUE)
    )
    return green_fill


def _blue_mask(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    blue_fill: np.ndarray = (
        (blue > BLUE_MIN_VALUE)
        & ((blue - red) > BLUE_MIN_RED_EXCESS)
        & ((blue - green) > BLUE_MIN_GREEN_EXCESS)
    )
    return blue_fill


def _cell_components(labels: np.ndarray, label_count: int) -> list[_CellComponent]:
    components: list[_CellComponent] = []
    for label_id, slices in enumerate(ndimage.find_objects(labels), start=1):
        if label_id > label_count or slices is None:
            continue
        top, bottom = int(slices[0].start), int(slices[0].stop)
        left, right = int(slices[1].start), int(slices[1].stop)
        width = right - left
        height = bottom - top
        if not MIN_CELL_WIDTH <= width <= MAX_CELL_WIDTH:
            continue
        if not MIN_CELL_HEIGHT <= height <= MAX_CELL_HEIGHT:
            continue
        area = int(np.count_nonzero(labels[slices] == label_id))
        if not MIN_CELL_AREA <= area <= MAX_CELL_AREA:
            continue
        components.append(_CellComponent(left=left, top=top, right=right, bottom=bottom, area=area))
    return components


def _cluster_centers(
    values: Sequence[float], expected: int, tolerance: float
) -> tuple[float, ...] | None:
    clusters: list[list[float]] = []
    for value in sorted(values):
        if clusters and value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    if len(clusters) != expected:
        return None
    return tuple(sum(cluster) / len(cluster) for cluster in clusters)


def _nearest_index(value: float, centers: Sequence[float], tolerance: float) -> int | None:
    index = min(range(len(centers)), key=lambda position: abs(value - centers[position]))
    if abs(value - centers[index]) > tolerance:
        return None
    return index


def _observe_cell(
    rgb: np.ndarray,
    masks: _ColorMasks,
    component: _CellComponent,
    coord: CellCoord,
    warnings: list[str],
) -> LiveCellObservation:
    window = (slice(component.top, component.bottom), slice(component.left, component.right))
    tile = rgb[window]
    hidden_count = int(np.count_nonzero(masks.hidden[window]))
    opened_fill_count = int(np.count_nonzero(masks.green[window])) + int(
        np.count_nonzero(masks.blue[window])
    )
    total_pixels = component.width * component.height
    fill_count = max(hidden_count, opened_fill_count)
    fill_confidence = 1.0 if total_pixels == 0 else min(1.0, fill_count / total_pixels)
    opened = opened_fill_count > hidden_count

    if not opened:
        return LiveCellObservation(
            coord=coord,
            opened=False,
            adjacent_mines=None,
            reward=None,
            confidence=round(fill_confidence, 4),
        )

    adjacent_mines = _read_digit(tile, coord, warnings)
    reward = _read_reward(tile)
    confidence = fill_confidence if adjacent_mines is not None else fill_confidence * 0.5
    return LiveCellObservation(
        coord=coord,
        opened=True,
        adjacent_mines=adjacent_mines,
        reward=reward,
        confidence=round(confidence, 4),
    )


def _read_digit(tile: np.ndarray, coord: CellCoord, warnings: list[str]) -> int | None:
    height, width = tile.shape[0], tile.shape[1]
    top = DIGIT_INTERIOR_MARGIN
    bottom = max(top, height - DIGIT_INTERIOR_MARGIN)
    left = width // 2
    right = max(left, width - DIGIT_INTERIOR_MARGIN)
    region = tile[top:bottom, left:right]
    if region.size == 0:
        return 0

    red, green, blue = region[..., 0], region[..., 1], region[..., 2]
    blue_pixels = int(
        np.count_nonzero(
            (blue > BLUE_MIN_VALUE)
            & ((blue - red) > BLUE_MIN_RED_EXCESS)
            & ((blue - green) > BLUE_MIN_GREEN_EXCESS)
        )
    )
    # The live digit 1 is often cyan-blue rather than the saturated blue used by the
    # synthetic tests; count the cyan/blue family as the same digit.
    cyan_pixels = int(
        np.count_nonzero(
            (green > CYAN_DIGIT_MIN_GREEN)
            & (blue > CYAN_DIGIT_MIN_BLUE)
            & ((blue - red) > CYAN_DIGIT_MIN_BLUE_OVER_RED)
            & ((green - red) > CYAN_DIGIT_MIN_GREEN_OVER_RED)
            & (red < CYAN_DIGIT_MAX_RED)
        )
    )
    purple_pixels = int(
        np.count_nonzero(
            (red > PURPLE_MIN_RED)
            & (blue > PURPLE_MIN_BLUE)
            & ((blue - green) > PURPLE_MIN_BLUE_OVER_GREEN)
            & ((red - green) > PURPLE_MIN_RED_OVER_GREEN)
        )
    )
    red_pixels = int(
        np.count_nonzero(
            (red > RED_MIN_RED) & ((red - green) > RED_MIN_RED_OVER_GREEN) & (blue < RED_MAX_BLUE)
        )
    )

    if blue_pixels >= WHOLE_FILL_PIXELS or red_pixels >= WHOLE_FILL_PIXELS:
        warnings.append(f"cell ({coord.col}, {coord.row}): whole blue/red fill, digit not guessed")
        return None

    counts = {1: max(blue_pixels, cyan_pixels), 2: purple_pixels, 3: red_pixels}
    value = max(counts, key=lambda digit: counts[digit])
    count = counts[value]
    if count < DIGIT_MIN_PIXELS:
        return 0

    runner_up = max(
        (other_count for digit, other_count in counts.items() if digit != value),
        default=0,
    )
    if runner_up >= DIGIT_MIN_PIXELS and runner_up * 2 > count:
        warnings.append(f"cell ({coord.col}, {coord.row}): ambiguous digit colours {counts}")
        return None

    if value != 0:
        warnings.append(f"cell ({coord.col}, {coord.row}): non-zero number {value}")
    return value


def _read_reward(tile: np.ndarray) -> RewardType:
    # Only the left side carries the bag/diamond; the colour-coded number is on the right.
    reward_tile = tile[:, : tile.shape[1] // 2]
    red, green, blue = reward_tile[..., 0], reward_tile[..., 1], reward_tile[..., 2]
    gold_pixels = int(
        np.count_nonzero(
            (red > GOLD_MIN_RED)
            & (green > GOLD_MIN_GREEN)
            & (blue < GOLD_MAX_BLUE)
            & ((red - blue) > GOLD_MIN_RED_OVER_BLUE)
            & ((green - blue) > GOLD_MIN_GREEN_OVER_BLUE)
        )
    )
    cyan_pixels = int(
        np.count_nonzero(
            (green > CYAN_MIN_GREEN)
            & (blue > CYAN_MIN_BLUE)
            & ((blue - red) > CYAN_MIN_BLUE_OVER_RED)
            & ((green - red) > CYAN_MIN_GREEN_OVER_RED)
            & (red < CYAN_MAX_RED)
        )
    )
    if gold_pixels >= DIAMOND_MIN_CYAN_PIXELS and gold_pixels >= cyan_pixels:
        return RewardType.MONEY_BAG
    purple_pixels = int(
        np.count_nonzero(
            (red > PURPLE_MIN_RED)
            & (blue > PURPLE_MIN_BLUE)
            & ((blue - green) > PURPLE_MIN_BLUE_OVER_GREEN)
            & ((red - green) > PURPLE_MIN_RED_OVER_GREEN)
        )
    )
    if max(cyan_pixels, purple_pixels) >= DIAMOND_MIN_CYAN_PIXELS:
        return RewardType.DIAMOND
    return RewardType.MONEY_BAG
