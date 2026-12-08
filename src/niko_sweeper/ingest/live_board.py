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
from statistics import median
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

# The live UI has been observed at the reference geometry and at 1.25x (75x40 cells). The
# candidate bounds are deliberately wide enough for both (and a little headroom) and are
# filtered again by the width/height aspect ratio before a component is treated as a cell.
MIN_CANDIDATE_AREA: Final = 700
MAX_CANDIDATE_AREA: Final = 5200
MIN_CANDIDATE_WIDTH: Final = 46
MAX_CANDIDATE_WIDTH: Final = 100
MIN_CANDIDATE_HEIGHT: Final = 24
MAX_CANDIDATE_HEIGHT: Final = 54

MIN_SCALE: Final = 0.8
MAX_SCALE: Final = 1.6
SCALE_ASPECT_TOLERANCE: Final = 0.15
SCALE_GROUP_TOLERANCE: Final = 0.08
CENTER_TOLERANCE_FRACTION: Final = 0.45
BAND_GAP_FRACTION: Final = 1.6

RGB_NDIM: Final = 3
RGB_CHANNELS: Final = 3

# The neutral hidden fill is close to (68, 69, 76) on the old skin; the outer page background
# is (57, 58, 65). A second neutral-dark range admits the darker 2026-12 UI, whose hidden fill is
# near (50, 50, 55) or (43, 42, 47), while the gap/border (36, 36, 41) and the page background
# (26, 26, 30) stay below it. Both ranges must also keep clear of both backgrounds so a plain
# background or gap never registers as a cell.
REFERENCE_BACKGROUND: Final = (57, 58, 65)
REFERENCE_HIDDEN: Final = (68, 69, 76)
HIDDEN_COLOR_TOLERANCE: Final = 9.0
BACKGROUND_MIN_DISTANCE: Final = 10.0
NEUTRAL_MIN_SUM: Final = 205
NEUTRAL_MAX_SUM: Final = 285
NEUTRAL_MAX_SPREAD: Final = 12
REFERENCE_DARK_GAP: Final = (36, 36, 41)
REFERENCE_DARK_BACKGROUND: Final = (26, 26, 30)
DARK_NEUTRAL_MIN_SUM: Final = 125
DARK_NEUTRAL_MAX_SUM: Final = 195
DARK_BACKGROUND_MIN_DISTANCE: Final = 10.0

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
WHOLE_FILL_FRACTION: Final = 0.35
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
    scale: float = 1.0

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
    """Detect one live 4x7 board in a full RGB screenshot.

    This is the single-board entry point used by the manual Solver screen. When several boards
    are visible it returns the lowest one, matching the live-overlay preference, but callers
    that need every board should use :func:`detect_live_boards`.

    Args:
        image: RGB screenshot with shape ``(height, width, 3)``.

    Returns:
        The lowest complete board observation, or ``None`` when no complete 4x7 grid is found.

    Raises:
        ValueError: If ``image`` is not an ``HxWx3`` RGB array.
    """
    boards = detect_live_boards(image)
    if not boards:
        return None
    return max(
        boards,
        key=lambda observation: (
            _center_y(observation.bounds),
            float(observation.bounds[1]),
        ),
    )


def detect_live_boards(image: np.ndarray) -> tuple[LiveBoardObservation, ...]:
    """Detect every live 4x7 board in a full RGB screenshot.

    Cells are grouped into scale classes (the reference 60x32 UI and the 1.25x 75x40 UI), then
    clustered into columns and rows. A group is accepted only when it forms complete 4x7 grids,
    so unrelated cell-sized UI components are ignored instead of being folded into a board.

    Args:
        image: RGB screenshot with shape ``(height, width, 3)``.

    Returns:
        Board observations sorted by screen top-to-bottom then left-to-right. An empty tuple
        means no complete board was found.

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
    components = _candidate_components(labels, int(label_count))
    scaled: list[tuple[float, _CellComponent]] = []
    for component in components:
        scale = _component_scale(component)
        if scale is not None:
            scaled.append((scale, component))

    observations: list[LiveBoardObservation] = []
    for group in _group_by_scale(scaled):
        observations.extend(_boards_in_group(group, rgb, masks))

    observations.sort(key=lambda observation: (observation.bounds[1], observation.bounds[0]))
    return tuple(observations)


def _center_y(bounds: tuple[int, int, int, int]) -> float:
    return (bounds[1] + bounds[3]) / 2.0


def _hidden_mask(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    spread = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
    color_sum = red + green + blue
    # Compare squared distances so a full-screen scan avoids four square roots over every pixel.
    background_distance_sq = (
        (red - REFERENCE_BACKGROUND[0]) ** 2
        + (green - REFERENCE_BACKGROUND[1]) ** 2
        + (blue - REFERENCE_BACKGROUND[2]) ** 2
    )
    hidden_distance_sq = (
        (red - REFERENCE_HIDDEN[0]) ** 2
        + (green - REFERENCE_HIDDEN[1]) ** 2
        + (blue - REFERENCE_HIDDEN[2]) ** 2
    )
    dark_gap_distance_sq = (
        (red - REFERENCE_DARK_GAP[0]) ** 2
        + (green - REFERENCE_DARK_GAP[1]) ** 2
        + (blue - REFERENCE_DARK_GAP[2]) ** 2
    )
    dark_background_distance_sq = (
        (red - REFERENCE_DARK_BACKGROUND[0]) ** 2
        + (green - REFERENCE_DARK_BACKGROUND[1]) ** 2
        + (blue - REFERENCE_DARK_BACKGROUND[2]) ** 2
    )
    near_hidden = hidden_distance_sq <= HIDDEN_COLOR_TOLERANCE**2
    neutral_dark = (
        (spread <= NEUTRAL_MAX_SPREAD)
        & (color_sum >= NEUTRAL_MIN_SUM)
        & (color_sum <= NEUTRAL_MAX_SUM)
        & (background_distance_sq >= BACKGROUND_MIN_DISTANCE**2)
    )
    # The darker 2026-12 skin: neutral fill that is clearly lifted above both the 1px gap and the
    # page while still below the old neutral range.
    dark_neutral = (
        (spread <= NEUTRAL_MAX_SPREAD)
        & (color_sum >= DARK_NEUTRAL_MIN_SUM)
        & (color_sum <= DARK_NEUTRAL_MAX_SUM)
        & (background_distance_sq >= BACKGROUND_MIN_DISTANCE**2)
        & (dark_gap_distance_sq >= DARK_BACKGROUND_MIN_DISTANCE**2)
        & (dark_background_distance_sq >= DARK_BACKGROUND_MIN_DISTANCE**2)
    )
    hidden: np.ndarray = near_hidden | neutral_dark | dark_neutral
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


def _candidate_components(labels: np.ndarray, label_count: int) -> list[_CellComponent]:
    components: list[_CellComponent] = []
    for label_id, slices in enumerate(ndimage.find_objects(labels), start=1):
        if label_id > label_count or slices is None:
            continue
        top, bottom = int(slices[0].start), int(slices[0].stop)
        left, right = int(slices[1].start), int(slices[1].stop)
        width = right - left
        height = bottom - top
        if not MIN_CANDIDATE_WIDTH <= width <= MAX_CANDIDATE_WIDTH:
            continue
        if not MIN_CANDIDATE_HEIGHT <= height <= MAX_CANDIDATE_HEIGHT:
            continue
        area = int(np.count_nonzero(labels[slices] == label_id))
        if not MIN_CANDIDATE_AREA <= area <= MAX_CANDIDATE_AREA:
            continue
        components.append(_CellComponent(left=left, top=top, right=right, bottom=bottom, area=area))
    return components


def _component_scale(component: _CellComponent) -> float | None:
    width_scale = component.width / CELL_WIDTH
    height_scale = component.height / CELL_HEIGHT
    if abs(width_scale - height_scale) > SCALE_ASPECT_TOLERANCE:
        return None
    scale = (width_scale + height_scale) / 2.0
    if not MIN_SCALE <= scale <= MAX_SCALE:
        return None
    return scale


def _group_by_scale(
    scaled: Sequence[tuple[float, _CellComponent]],
) -> list[list[tuple[float, _CellComponent]]]:
    groups: list[list[tuple[float, _CellComponent]]] = []
    for scale, component in sorted(scaled, key=lambda item: item[0]):
        if groups and scale - groups[-1][0][0] <= SCALE_GROUP_TOLERANCE:
            groups[-1].append((scale, component))
        else:
            groups.append([(scale, component)])
    return groups


def _cluster_values(values: Sequence[float], tolerance: float) -> list[list[float]]:
    clusters: list[list[float]] = []
    for value in sorted(values):
        if clusters and value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return clusters


def _index_bands(
    centers: Sequence[float],
    expected: int,
    gap_threshold: float,
) -> list[list[int]]:
    if not centers:
        return []
    bands: list[list[int]] = []
    current = [0]
    for index in range(1, len(centers)):
        if centers[index] - centers[index - 1] > gap_threshold:
            bands.append(current)
            current = [index]
        else:
            current.append(index)
    bands.append(current)

    split_bands: list[list[int]] = []
    for band in bands:
        if len(band) > expected and len(band) % expected == 0:
            split_bands.extend(
                band[start : start + expected] for start in range(0, len(band), expected)
            )
        else:
            split_bands.append(band)
    return split_bands


def _boards_in_group(
    group: Sequence[tuple[float, _CellComponent]],
    rgb: np.ndarray,
    masks: _ColorMasks,
) -> list[LiveBoardObservation]:
    components = [component for _scale, component in group]
    scale = round(median(item[0] for item in group), 3)
    median_width = median(component.width for component in components)
    median_height = median(component.height for component in components)
    x_tolerance = max(4.0, median_width * CENTER_TOLERANCE_FRACTION)
    y_tolerance = max(4.0, median_height * CENTER_TOLERANCE_FRACTION)

    x_clusters = _cluster_values([component.center_x for component in components], x_tolerance)
    y_clusters = _cluster_values([component.center_y for component in components], y_tolerance)
    x_centers = [sum(cluster) / len(cluster) for cluster in x_clusters]
    y_centers = [sum(cluster) / len(cluster) for cluster in y_clusters]

    lookup: dict[tuple[int, int], _CellComponent] = {}
    for component in components:
        x_index = _nearest_index(component.center_x, x_centers, x_tolerance)
        y_index = _nearest_index(component.center_y, y_centers, y_tolerance)
        if x_index is None or y_index is None:
            continue
        key = (x_index, y_index)
        if key in lookup:
            return []
        lookup[key] = component

    x_bands = _index_bands(x_centers, BOARD_COLS, median_width * BAND_GAP_FRACTION)
    y_bands = _index_bands(y_centers, BOARD_ROWS, median_height * BAND_GAP_FRACTION)
    observations: list[LiveBoardObservation] = []
    for x_band in x_bands:
        if len(x_band) != BOARD_COLS:
            continue
        for y_band in y_bands:
            if len(y_band) != BOARD_ROWS:
                continue
            assigned: dict[CellCoord, _CellComponent] = {}
            valid = True
            for row, y_index in enumerate(y_band):
                for col, x_index in enumerate(x_band):
                    candidate = lookup.get((x_index, y_index))
                    if candidate is None:
                        valid = False
                        break
                    assigned[CellCoord(col=col, row=row)] = candidate
                if not valid:
                    break
            if not valid or len(assigned) != CELL_COUNT:
                continue
            observations.append(_build_observation(rgb, masks, assigned, scale))
    return observations


def _build_observation(
    rgb: np.ndarray,
    masks: _ColorMasks,
    assigned: dict[CellCoord, _CellComponent],
    scale: float,
) -> LiveBoardObservation:
    warnings: list[str] = []
    observations = [
        _observe_cell(rgb, masks, assigned[coord], coord, warnings) for coord in all_coords()
    ]
    components = tuple(assigned.values())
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
        scale=scale,
    )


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

    whole_fill_pixels = int(tile.shape[0] * tile.shape[1] * WHOLE_FILL_FRACTION)
    if blue_pixels >= whole_fill_pixels or red_pixels >= whole_fill_pixels:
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
