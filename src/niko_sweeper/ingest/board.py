"""Board and cell detection from a cropped RGB frame.

The reference geometry and colour thresholds were calibrated on a 1920x1080, 60 fps recording
cropped with ``left=360, right=1245, top=290, bottom=130``. The same UI at a different scale
uses :class:`BoardGeometry` derived from that reference by a measured scale factor; this keeps
the original profile intact while supporting the 2026-12-07 recording at 1.25x. Detection is
deliberately conservative: cells and boards that cannot be classified are rejected instead of
guessed, because a wrong mine or reward corrupts every downstream statistic.

Only the final post-round board is handled here: bomb cells are red, player-opened cells are
green (or blue for the last click), and bot-revealed safe cells are gray. Numbers and reward
icons are read from pixels; there is no OCR in this module.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    CellCoord,
    all_coords,
)
from niko_sweeper.domain.enums import RewardType

CELL_X_ORIGINS: Final = (26, 94, 162, 230)
CELL_PITCH_Y: Final = 40
CELL_WIDTH: Final = 60
CELL_HEIGHT: Final = 32
ROW_STRIP_OFFSET_X: Final = 6
ROW_RUN_MIN: Final = 18
ROW_RUN_MAX: Final = 36
ROW_CLUSTER_TOLERANCE: Final = 3
ROW_MIN_COLUMNS: Final = 3
MAX_TOP_SHIFT_ROWS: Final = 6
ROW_MATCH_TOLERANCE: Final = 3
MIN_ROW_MATCHES: Final = 5
REFINE_DELTAS: Final = (-2, -1, 0, 1, 2)
# Forwarded/indented messages can move the whole board horizontally by about one-third of a
# cell; the fixed crop still finds the rows because three of the four row strips land inside
# cells, but the reward-icon half-cell then misses the icon. Only boards with an unclassified
# reward are retried, and only a same-state, more-complete read is accepted.
HORIZONTAL_REFINE_MIN: Final = -8
HORIZONTAL_REFINE_MAX: Final = 32
HORIZONTAL_REFINE_STEP: Final = 1

MIN_FILL_PIXELS: Final = 200
MIN_CONTENT_PIXELS: Final = 8
MIN_CONTENT_CELLS: Final = 27
LOW_FILL_CONFIDENCE: Final = 0.6
RGB_NDIM: Final = 3
RGB_CHANNELS: Final = 3
RED_MIN: Final = 8
RED_MAX: Final = 9
# The 2026-12-07 diamond icon is smaller and partly covered by a purple digit, so a handful
# of cyan/left-half-purple pixels is enough; a bag still wins first through its gold icon.
DIAMOND_CYAN_MIN: Final = 5
BAG_GOLD_PURPLE_MIN: Final = 5

BOARD_WIDTH: Final = max(CELL_X_ORIGINS) + CELL_WIDTH
BOARD_HEIGHT: Final = (BOARD_ROWS - 1) * CELL_PITCH_Y + CELL_HEIGHT


def _scale_px(value: int, scale: float) -> int:
    # The epsilon keeps half-pixel values on the larger side, matching the measured tile
    # boundaries instead of Python's round-half-to-even surprising the geometry.
    return round(value * scale + 1e-9)


@dataclass(frozen=True, slots=True)
class BoardGeometry:
    """Pixel layout of one 4x7 board.

    The reference values are the original sample geometry. ``from_scale`` multiplies every
    length by a measured UI scale, so a new recording with the same proportions does not need
    a second hand-written geometry. The row-run bounds are scaled too because they describe
    the same tile heights.
    """

    cell_x_origins: tuple[int, int, int, int]
    cell_pitch_y: int
    cell_width: int
    cell_height: int
    row_strip_offset_x: int
    row_run_min: int
    row_run_max: int

    def __post_init__(self) -> None:
        if min(self.cell_x_origins) < 0:
            raise ValueError("cell x origins must be non-negative")
        if self.cell_pitch_y <= 0 or self.cell_width <= 0 or self.cell_height <= 0:
            raise ValueError("cell dimensions must be positive")
        if self.row_run_min <= 0 or self.row_run_max < self.row_run_min:
            raise ValueError("row run bounds must be positive and ordered")

    @classmethod
    def from_scale(cls, scale: float) -> Self:
        """Return the reference geometry scaled by ``scale``."""
        if scale <= 0.0:
            raise ValueError("board scale must be positive")
        return cls(
            cell_x_origins=(
                _scale_px(CELL_X_ORIGINS[0], scale),
                _scale_px(CELL_X_ORIGINS[1], scale),
                _scale_px(CELL_X_ORIGINS[2], scale),
                _scale_px(CELL_X_ORIGINS[3], scale),
            ),
            cell_pitch_y=_scale_px(CELL_PITCH_Y, scale),
            cell_width=_scale_px(CELL_WIDTH, scale),
            cell_height=_scale_px(CELL_HEIGHT, scale),
            row_strip_offset_x=_scale_px(ROW_STRIP_OFFSET_X, scale),
            row_run_min=_scale_px(ROW_RUN_MIN, scale),
            row_run_max=_scale_px(ROW_RUN_MAX, scale),
        )

    @property
    def board_width(self) -> int:
        """Return the full board width in pixels."""
        return max(self.cell_x_origins) + self.cell_width

    @property
    def board_height(self) -> int:
        """Return the full board height in pixels."""
        return (BOARD_ROWS - 1) * self.cell_pitch_y + self.cell_height

    @property
    def wallet_y_offset(self) -> int:
        """Return the Wallet-line offset below a board top."""
        return (BOARD_ROWS - 1) * self.cell_pitch_y + self.cell_height


DEFAULT_GEOMETRY: Final = BoardGeometry.from_scale(1.0)


class CellFill(StrEnum):
    """Background fill observed inside a cell tile."""

    GREEN = "green"
    BLUE = "blue"
    RED = "red"
    GRAY = "gray"
    UNKNOWN = "unknown"


class DetectedState(StrEnum):
    """Semantic state derived from the cell background."""

    OPENED = "opened"
    POST_LOSS = "post_loss"
    BOMB = "bomb"
    UNKNOWN = "unknown"


_STATE_BY_FILL: Final = {
    CellFill.GREEN: DetectedState.OPENED,
    CellFill.BLUE: DetectedState.OPENED,
    CellFill.RED: DetectedState.BOMB,
    CellFill.GRAY: DetectedState.POST_LOSS,
    CellFill.UNKNOWN: DetectedState.UNKNOWN,
}

# Pixel fill codes are an internal detail; the order matches the override order in
# :func:`_pixel_fill_codes`, where later masks win on the rare ambiguous pixel.
_BLUE_CODE: Final = 0
_GREEN_CODE: Final = 1
_RED_CODE: Final = 2
_GRAY_CODE: Final = 3
_UNKNOWN_CODE: Final = -1
_FILL_BY_CODE: Final = {
    _BLUE_CODE: CellFill.BLUE,
    _GREEN_CODE: CellFill.GREEN,
    _RED_CODE: CellFill.RED,
    _GRAY_CODE: CellFill.GRAY,
}


class CellObservation(BaseModel):
    """One detected cell: state, optional reward, and classification confidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    coord: CellCoord
    state: DetectedState
    reward: RewardType | None = None
    fill_confidence: float = Field(ge=0.0, le=1.0)
    reward_confidence: float = Field(ge=0.0, le=1.0)
    highlighted: bool = False

    @property
    def fill_symbol(self) -> str:
        """Return a single-character fill symbol used by the grid helpers."""
        if self.state is DetectedState.BOMB:
            return "R"
        if self.state is DetectedState.POST_LOSS:
            return "X"
        if self.state is DetectedState.OPENED:
            return "B" if self.highlighted else "G"
        return "?"


class BoardObservation(BaseModel):
    """A 4x7 board detected in one frame, with row-major cells."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top: int = Field(ge=0)
    cells: tuple[CellObservation, ...]
    red_count: int = Field(ge=0, le=CELL_COUNT)
    confidence: float = Field(ge=0.0, le=1.0)
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_cells(self) -> Self:
        if len(self.cells) != CELL_COUNT:
            raise ValueError(f"board must contain exactly {CELL_COUNT} cells")
        expected = all_coords()
        actual = tuple(cell.coord for cell in self.cells)
        if actual != expected:
            raise ValueError("cells must be every coordinate in row-major order")
        if sum(cell.state is DetectedState.BOMB for cell in self.cells) != self.red_count:
            raise ValueError("red_count does not match the number of bomb cells")
        return self

    def grid_rows(self) -> tuple[str, ...]:
        """Return the fill grid as seven four-character rows."""
        return tuple(
            "".join(self.cells[row * BOARD_COLS + col].fill_symbol for col in range(BOARD_COLS))
            for row in range(BOARD_ROWS)
        )

    def grid_string(self) -> str:
        """Return the fill grid joined with ``/`` (for example ``GXXX/RRXX/...``)."""
        return "/".join(self.grid_rows())

    def reward_rows(self) -> tuple[str, ...]:
        """Return reward rows using ``D`` diamond, ``M`` money bag, ``?`` unknown, ``-`` bomb."""
        symbols = {"diamond": "D", "money_bag": "M"}
        rows: list[str] = []
        for row in range(BOARD_ROWS):
            row_chars: list[str] = []
            for col in range(BOARD_COLS):
                cell = self.cells[row * BOARD_COLS + col]
                if cell.state is DetectedState.BOMB:
                    row_chars.append("-")
                elif cell.reward is None:
                    row_chars.append("?")
                else:
                    row_chars.append(symbols[cell.reward.value])
            rows.append("".join(row_chars))
        return tuple(rows)


@dataclass(frozen=True, slots=True)
class _BoardRead:
    cells: tuple[CellObservation, ...]
    red_count: int
    content_cells: int
    known_cells: int


def classify_cell(cell_rgb: np.ndarray, coord: CellCoord) -> CellObservation:
    """Classify one cell tile by its modal background fill and reward-content pixels.

    Args:
        cell_rgb: RGB tile with shape ``(height, width, 3)``.
        coord: Board coordinate to attach to the observation.

    Returns:
        The cell observation; ``reward`` is ``None`` when no icon is confidently detected.

    Raises:
        ValueError: If ``cell_rgb`` is not an RGB array.
    """
    if cell_rgb.ndim != RGB_NDIM or cell_rgb.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an RGB cell tile, got shape {cell_rgb.shape}")

    fill, fill_pixels = _modal_fill(cell_rgb)
    state = _STATE_BY_FILL[fill]
    total_pixels = int(cell_rgb.shape[0] * cell_rgb.shape[1])
    fill_confidence = 0.0 if total_pixels == 0 else fill_pixels / total_pixels

    if state is DetectedState.BOMB:
        reward, reward_confidence = None, 1.0
    elif state is DetectedState.UNKNOWN:
        reward, reward_confidence = None, 0.0
    else:
        # The reward icon occupies the left part of the cell; the number sits to its right.
        # Counting the whole tile lets a blue/cyan digit 1 masquerade as a cyan diamond.
        reward_region = cell_rgb[:, : cell_rgb.shape[1] // 2]
        gold, _, purple = _content_counts(reward_region)
        # A cyan diamond icon can sit slightly right of centre; a cyan number 1 on a bag
        # never wins because the left-side gold bag is checked first.
        _, cyan_full, _ = _content_counts(cell_rgb)
        reward, reward_confidence = _reward_from_content(gold, cyan_full, purple)

    return CellObservation(
        coord=coord,
        state=state,
        reward=reward,
        fill_confidence=fill_confidence,
        reward_confidence=reward_confidence,
        highlighted=fill is CellFill.BLUE,
    )


def detect_boards(
    image: np.ndarray,
    geometry: BoardGeometry | None = None,
) -> list[BoardObservation]:
    """Detect every valid 4x7 sweeper board in a cropped frame.

    Args:
        image: RGB frame with shape ``(height, width, 3)``.
        geometry: Board pixel layout. ``None`` uses the original sample geometry.

    Returns:
        Boards sorted by ``top``, without overlapping duplicates. An empty list means no
        valid board was found; rejected candidates are never returned.

    Raises:
        ValueError: If ``image`` is not an RGB array.
    """
    if image.ndim != RGB_NDIM or image.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected an RGB frame, got shape {image.shape}")
    layout = DEFAULT_GEOMETRY if geometry is None else geometry
    height = int(image.shape[0])
    width = int(image.shape[1])
    if width < layout.board_width or height < layout.board_height:
        return []

    row_tops = _row_tops(image, layout)
    candidates = _candidate_tops(row_tops, height, layout)
    found: list[BoardObservation] = []
    for candidate in sorted(candidates):
        best: tuple[tuple[int, int, int], int, _BoardRead] | None = None
        for delta in REFINE_DELTAS:
            top = candidate + delta
            if top < 0 or top > height - layout.board_height:
                continue
            read = _read_board(image, top, layout)
            if read is None:
                continue
            if not _is_valid(read):
                continue
            score = (read.content_cells, read.known_cells, -abs(delta))
            if best is None or score > best[0]:
                best = (score, top, read)
        if best is not None:
            _, top, read = best
            read = _refine_horizontal_read(image, top, layout, read)
            found.append(_make_observation(top, read))

    found.sort(key=lambda board: board.top)
    kept: list[BoardObservation] = []
    for board in found:
        if kept and board.top - kept[-1].top < layout.board_height:
            continue
        kept.append(board)
    return kept


def annotate_detections(
    image: np.ndarray,
    boards: Sequence[BoardObservation],
    geometry: BoardGeometry | None = None,
) -> np.ndarray:
    """Draw board boxes, cell boxes, and state/reward labels for calibration.

    Args:
        image: RGB frame to annotate; it is not modified.
        boards: Detected boards previously produced by :func:`detect_boards`.
        geometry: Board pixel layout used for the boxes. ``None`` uses the sample geometry.

    Returns:
        A new RGB ``uint8`` image with the overlay drawn.

    Raises:
        RuntimeError: If OpenCV from the vision extra is not installed.
    """
    try:
        import cv2  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("annotate_detections requires the 'vision' extra (OpenCV)") from exc

    layout = DEFAULT_GEOMETRY if geometry is None else geometry
    canvas = np.array(image, dtype=np.uint8, copy=True)
    colors = {
        DetectedState.BOMB: (0, 0, 255),
        DetectedState.POST_LOSS: (170, 170, 170),
        DetectedState.OPENED: (0, 255, 0),
        DetectedState.UNKNOWN: (0, 165, 255),
    }
    left = min(layout.cell_x_origins)
    right = max(layout.cell_x_origins) + layout.cell_width
    for board in boards:
        bottom = board.top + layout.board_height
        cv2.rectangle(canvas, (left, board.top), (right, bottom), (0, 255, 0), 1)
        for cell in board.cells:
            x = layout.cell_x_origins[cell.coord.col]
            y = board.top + cell.coord.row * layout.cell_pitch_y
            cv2.rectangle(
                canvas,
                (x, y),
                (x + layout.cell_width, y + layout.cell_height),
                colors[cell.state],
                1,
            )
            cv2.putText(
                canvas,
                _annotation_label(cell),
                (x + 2, y + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return canvas


def _annotation_label(cell: CellObservation) -> str:
    label = cell.fill_symbol
    if cell.reward is RewardType.DIAMOND:
        label += "D"
    elif cell.reward is RewardType.MONEY_BAG:
        label += "M"
    return label


def _pixel_fill_codes(pixels: np.ndarray) -> np.ndarray:
    r = pixels[..., 0].astype(np.int32)
    g = pixels[..., 1].astype(np.int32)
    b = pixels[..., 2].astype(np.int32)
    codes = np.full(r.shape, _UNKNOWN_CODE, dtype=np.int8)

    blue = (b - r > 40) & (b > 110) & (r < 110) & (g < 125)  # noqa: PLR2004
    green = (g - r > 35) & (g > 65) & (b < 120) & (r < 80)  # noqa: PLR2004
    red = (r - g > 35) & (r > 85) & (g < 95)  # noqa: PLR2004
    spread = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    # Two calibrated neutral bands: the original bright gray fill and the darker gray of the
    # 2026-12-07 UI. The dark band stops above the gap colour to avoid classifying background
    # as a cell, and the legacy band keeps the original recording and fixtures unchanged.
    gray_legacy = (r >= 59) & (g >= 59) & (b >= 67) & (spread <= 22)  # noqa: PLR2004
    gray_dark = (
        (r >= 38)  # noqa: PLR2004
        & (r <= 49)  # noqa: PLR2004
        & (g >= 37)  # noqa: PLR2004
        & (g <= 48)  # noqa: PLR2004
        & (b >= 42)  # noqa: PLR2004
        & (b <= 53)  # noqa: PLR2004
        & (spread <= 18)  # noqa: PLR2004
    )
    gray = gray_legacy | gray_dark

    # Assignment order mirrors the calibration script so ambiguous pixels resolve the same
    # way: green overrides blue, red overrides both, gray is the most permissive fallback.
    codes[blue] = _BLUE_CODE
    codes[green] = _GREEN_CODE
    codes[red] = _RED_CODE
    codes[gray] = _GRAY_CODE
    return codes


def _modal_fill(cell: np.ndarray) -> tuple[CellFill, int]:
    codes = _pixel_fill_codes(cell)
    known = codes[codes >= 0]
    counts = np.bincount(known, minlength=4)
    row = int(np.argmax(counts))
    count = int(counts[row])
    if count < MIN_FILL_PIXELS:
        return CellFill.UNKNOWN, count
    return _FILL_BY_CODE[row], count


def _content_counts(cell: np.ndarray) -> tuple[int, int, int]:
    r = cell[..., 0].astype(np.int32)
    g = cell[..., 1].astype(np.int32)
    b = cell[..., 2].astype(np.int32)
    gold = ((r > 80) & (g > 70) & (b < 135) & (r > b + 15) & (g > b + 5)).sum()  # noqa: PLR2004
    cyan = ((g > 90) & (b > 110) & (b > r + 40) & (g > r + 30) & (r < 90)).sum()  # noqa: PLR2004
    purple = ((r > 70) & (b > 100) & (b > g + 20) & (r > g + 10) & (g < 110)).sum()  # noqa: PLR2004
    return int(gold), int(cyan), int(purple)


def _reward_from_content(
    gold: int,
    cyan: int,
    purple: int,
) -> tuple[RewardType | None, float]:
    # Gold is the bag icon. Diamonds are cyan or purple; a purple number 2 can bleed into
    # the left half, but a bag with that number still has its gold icon, so gold wins.
    if gold >= BAG_GOLD_PURPLE_MIN:
        confidence = min(1.0, 0.5 + (gold - BAG_GOLD_PURPLE_MIN) / (4 * BAG_GOLD_PURPLE_MIN))
        return RewardType.MONEY_BAG, confidence
    diamond_pixels = max(cyan, purple)
    if diamond_pixels >= DIAMOND_CYAN_MIN:
        confidence = min(
            1.0,
            0.5 + (diamond_pixels - DIAMOND_CYAN_MIN) / (4 * DIAMOND_CYAN_MIN),
        )
        return RewardType.DIAMOND, confidence
    return None, 0.0


def _row_tops(image: np.ndarray, geometry: BoardGeometry) -> list[int]:
    starts: Counter[int] = Counter()
    for x in geometry.cell_x_origins:
        strip = image[:, x + geometry.row_strip_offset_x]
        codes = _pixel_fill_codes(strip)
        mask = (codes >= 0).tolist()
        run_start: int | None = None
        for y, present in enumerate([*mask, False]):
            if present and run_start is None:
                run_start = y
            elif not present and run_start is not None:
                length = y - run_start
                if geometry.row_run_min <= length <= geometry.row_run_max:
                    for near in range(run_start - 1, run_start + 2):
                        starts[near] += 1
                run_start = None

    candidates = sorted(y for y, count in starts.items() if count >= ROW_MIN_COLUMNS)
    clusters: list[list[int]] = []
    for y in candidates:
        if clusters and y - clusters[-1][-1] <= ROW_CLUSTER_TOLERANCE:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    return [round(sum(cluster) / len(cluster)) for cluster in clusters]


def _candidate_tops(
    row_tops: list[int],
    height: int,
    geometry: BoardGeometry,
) -> set[int]:
    candidates: set[int] = set()
    for observed in row_tops:
        for shift in range(MAX_TOP_SHIFT_ROWS + 1):
            candidate = observed - shift * geometry.cell_pitch_y
            if candidate < 0:
                break
            if candidate > height - geometry.board_height:
                continue
            matches = sum(
                any(
                    abs(candidate + row * geometry.cell_pitch_y - top) <= ROW_MATCH_TOLERANCE
                    for top in row_tops
                )
                for row in range(BOARD_ROWS)
            )
            if matches >= MIN_ROW_MATCHES:
                candidates.add(candidate)
    return candidates


def _read_board(
    image: np.ndarray,
    top: int,
    geometry: BoardGeometry,
) -> _BoardRead | None:
    known_cells = 0
    content_cells = 0
    red_count = 0
    cells: list[CellObservation] = []
    for row in range(BOARD_ROWS):
        y = top + row * geometry.cell_pitch_y
        for col in range(BOARD_COLS):
            x = geometry.cell_x_origins[col]
            tile = image[y : y + geometry.cell_height, x : x + geometry.cell_width]
            if tile.shape[0] != geometry.cell_height or tile.shape[1] != geometry.cell_width:
                return None
            observation = classify_cell(tile, CellCoord(col=col, row=row))
            cells.append(observation)
            if observation.state is DetectedState.UNKNOWN:
                continue
            known_cells += 1
            if observation.state is DetectedState.BOMB:
                red_count += 1
                content_cells += 1
                continue
            gold, cyan, purple = _content_counts(tile)
            if gold + cyan + purple >= MIN_CONTENT_PIXELS:
                content_cells += 1
    return _BoardRead(
        cells=tuple(cells),
        red_count=red_count,
        content_cells=content_cells,
        known_cells=known_cells,
    )


def _unknown_reward_count(read: _BoardRead) -> int:
    return sum(cell.state is not DetectedState.BOMB and cell.reward is None for cell in read.cells)


def _state_signature(read: _BoardRead) -> tuple[str, ...]:
    return tuple(cell.fill_symbol.replace("B", "G") for cell in read.cells)


def _reward_confidence(read: _BoardRead) -> float:
    return sum(
        cell.reward_confidence
        for cell in read.cells
        if cell.state is not DetectedState.BOMB and cell.reward is not None
    )


def _refine_horizontal_read(
    image: np.ndarray,
    top: int,
    layout: BoardGeometry,
    baseline: _BoardRead,
) -> _BoardRead:
    """Retry a board whose reward icons were clipped by an indented-message X shift.

    The fill grid must stay identical, so this only changes reward alignment, not cell states.
    A shifted read wins on more classified safe-cell rewards, then higher reward confidence,
    then a smaller shift; the baseline wins full ties.
    """
    baseline_missing = _unknown_reward_count(baseline)
    if baseline_missing == 0:
        return baseline
    best = baseline
    best_key = (baseline_missing, -_reward_confidence(baseline), 0)
    baseline_signature = _state_signature(baseline)
    for shift in range(
        HORIZONTAL_REFINE_MIN,
        HORIZONTAL_REFINE_MAX + 1,
        HORIZONTAL_REFINE_STEP,
    ):
        if shift == 0:
            continue
        origins = (
            layout.cell_x_origins[0] + shift,
            layout.cell_x_origins[1] + shift,
            layout.cell_x_origins[2] + shift,
            layout.cell_x_origins[3] + shift,
        )
        if origins[0] < 0 or origins[-1] + layout.cell_width > image.shape[1]:
            continue
        shifted_layout = replace(layout, cell_x_origins=origins)
        read = _read_board(image, top, shifted_layout)
        if read is None or not _is_valid(read):
            continue
        if _state_signature(read) != baseline_signature:
            continue
        key = (_unknown_reward_count(read), -_reward_confidence(read), abs(shift))
        if key < best_key:
            best = read
            best_key = key
    return best


def _is_valid(read: _BoardRead) -> bool:
    if read.known_cells != CELL_COUNT:
        return False
    if read.content_cells < MIN_CONTENT_CELLS:
        return False
    if not RED_MIN <= read.red_count <= RED_MAX:
        return False
    return any(cell.state is DetectedState.OPENED for cell in read.cells)


def _make_observation(top: int, read: _BoardRead) -> BoardObservation:
    safe_cells = [cell for cell in read.cells if cell.state is not DetectedState.BOMB]
    fill_component = sum(cell.fill_confidence for cell in read.cells) / CELL_COUNT
    content_component = read.content_cells / CELL_COUNT
    red_component = 1.0 if RED_MIN <= read.red_count <= RED_MAX else 0.0
    unknown_rewards = sum(cell.reward is None for cell in safe_cells)
    reward_component = (len(safe_cells) - unknown_rewards) / len(safe_cells) if safe_cells else 0.0
    confidence = round(
        0.4 * fill_component
        + 0.2 * content_component
        + 0.2 * red_component
        + 0.2 * reward_component,
        4,
    )

    warnings: list[str] = []
    if fill_component < LOW_FILL_CONFIDENCE:
        warnings.append("low fill confidence")
    if read.content_cells < CELL_COUNT:
        warnings.append(f"content present in {read.content_cells}/{CELL_COUNT} cells")
    if unknown_rewards:
        warnings.append(f"reward unknown in {unknown_rewards} safe cells")

    return BoardObservation(
        top=top,
        cells=read.cells,
        red_count=read.red_count,
        confidence=confidence,
        warnings=tuple(warnings),
    )
