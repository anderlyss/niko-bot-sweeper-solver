"""Qt-free scanning and overlay-geometry helpers for the live solver overlay.

The overlay separates pure decisions (which board to pick, where to place the window, how to
translate screen pixels) from Qt widgets and threads. Keeping this module free of PySide6 lets
the selection and placement rules be tested without a display or a real screenshot.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from niko_sweeper.ingest.live_board import LiveBoardObservation, detect_live_boards
from niko_sweeper.ingest.ocr import BetRewardInfo, ocr_bet_reward
from niko_sweeper.solver import SolverError
from niko_sweeper.ui.live_analysis import (
    DEFAULT_LIVE_STRATEGY,
    LiveAnalysis,
    LiveAnalysisCache,
    LiveAnalysisKey,
    LiveStrategy,
    analyze_live_board,
)

Rect = tuple[float, float, float, float]
"""``(left, top, right, bottom)`` in logical or image-pixel coordinates."""

Detector = Callable[[np.ndarray, Rect | None], Sequence[LiveBoardObservation]]
"""Detect boards in an image, dropping components inside the optional overlay rectangle."""
BetRewardReader = Callable[[np.ndarray, LiveBoardObservation], BetRewardInfo | None]
Analyzer = Callable[..., LiveAnalysis]

MAX_WARNING_BOARDS = 3
RGB_NDIM = 3
RGB_CHANNELS = 3


@dataclass(frozen=True, slots=True)
class CapturedScreen:
    """One screen capture plus the geometry needed to map pixels back to window coordinates.

    ``image`` is in device pixels (``QScreen.grabWindow`` respects the device-pixel ratio) while
    the two geometry rectangles are Qt logical pixels. The scale properties reconcile the two,
    which is what keeps DPI-scaled displays usable. ``screen_geometry`` maps the image; the
    overlay is clamped to ``available_geometry`` so it avoids taskbars.
    """

    image: np.ndarray
    screen_geometry: Rect
    available_geometry: Rect

    def __post_init__(self) -> None:
        if self.image.ndim != RGB_NDIM or self.image.shape[2] != RGB_CHANNELS:
            raise ValueError(f"expected an RGB frame, got shape {self.image.shape}")
        if self.image.shape[0] == 0 or self.image.shape[1] == 0:
            raise ValueError("captured frame must have a positive size")
        left, top, right, bottom = self.screen_geometry
        if right <= left or bottom <= top:
            raise ValueError("screen geometry must have a positive size")

    @property
    def scale_x(self) -> float:
        """Return logical pixels per captured pixel on the horizontal axis."""
        return float((self.screen_geometry[2] - self.screen_geometry[0]) / self.image.shape[1])

    @property
    def scale_y(self) -> float:
        """Return logical pixels per captured pixel on the vertical axis."""
        return float((self.screen_geometry[3] - self.screen_geometry[1]) / self.image.shape[0])

    def global_rect_to_image(self, rect: Rect) -> Rect:
        """Translate a logical global rectangle into captured-image pixels."""
        left, top, _right, _bottom = self.screen_geometry
        return (
            (rect[0] - left) / self.scale_x,
            (rect[1] - top) / self.scale_y,
            (rect[2] - left) / self.scale_x,
            (rect[3] - top) / self.scale_y,
        )

    def image_rect_to_global(self, rect: Rect) -> Rect:
        """Translate a captured-image rectangle into logical global coordinates."""
        left, top, _right, _bottom = self.screen_geometry
        return (
            left + rect[0] * self.scale_x,
            top + rect[1] * self.scale_y,
            left + rect[2] * self.scale_x,
            top + rect[3] * self.scale_y,
        )


@dataclass(frozen=True, slots=True)
class LiveScanResult:
    """Everything one scan produced for the overlay.

    ``observation`` and ``analysis`` are ``None`` when no board was found or when the board
    could not be solved. ``bet`` and ``reward`` are raw integers as read from the game, or ``None``
    when OCR could not prove them. ``board_rect`` is the board's logical global rectangle and is
    used to reposition the overlay. ``cached`` marks an analysis reused from an identical previous
    scan; the observation, amounts, and position are still fresh.
    """

    observation: LiveBoardObservation | None
    analysis: LiveAnalysis | None
    bet: int | None
    reward: int | None
    board_rect: Rect | None
    available_geometry: Rect
    warning: str | None
    cached: bool = False


@dataclass(frozen=True, slots=True)
class OverlayPlacement:
    """Chosen logical window position and the side it was placed on."""

    x: int
    y: int
    side: str


def _bounds_to_rect(bounds: tuple[int, int, int, int]) -> Rect:
    left, top, right, bottom = bounds
    return (float(left), float(top), float(right), float(bottom))


def rects_intersect(first: Rect, second: Rect) -> bool:
    """Return whether two rectangles overlap with positive area.

    Touching edges do not count as an intersection, so a board immediately beside the overlay is
    still accepted.
    """
    return (
        first[0] < second[2]
        and first[2] > second[0]
        and first[1] < second[3]
        and first[3] > second[1]
    )


def select_lowest_board(
    boards: Sequence[LiveBoardObservation],
    *,
    ignore_rect: Rect | None = None,
) -> LiveBoardObservation | None:
    """Choose the lowest board, ignoring any board that overlaps ``ignore_rect``.

    The live game stacks the newest board at the bottom of the channel, so the largest centre-y
    is the active one. The ignore rectangle is the overlay's own footprint: its painted board
    must never be fed back into detection.
    """
    candidates = [
        board
        for board in boards
        if ignore_rect is None or not rects_intersect(_bounds_to_rect(board.bounds), ignore_rect)
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda board: (
            (board.bounds[1] + board.bounds[3]) / 2.0,
            float(board.bounds[1]),
        ),
    )


def _clamp(value: float, low: float, high: float) -> float:
    if high < low:
        return low
    return max(low, min(value, high))


def compute_overlay_position(
    board: Rect,
    overlay_size: tuple[int, int],
    screen: Rect,
    *,
    gap: float = 12.0,
) -> OverlayPlacement:
    """Place the overlay beside ``board`` inside ``screen``.

    The right side is preferred with ``gap`` logical pixels between board and overlay. If the
    overlay would leave the screen on the right, the left side is used. When neither side fits
    (a very narrow screen), the side with more clearance is chosen and the window is clamped to
    the screen so it stays reachable; it may then overlap the board, which is documented as a
    small-screen limitation.
    """
    overlay_width, overlay_height = overlay_size
    screen_left, screen_top, screen_right, screen_bottom = screen
    board_left, board_top, board_right, board_bottom = board

    right_x = board_right + gap
    left_x = board_left - gap - overlay_width
    if right_x + overlay_width <= screen_right:
        side = "right"
        x = right_x
    elif left_x >= screen_left:
        side = "left"
        x = left_x
    else:
        right_space = screen_right - right_x
        left_space = left_x - screen_left
        side = "right" if right_space >= left_space else "left"
        x = right_x if side == "right" else left_x

    x = _clamp(x, screen_left, screen_right - overlay_width)
    board_center_y = (board_top + board_bottom) / 2.0
    y = board_center_y - overlay_height / 2.0
    y = _clamp(y, screen_top, screen_bottom - overlay_height)
    return OverlayPlacement(x=round(x), y=round(y), side=side)


def default_bet_reward_reader(
    image: np.ndarray,
    observation: LiveBoardObservation,
) -> BetRewardInfo | None:
    return ocr_bet_reward(image, observation.bounds, observation.scale)


def scan_captured_frame(  # noqa: PLR0913 - explicit scan dependencies
    frame: CapturedScreen,
    overlay_rect: Rect,
    *,
    detector: Detector = detect_live_boards,
    bet_reward_reader: BetRewardReader = default_bet_reward_reader,
    analyzer: Analyzer = analyze_live_board,
    strategy: LiveStrategy | None = None,
    cache: LiveAnalysisCache | None = None,
) -> LiveScanResult:
    """Detect, select, OCR, and solve one captured frame.

    This runs on a worker thread. Exceptions from detection or OCR propagate so the worker can
    report them as a scan failure; solver rejections are converted into a warning next to a
    rendered board instead of a crash. When ``strategy`` is supplied it is forwarded to the
    analyzer; leaving it ``None`` keeps the analyzer's own default. When ``cache`` is supplied,
    the solve is skipped only for an identical visible board, bet, current reward, and strategy;
    capture, detection, and OCR always run.
    """
    ignore_rect = frame.global_rect_to_image(overlay_rect)
    boards = tuple(detector(frame.image, ignore_rect))
    observation = select_lowest_board(boards, ignore_rect=ignore_rect)
    if observation is None:
        return LiveScanResult(
            observation=None,
            analysis=None,
            bet=None,
            reward=None,
            board_rect=None,
            available_geometry=frame.available_geometry,
            warning=None,
        )

    board = observation.to_board()
    info = bet_reward_reader(frame.image, observation)
    bet = info.bet if info is not None else None
    reward = info.reward if info is not None else None
    bet_amount = None if bet is None else Decimal(bet)
    reward_amount = None if reward is None else Decimal(reward)

    effective_strategy = strategy if strategy is not None else DEFAULT_LIVE_STRATEGY
    cache_key = (
        None
        if cache is None
        else LiveAnalysisKey.from_board(
            board,
            bet=bet_amount,
            current_reward=reward_amount,
            strategy=effective_strategy,
        )
    )
    analysis: LiveAnalysis | None = None
    cached = False
    if cache is not None and cache_key is not None:
        cached_analysis = cache.get(cache_key)
        if cached_analysis is not None:
            analysis = cached_analysis
            cached = True

    warning: str | None = None
    if not cached:
        try:
            if strategy is None:
                analysis = analyzer(board, bet=bet_amount, current_reward=reward_amount)
            else:
                analysis = analyzer(
                    board,
                    bet=bet_amount,
                    current_reward=reward_amount,
                    strategy=strategy,
                )
        except (SolverError, ValueError) as exc:
            analysis = None
            warning = f"Could not solve the detected board: {exc}"
        if analysis is not None and cache is not None and cache_key is not None:
            cache.store(cache_key, analysis)

    if warning is None:
        # "non-zero number" is an informational note for the manual solver; it is not an
        # ambiguity. Keep genuine warnings (whole fills, ambiguous digit colours) in the overlay.
        meaningful = [item for item in observation.warnings if "non-zero number" not in item]
        if meaningful:
            warning = "; ".join(meaningful[:MAX_WARNING_BOARDS])
            if len(meaningful) > MAX_WARNING_BOARDS:
                warning += "…"

    return LiveScanResult(
        observation=observation,
        analysis=analysis,
        bet=bet,
        reward=reward,
        board_rect=frame.image_rect_to_global(_bounds_to_rect(observation.bounds)),
        available_geometry=frame.available_geometry,
        warning=warning,
        cached=cached,
    )


__all__ = [
    "Analyzer",
    "BetRewardReader",
    "CapturedScreen",
    "Detector",
    "LiveScanResult",
    "OverlayPlacement",
    "Rect",
    "compute_overlay_position",
    "default_bet_reward_reader",
    "rects_intersect",
    "scan_captured_frame",
    "select_lowest_board",
]
