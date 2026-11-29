"""Qt-free helpers for the Review and Games screens.

The screens stay thin: queueing, filtering, export, frame lookup, edit validation, and the
correction diff live here so they can be tested without a display or a real video.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from pathlib import Path

from niko_sweeper.domain.board import CELL_COUNT, Board, Cell, CellCoord
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.domain.game import MINE_COUNTS, Game, Provenance
from niko_sweeper.ingest.config import CropProfile, IngestConfig
from niko_sweeper.ingest.frames import FrameSample, frame_at
from niko_sweeper.storage.repository import CropProfileRecord

DEFAULT_REVIEW_THRESHOLD = 0.85


@dataclass(frozen=True, slots=True)
class FieldCorrection:
    """One changed game field, ready to append to the corrections audit log."""

    field: str
    old_value: str | None
    new_value: str | None


def review_queue(games: Iterable[Game], threshold: float = DEFAULT_REVIEW_THRESHOLD) -> list[Game]:
    """Return unreviewed low-confidence games, least confident first.

    Args:
        games: Games loaded from storage.
        threshold: Games with ``confidence`` strictly below this value are queued.

    Returns:
        A new list ordered by confidence, then creation time, then id for determinism.
        Human-reviewed games are excluded from the default queue.
    """
    queued = [
        game
        for game in games
        if not game.provenance.reviewed_by_user and game.confidence < threshold
    ]
    return _sorted_by_confidence(queued)


def review_candidates(
    games: Iterable[Game],
    threshold: float = DEFAULT_REVIEW_THRESHOLD,
    *,
    show_all: bool,
) -> list[Game]:
    """Return the queue, or every game when ``show_all`` is true, least confident first.

    The default queue excludes games whose provenance is already marked reviewed, even when
    their OCR confidence is still below the threshold. ``show_all`` bypasses both filters.
    """
    ordered = _sorted_by_confidence(list(games))
    if show_all:
        return ordered
    return [
        game
        for game in ordered
        if not game.provenance.reviewed_by_user and game.confidence < threshold
    ]


def _sorted_by_confidence(games: list[Game]) -> list[Game]:
    return sorted(games, key=lambda game: (game.confidence, game.created_at, str(game.id)))


def filter_games(
    games: Iterable[Game],
    *,
    player: str = "",
    outcome: GameOutcome | None = None,
    min_confidence: float | None = None,
) -> list[Game]:
    """Return games matching a case-insensitive player substring, outcome, and confidence.

    Args:
        games: Games to filter.
        player: Substring matched against the player name; blank means no filter.
        outcome: Exact outcome to keep, or ``None`` for every outcome.
        min_confidence: Inclusive lower bound on ``confidence``, or ``None`` for no bound.

    Returns:
        Matching games in their original order.
    """
    needle = player.strip().casefold()
    result: list[Game] = []
    for game in games:
        if needle and needle not in (game.player or "").casefold():
            continue
        if outcome is not None and game.outcome is not outcome:
            continue
        if min_confidence is not None and game.confidence < min_confidence:
            continue
        result.append(game)
    return result


def export_games_jsonl(games: Iterable[Game], path: Path) -> int:
    """Write one ``Game.model_dump_json`` object per line.

    Missing parent directories are created so a nested destination path works.

    Args:
        games: Games to export.
        path: Destination file.

    Returns:
        The number of games written.

    Raises:
        OSError: If the directories or file cannot be created or written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for game in games:
            handle.write(game.model_dump_json())
            handle.write("\n")
            count += 1
    return count


def board_mine_count(board: Board, outcome: GameOutcome) -> int | None:
    """Return the mine total an outcome and complete board imply, or ``None``.

    Incomplete boards cannot distinguish hidden safe cells from mines, so they return
    ``None`` instead of guessing.
    """
    if any(cell.state is CellState.HIDDEN for cell in board.cells):
        return None
    if outcome is GameOutcome.LOSS:
        return sum(cell.state is CellState.BOMB for cell in board.cells)
    if outcome is GameOutcome.WIN:
        visible_safe = sum(
            cell.state in (CellState.REVEALED, CellState.POST_LOSS) for cell in board.cells
        )
        return CELL_COUNT - visible_safe
    return None


def derive_end_reason(board: Board, outcome: GameOutcome) -> str:
    """Return a human end reason for ``board`` and ``outcome``."""
    if outcome is GameOutcome.LOSS:
        return "Bomb"
    if outcome is GameOutcome.WIN:
        mine_count = board_mine_count(board, outcome)
        opened = sum(cell.state is CellState.REVEALED for cell in board.cells)
        if mine_count in MINE_COUNTS and opened == CELL_COUNT - mine_count:
            return "Perfect clear"
        return "Cash-out"
    return "Unknown"


def build_cell(
    coord: CellCoord,
    state: CellState,
    reward: RewardType | None,
    adjacent_mines: int | None,
) -> Cell:
    """Build a valid cell from side-editor values.

    Hidden and bomb cells drop any reward and number. Revealed and gray cells require a
    reward; their number may stay unknown because the ingest pipeline does not read numbers.

    Args:
        coord: Cell position.
        state: Selected visibility state.
        reward: Selected reward, ignored for hidden and bomb cells.
        adjacent_mines: Selected number in ``0..4``, ignored for hidden and bomb cells.

    Returns:
        A validated cell with confidence ``1.0`` because a human entered it.

    Raises:
        ValueError: If a revealed or gray cell has no reward.
    """
    if state in (CellState.HIDDEN, CellState.BOMB):
        reward = None
        adjacent_mines = None
    elif reward is None:
        raise ValueError("Revealed and gray cells need a reward: money bag or diamond.")
    return Cell(
        coord=coord,
        state=state,
        adjacent_mines=adjacent_mines,
        reward=reward,
        confidence=1.0,
    )


def validate_review_board(board: Board, outcome: GameOutcome) -> None:
    """Reject boards that cannot represent a completed round.

    Args:
        board: The edited board.
        outcome: The selected outcome.

    Raises:
        ValueError: If a cell is still hidden or the mine total is not 8 or 9.
    """
    if any(cell.state is CellState.HIDDEN for cell in board.cells):
        raise ValueError("The board is incomplete: every cell must be revealed, gray, or a bomb.")
    if outcome in (GameOutcome.WIN, GameOutcome.LOSS):
        bombs = sum(cell.state is CellState.BOMB for cell in board.cells)
        if bombs not in MINE_COUNTS:
            raise ValueError(f"A final board must show 8 or 9 mines; this board shows {bombs}.")


def apply_review(  # noqa: PLR0913 - mirrors the review form fields
    original: Game,
    *,
    player: str | None,
    bet: Decimal,
    payout: Decimal | None,
    outcome: GameOutcome,
    notes: str | None,
    board: Board,
) -> Game:
    """Build a frozen reviewed game, preserving identity, time, and provenance.

    The mine total is left unset so :class:`~niko_sweeper.domain.game.Game` derives it from
    the edited board; an invalid board is rejected before construction.

    Args:
        original: The stored game being reviewed.
        player: Corrected player name, or ``None``.
        bet: Corrected bet.
        payout: Corrected payout, or ``None`` when unknown.
        outcome: Corrected outcome.
        notes: Reviewer notes, or ``None``.
        board: Corrected board.

    Returns:
        A validated game with ``provenance.reviewed_by_user`` set to ``True`` and confidence
        ``1.0``; the original OCR confidence stays in ``provenance.ocr_confidence``.

    Raises:
        ValueError: If the board is incomplete or does not show 8 or 9 mines.
        pydantic.ValidationError: If any corrected field violates the domain model.
    """
    validate_review_board(board, outcome)
    source = original.provenance
    provenance = Provenance(
        source_path=source.source_path,
        source_sha256=source.source_sha256,
        frame_time_sec=source.frame_time_sec,
        crop_profile_id=source.crop_profile_id,
        ocr_confidence=source.ocr_confidence,
        reviewed_by_user=True,
        raw_text=source.raw_text,
    )
    return Game(
        id=original.id,
        player=player,
        bet=bet,
        payout=payout,
        payout_kind=original.payout_kind,
        outcome=outcome,
        mine_count=None,
        board=board,
        provenance=provenance,
        payout_raw=original.payout_raw,
        confidence=1.0,
        notes=notes,
        created_at=original.created_at,
    )


def corrections_for(original: Game, edited: Game) -> list[FieldCorrection]:
    """Return the field and cell differences between two game versions."""
    corrections: list[FieldCorrection] = []
    for field, old, new in (
        ("player", original.player, edited.player),
        ("bet", original.bet, edited.bet),
        ("payout", original.payout, edited.payout),
        ("outcome", original.outcome, edited.outcome),
        ("notes", original.notes, edited.notes),
    ):
        old_text, new_text = _value_text(old), _value_text(new)
        if old_text != new_text:
            corrections.append(FieldCorrection(field, old_text, new_text))

    for coord in original.board.cells:
        old_cell = original.board.get_cell(coord.coord)
        new_cell = edited.board.get_cell(coord.coord)
        prefix = f"cell:{coord.coord.col},{coord.coord.row}"
        for name, old_value, new_value in (
            ("state", old_cell.state, new_cell.state),
            ("reward", old_cell.reward, new_cell.reward),
            ("number", old_cell.adjacent_mines, new_cell.adjacent_mines),
        ):
            old_text, new_text = _value_text(old_value), _value_text(new_value)
            if old_text != new_text:
                corrections.append(FieldCorrection(f"{prefix}:{name}", old_text, new_text))
    return corrections


def _value_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


type FrameProvider = Callable[[IngestConfig, float], FrameSample | None]
type ProfileLoader = Callable[[int], CropProfileRecord | None]


@dataclass(frozen=True, slots=True)
class FrameLookup:
    """One frame lookup attempt and any reason it produced no preview."""

    frame: FrameSample | None = None
    warnings: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        """Return whether a frame was loaded."""
        return self.frame is not None


class GameFrameService:
    """Load the cropped source frame recorded in a game's provenance.

    The profile loader and frame provider are injected so tests can work without a real
    database row or video file. The default provider decodes with PyAV.
    """

    def __init__(
        self,
        *,
        profile_loader: ProfileLoader | None = None,
        frame_provider: FrameProvider = frame_at,
    ) -> None:
        self._profile_loader = profile_loader
        self._frame_provider = frame_provider

    def load(self, game: Game) -> FrameLookup:
        """Return the recorded frame, or a lookup with human-readable warnings."""
        provenance = game.provenance
        source_path = provenance.source_path
        frame_time = provenance.frame_time_sec
        profile_id = provenance.crop_profile_id
        if source_path is None or frame_time is None or profile_id is None:
            problems: list[str] = []
            if source_path is None:
                problems.append("No source video is recorded for this game.")
            if frame_time is None:
                problems.append("No frame time is recorded for this game.")
            if profile_id is None:
                problems.append("No crop profile is recorded for this game.")
            return FrameLookup(warnings=tuple(problems))

        if self._profile_loader is None:
            return FrameLookup(warnings=("No crop profile loader is configured.",))
        profile_record = self._profile_loader(profile_id)
        if profile_record is None:
            return FrameLookup(
                warnings=(f"Crop profile #{profile_id} is missing from the database.",)
            )

        try:
            profile = CropProfile(
                name=profile_record.name,
                left_px=profile_record.left_px,
                right_px=profile_record.right_px,
                top_px=profile_record.top_px,
                bottom_px=profile_record.bottom_px,
                start_sec=profile_record.start_sec,
                end_sec=profile_record.end_sec,
                source_width=profile_record.source_width,
                source_height=profile_record.source_height,
            )
            config = IngestConfig(video_path=Path(source_path), crop=profile)
            frame = self._frame_provider(config, frame_time)
        except (OSError, RuntimeError, ValueError) as exc:
            return FrameLookup(warnings=(f"Frame could not be loaded: {exc}",))

        if frame is None:
            return FrameLookup(
                warnings=(f"No frame at {frame_time:.2f} s for this video and crop.",)
            )
        return FrameLookup(frame=frame)
