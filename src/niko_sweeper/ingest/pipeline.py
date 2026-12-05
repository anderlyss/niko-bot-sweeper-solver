"""Assemble detected boards and OCR text into validated games."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from niko_sweeper.domain.board import Board, Cell
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind
from niko_sweeper.domain.game import MAX_BET, MIN_BET, Game, Provenance
from niko_sweeper.ingest.board import (
    BOARD_HEIGHT,
    BoardObservation,
    DetectedState,
    annotate_detections,
    detect_boards,
)
from niko_sweeper.ingest.config import IngestConfig
from niko_sweeper.ingest.frames import FrameSample, iter_cropped_frames
from niko_sweeper.ingest.ocr import (
    HeaderInfo,
    IngestEndReason,
    OcrText,
    WalletInfo,
    infer_end_reason,
    ocr_board_header,
    ocr_board_wallet,
    ocr_player_line,
    parse_header,
    parse_player,
    parse_wallet,
)

PROGRESS_EVERY_FRAMES: int = 20
HASH_CHUNK_SIZE: int = 1024 * 1024
DEBUG_BOARD_MARGIN_TOP: int = 60
DEBUG_BOARD_MARGIN_BOTTOM: int = 45

_STATE_BY_DETECTION = {
    DetectedState.OPENED: CellState.REVEALED,
    DetectedState.POST_LOSS: CellState.POST_LOSS,
    DetectedState.BOMB: CellState.BOMB,
}


class GameBuildError(ValueError):
    """Raised when a board/text pair cannot become a valid game."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class IngestRejection:
    """One board that was not turned into a game."""

    frame_time_sec: float
    board_top: int
    reason: str


@dataclass(frozen=True, slots=True)
class IngestStats:
    """Aggregate counts for an ingest run."""

    frames_seen: int
    boards_found: int
    games: int
    duplicates: int
    rejected: int
    rejected_by_reason: dict[str, int]


@dataclass(slots=True)
class IngestResult:
    """Games produced by an ingest run plus the evidence for dropped boards."""

    games: list[Game]
    rejected: list[IngestRejection]
    frames_seen: int
    boards_found: int
    duplicates: int
    warnings: list[str] = field(default_factory=list)

    @property
    def rejections(self) -> list[IngestRejection]:
        """Alias for :attr:`rejected`."""
        return self.rejected

    @property
    def rejection_counts(self) -> dict[str, int]:
        """Return rejection counts keyed by machine-readable reason."""
        return dict(Counter(rejection.reason for rejection in self.rejected))

    def stats(self) -> IngestStats:
        """Return aggregate counts for reports and ingest-job counters."""
        return IngestStats(
            frames_seen=self.frames_seen,
            boards_found=self.boards_found,
            games=len(self.games),
            duplicates=self.duplicates,
            rejected=len(self.rejected),
            rejected_by_reason=self.rejection_counts,
        )


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Video properties probed before persistence; all values are optional."""

    duration_sec: float | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    sha256: str | None = None


type ProgressCallback = Callable[[int], None]
type CancelCheck = Callable[[], bool]


def build_game(  # noqa: PLR0913, PLR0917 - board and OCR evidence are provenance inputs
    board: BoardObservation,
    image: np.ndarray,
    header: HeaderInfo | None,
    wallet: WalletInfo | None,
    player: str | None,
    video_sha256: str,
    source_path: str | Path,
    frame_time_sec: float,
    crop_profile_id: int | None = None,
    *,
    warnings: list[str] | None = None,
) -> Game:
    """Build a complete final-board :class:`Game` from detection and OCR evidence.

    Args:
        board: Detected 4x7 board.
        image: Cropped source frame; currently unused but kept for provenance tooling.
        header: Parsed summary header, or ``None``.
        wallet: Parsed wallet, or ``None`` when the bet cannot be recovered.
        player: Normalized player name, or ``None``.
        video_sha256: Hash of the source video.
        source_path: Source video path recorded in provenance.
        frame_time_sec: Frame timestamp recorded in provenance.
        crop_profile_id: Stored crop-profile id, filled in by persistence.
        warnings: Optional list that receives contradiction messages.

    Returns:
        A validated immutable game.

    Raises:
        GameBuildError: If the wallet, end reason, rewards, bet, or game invariants fail.
    """
    del image  # The detector already consumed the pixels; rebuilds use the board only.
    flagged = warnings if warnings is not None else []

    if wallet is None:
        raise GameBuildError("missing wallet")

    gray_cells = sum(cell.state is DetectedState.POST_LOSS for cell in board.cells)
    end_reason = infer_end_reason(header, wallet, gray_cells, flagged)
    if end_reason is IngestEndReason.UNKNOWN:
        raise GameBuildError("unknown end reason")
    if not MIN_BET <= wallet.bet <= MAX_BET:
        raise GameBuildError(f"invalid bet: {wallet.bet}")

    payout = 0 if end_reason is IngestEndReason.BOMB else wallet.balance
    if payout - wallet.bet != wallet.net:
        raise GameBuildError(
            f"net mismatch: payout {payout} - bet {wallet.bet} != net {wallet.net}"
        )

    cells = _build_cells(board)
    confidence = _combined_confidence(board, header, wallet)
    raw_text = _raw_text(header, wallet, player)

    try:
        return Game(
            player=player,
            bet=Decimal(wallet.bet),
            payout=Decimal(payout),
            payout_kind=PayoutKind.GROSS,
            outcome=GameOutcome.LOSS if end_reason is IngestEndReason.BOMB else GameOutcome.WIN,
            mine_count=board.red_count,
            board=Board(cells=cells),
            payout_raw=wallet.raw_text,
            provenance=Provenance(
                source_path=str(source_path),
                source_sha256=video_sha256,
                frame_time_sec=frame_time_sec,
                crop_profile_id=crop_profile_id,
                ocr_confidence=confidence,
                reviewed_by_user=False,
                raw_text=raw_text,
            ),
            confidence=confidence,
            created_at=datetime.now(UTC),
        )
    except ValueError as exc:
        raise GameBuildError(f"game validation: {exc}") from exc


class IngestCollector:
    """Accumulate games, rejections, and deduplicated boards for one video.

    The collector is the test seam: callers can inject a :class:`BoardObservation` and
    parsed OCR values without decoding a video.
    """

    def __init__(
        self,
        *,
        video_sha256: str,
        source_path: str | Path,
        crop_profile_id: int | None = None,
    ) -> None:
        self._video_sha256 = video_sha256
        self._source_path = source_path
        self._crop_profile_id = crop_profile_id
        self._games: dict[tuple[str, int, int, str], Game] = {}
        self.rejected: list[IngestRejection] = []
        self.warnings: list[str] = []
        self.duplicates = 0

    def add(  # noqa: PLR0913 - optional image and player are provenance inputs
        self,
        board: BoardObservation,
        *,
        header: HeaderInfo | None,
        wallet: WalletInfo | None,
        player: str | None,
        frame_time_sec: float,
        image: np.ndarray | None = None,
        require_header: bool = False,
        min_confidence: float = 0.0,
    ) -> Game | None:
        """Build and record one detection, or record why it was rejected."""
        if require_header and (header is None or header.reason is IngestEndReason.UNKNOWN):
            self._reject(frame_time_sec, board.top, "header missing or unknown")
            return None
        if wallet is None:
            self._reject(frame_time_sec, board.top, "missing wallet")
            return None
        try:
            game = build_game(
                board,
                np.empty((0, 0, 3), dtype=np.uint8) if image is None else image,
                header,
                wallet,
                player,
                self._video_sha256,
                self._source_path,
                frame_time_sec,
                self._crop_profile_id,
                warnings=self.warnings,
            )
        except GameBuildError as exc:
            self._reject(frame_time_sec, board.top, exc.reason)
            return None

        if game.confidence < min_confidence:
            self._reject(
                frame_time_sec,
                board.top,
                f"confidence {game.confidence:.3f} below {min_confidence:.3f}",
            )
            return None

        key = _dedup_key(board, wallet, _game_end_reason(game))
        existing = self._games.get(key)
        if existing is not None:
            self.duplicates += 1
            if game.confidence > existing.confidence:
                self._games[key] = game
            return None
        self._games[key] = game
        return game

    def result(self, *, frames_seen: int, boards_found: int) -> IngestResult:
        """Freeze the collected evidence into an :class:`IngestResult`."""
        games = sorted(
            self._games.values(),
            key=lambda game: (game.provenance.frame_time_sec or 0.0, str(game.id)),
        )
        return IngestResult(
            games=games,
            rejected=list(self.rejected),
            frames_seen=frames_seen,
            boards_found=boards_found,
            duplicates=self.duplicates,
            warnings=list(self.warnings),
        )

    def _reject(self, frame_time_sec: float, board_top: int, reason: str) -> None:
        self.rejected.append(
            IngestRejection(frame_time_sec=frame_time_sec, board_top=board_top, reason=reason)
        )


def ingest_video(  # noqa: PLR0913 - explicit ingest controls
    config: IngestConfig,
    *,
    max_frames: int | None = None,
    debug_dir: Path | None = None,
    ocr_dedup_window_sec: float = 0.0,
    require_header: bool = False,
    min_confidence: float = 0.0,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
) -> IngestResult:
    """Run board detection and OCR over a video and return validated games.

    Args:
        config: Video, crop profile, cuts, and sampling stride.
        max_frames: Stop after this many sampled frames when given.
        debug_dir: Optional directory for annotated frames and board crops.
        ocr_dedup_window_sec: Skip OCR for the same ``(top, grid)`` seen within this many
            seconds. Zero preserves one OCR pass per detected board.
        progress: Optional callback receiving the sampled-frame count every
            :data:`PROGRESS_EVERY_FRAMES` frames.
        should_cancel: Optional cooperative cancellation check, consulted before each
            sampled frame. When it becomes true the run stops and returns the games
            collected so far with a warning instead of raising.

    Returns:
        The games and rejection evidence for the sampled window.

    Raises:
        OSError: If the video cannot be read or the hash cannot be computed.
        RuntimeError: If the vision extra (PyAV) is not installed.
    """
    sha256 = file_sha256(config.video_path)
    collector = IngestCollector(video_sha256=sha256, source_path=config.video_path)
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    frames_seen = 0
    boards_found = 0
    cancelled = False
    last_ocr: dict[tuple[tuple[str, ...], ...], float] = {}
    for frame in iter_cropped_frames(config):
        if max_frames is not None and frames_seen >= max_frames:
            break
        if should_cancel is not None and should_cancel():
            cancelled = True
            break
        frames_seen += 1
        boards = detect_boards(frame.image)
        boards_found += len(boards)
        if debug_dir is not None:
            _write_debug_frame(debug_dir, frame, boards)
        for board in boards:
            if ocr_dedup_window_sec > 0.0:
                key = (tuple(row.replace("B", "G") for row in board.grid_rows()),)
                previous = last_ocr.get(key)
                if previous is not None and frame.time_sec - previous < ocr_dedup_window_sec:
                    continue
                last_ocr[key] = frame.time_sec
            _ingest_board(
                collector,
                frame,
                board,
                debug_dir,
                require_header=require_header,
                min_confidence=min_confidence,
            )
        if progress is not None and (
            frames_seen % PROGRESS_EVERY_FRAMES == 0
            or (max_frames is not None and frames_seen >= max_frames)
        ):
            progress(frames_seen)

    result = collector.result(frames_seen=frames_seen, boards_found=boards_found)
    if cancelled:
        result.warnings.append(
            f"Cancelled after {frames_seen} frames; results are partial and may be incomplete."
        )
    return result


def _ingest_board(  # noqa: PLR0913 - explicit ingest controls
    collector: IngestCollector,
    frame: FrameSample,
    board: BoardObservation,
    debug_dir: Path | None,
    *,
    require_header: bool,
    min_confidence: float,
) -> None:
    header_text = ocr_board_header(frame.image, board.top)
    wallet_text = ocr_board_wallet(frame.image, board.top)
    player_text = ocr_player_line(frame.image, board.top)

    header = _header(header_text)
    wallet = _wallet(wallet_text)
    player = parse_player(player_text.text) if player_text is not None else None

    collector.add(
        board,
        header=header,
        wallet=wallet,
        player=player,
        frame_time_sec=frame.time_sec,
        image=frame.image,
        require_header=require_header,
        min_confidence=min_confidence,
    )
    if debug_dir is not None:
        _write_debug_board(debug_dir, frame, board)


def _header(text: OcrText | None) -> HeaderInfo | None:
    return None if text is None else parse_header(text.text, text.confidence)


def _wallet(text: OcrText | None) -> WalletInfo | None:
    return None if text is None else parse_wallet(text.text, text.confidence)


def _build_cells(board: BoardObservation) -> tuple[Cell, ...]:
    cells: list[Cell] = []
    for observation in board.cells:
        state = _STATE_BY_DETECTION.get(observation.state)
        if state is None:
            raise GameBuildError(
                f"unknown cell state at ({observation.coord.col}, {observation.coord.row})"
            )
        if state is CellState.BOMB:
            cells.append(Cell(coord=observation.coord, state=CellState.BOMB))
            continue
        if observation.reward is None:
            raise GameBuildError(
                f"missing reward at ({observation.coord.col}, {observation.coord.row})"
            )
        cells.append(
            Cell(
                coord=observation.coord,
                state=state,
                adjacent_mines=None,
                reward=observation.reward,
                confidence=min(
                    observation.fill_confidence,
                    observation.reward_confidence,
                ),
            )
        )
    return tuple(cells)


def _combined_confidence(
    board: BoardObservation,
    header: HeaderInfo | None,
    wallet: WalletInfo,
) -> float:
    values = [board.confidence, wallet.confidence]
    if header is not None:
        values.append(header.confidence)
    return round(min(1.0, max(0.0, min(values))), 4)


def _game_end_reason(game: Game) -> IngestEndReason:
    if game.outcome is GameOutcome.LOSS:
        return IngestEndReason.BOMB
    if any(cell.state is CellState.POST_LOSS for cell in game.board.cells):
        return IngestEndReason.CASH_OUT
    return IngestEndReason.PERFECT_CLEAR


def _dedup_key(
    board: BoardObservation,
    wallet: WalletInfo,
    reason: IngestEndReason,
) -> tuple[str, int, int, str]:
    normalized = tuple(row.replace("B", "G") for row in board.grid_rows())
    return ("/".join(normalized), wallet.balance, wallet.net, reason.value)


def _raw_text(
    header: HeaderInfo | None,
    wallet: WalletInfo,
    player: str | None,
) -> str:
    parts = [wallet.raw_text]
    if header is not None and header.raw_text:
        parts.insert(0, header.raw_text)
    if player:
        parts.append(player)
    return " | ".join(part for part in parts if part)


def file_sha256(path: Path, chunk_size: int = HASH_CHUNK_SIZE) -> str:
    """Return the hex SHA-256 of a file, streaming it in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_games_jsonl(games: Iterable[Game], path: Path) -> None:
    """Write games as deterministic newline-delimited JSON.

    The parent directory is created; an empty sequence produces an empty file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [game.model_dump_json() for game in games]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def probe_video_metadata(path: Path) -> VideoMetadata | None:
    """Probe duration, FPS, and resolution with PyAV.

    Returns ``None`` when PyAV is unavailable or the container cannot be opened, so JSONL
    output is never blocked by metadata probing.
    """
    try:
        import av  # noqa: PLC0415
    except ImportError:  # pragma: no cover - depends on optional extra
        return None

    try:
        container = av.open(str(path))
        try:
            stream = container.streams.video[0]
            duration = _container_duration(container, av)
            fps = float(stream.average_rate) if stream.average_rate is not None else None
            width = int(stream.codec_context.width) if stream.codec_context.width else None
            height = int(stream.codec_context.height) if stream.codec_context.height else None
        finally:
            container.close()
    except Exception:
        return None
    return VideoMetadata(
        duration_sec=duration,
        fps=fps,
        width=width,
        height=height,
    )


def _container_duration(container: Any, av_module: Any) -> float | None:
    if container.duration is None:
        return None
    return float(container.duration / av_module.time_base)


def _write_debug_frame(
    debug_dir: Path,
    frame: FrameSample,
    boards: Sequence[BoardObservation],
) -> None:
    from PIL import Image  # noqa: PLC0415

    annotated = annotate_detections(frame.image, boards)
    name = f"frame_{round(frame.time_sec * 1000):09d}.png"
    Image.fromarray(annotated).save(debug_dir / name)


def _write_debug_board(
    debug_dir: Path,
    frame: FrameSample,
    board: BoardObservation,
) -> None:
    from PIL import Image  # noqa: PLC0415

    y0 = max(0, board.top - DEBUG_BOARD_MARGIN_TOP)
    y1 = min(frame.height, board.top + BOARD_HEIGHT + DEBUG_BOARD_MARGIN_BOTTOM)
    crop = frame.image[y0:y1]
    name = f"board_{round(frame.time_sec * 1000):09d}_{board.top:04d}.png"
    Image.fromarray(crop).save(debug_dir / name)
