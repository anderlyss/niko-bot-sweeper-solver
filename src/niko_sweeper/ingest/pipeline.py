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
    BoardGeometry,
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
BET_MAP_TIME_PREVIEW: int = 8
# Production Wallet balances are cumulative, so two sightings with the same ``(balance, net)``
# are the same round unless a different round intervened. Scrolling can show one round twice
# within a fraction of a second; observed duplicate gaps were 0.15-0.6 s. Two seconds is a
# deliberately conservative bound that still rejects a duplicate seen after real play moved on.
PRODUCTION_DUPLICATE_WINDOW_SEC: float = 2.0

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


class BetMapMismatchError(ValueError):
    """Raised when the supplied non-bomb bets do not match the parsed rounds."""

    def __init__(self, expected: int, parsed: int, times: Sequence[float]) -> None:
        self.expected = expected
        self.parsed = parsed
        self.times = tuple(times)
        sample = ", ".join(f"{time:.2f}s" for time in self.times[:BET_MAP_TIME_PREVIEW])
        suffix = (
            ""
            if parsed <= BET_MAP_TIME_PREVIEW
            else f", ... (+{parsed - BET_MAP_TIME_PREVIEW} more)"
        )
        super().__init__(
            f"bet map has {expected} non-BOOM bets but {parsed} non-BOOM games were parsed"
            f" (appearance times: {sample}{suffix}); refusing to guess or skip"
        )


@dataclass(frozen=True, slots=True)
class _PendingGame:
    board: BoardObservation
    header: HeaderInfo | None
    wallet: WalletInfo
    player: str | None
    frame_time_sec: float
    first_seen_sec: float
    end_reason: IngestEndReason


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
    bet_override: int | None = None,
    bet_source: str | None = None,
    production_wallet: bool = False,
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
        bet_override: User-supplied non-bomb bet. When set, the production wallet balance is
            cumulative, so ``payout = bet + net`` instead of the test-environment
            ``payout = balance_after``.
        bet_source: Optional provenance note explaining where the bet came from.
        production_wallet: Trust a negative net for a BOOM header even when the cumulative
            balance is not zero.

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
    end_reason = infer_end_reason(
        header,
        wallet,
        gray_cells,
        flagged,
        production_wallet=production_wallet,
    )
    if end_reason is IngestEndReason.UNKNOWN:
        raise GameBuildError("unknown end reason")

    if end_reason is IngestEndReason.BOMB:
        # A bomb always loses exactly the bet; this is also the test-environment result when
        # balance_after is zero, so the old path keeps the same value.
        bet = -wallet.net
        payout = 0
        if not MIN_BET <= bet <= MAX_BET:
            raise GameBuildError(f"invalid bet: {bet}")
    elif bet_override is not None:
        bet = bet_override
        if not MIN_BET <= bet <= MAX_BET:
            raise GameBuildError(f"invalid bet: {bet}")
        payout = bet + wallet.net
        if payout < 0:
            raise GameBuildError(f"invalid payout: {payout} for bet {bet} and net {wallet.net}")
    else:
        bet = wallet.bet
        payout = wallet.balance
        if not MIN_BET <= bet <= MAX_BET:
            raise GameBuildError(f"invalid bet: {bet}")
        if payout - bet != wallet.net:
            raise GameBuildError(f"net mismatch: payout {payout} - bet {bet} != net {wallet.net}")

    cells = _build_cells(board)
    confidence = _combined_confidence(board, header, wallet)
    raw_text = _raw_text(header, wallet, player)
    notes = _bet_notes(bet_source)

    try:
        return Game(
            player=player,
            bet=Decimal(bet),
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
            notes=notes,
            created_at=datetime.now(UTC),
        )
    except ValueError as exc:
        raise GameBuildError(f"game validation: {exc}") from exc


def _bet_notes(bet_source: str | None) -> str | None:
    if bet_source == "user_bet_map":
        return (
            "bet user-supplied from local sidecar (non-BOOM order); "
            "payout = bet + net, wallet balance is cumulative"
        )
    if bet_source == "bomb_net":
        return "bet derived as -net for a BOOM; wallet balance is cumulative"
    return None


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
        bet_map: Sequence[int] | None = None,
    ) -> None:
        self._video_sha256 = video_sha256
        self._source_path = source_path
        self._crop_profile_id = crop_profile_id
        self._bet_map = tuple(bet_map) if bet_map is not None else None
        self._games: dict[str, Game] = {}
        self._pending: dict[str, _PendingGame] = {}
        self.rejected: list[IngestRejection] = []
        self.warnings: list[str] = []
        self.duplicates = 0
        self._finalized = False

    def add(  # noqa: PLR0911, PLR0913 - optional image and player are provenance inputs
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
        if self._bet_map is not None:
            return self._add_pending(
                board,
                header,
                wallet,
                player,
                frame_time_sec,
                min_confidence,
            )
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

    def _add_pending(  # noqa: PLR0913, PLR0917 - evidence fields mirror build_game inputs
        self,
        board: BoardObservation,
        header: HeaderInfo | None,
        wallet: WalletInfo,
        player: str | None,
        frame_time_sec: float,
        min_confidence: float,
    ) -> Game | None:
        gray_cells = sum(cell.state is DetectedState.POST_LOSS for cell in board.cells)
        end_reason = infer_end_reason(
            header,
            wallet,
            gray_cells,
            self.warnings,
            production_wallet=True,
        )
        if end_reason is IngestEndReason.UNKNOWN:
            self._reject(frame_time_sec, board.top, "unknown end reason")
            return None
        confidence = _combined_confidence(board, header, wallet)
        if confidence < min_confidence:
            self._reject(
                frame_time_sec,
                board.top,
                f"confidence {confidence:.3f} below {min_confidence:.3f}",
            )
            return None
        key = _grid_key(board)
        pending = _PendingGame(
            board=board,
            header=header,
            wallet=wallet,
            player=player,
            frame_time_sec=frame_time_sec,
            first_seen_sec=frame_time_sec,
            end_reason=end_reason,
        )
        existing = self._pending.get(key)
        if existing is not None:
            self.duplicates += 1
            if _pending_rank(pending) > _pending_rank(existing):
                pending = _PendingGame(
                    board=pending.board,
                    header=pending.header,
                    wallet=pending.wallet,
                    player=pending.player,
                    frame_time_sec=pending.frame_time_sec,
                    first_seen_sec=existing.first_seen_sec,
                    end_reason=pending.end_reason,
                )
                self._pending[key] = pending
            return None
        self._pending[key] = pending
        return None

    def result(self, *, frames_seen: int, boards_found: int) -> IngestResult:
        """Freeze the collected evidence into an :class:`IngestResult`."""
        self._finalize_pending()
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

    def _finalize_pending(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        if self._bet_map is None:
            return
        self._collapse_production_wallet_duplicates()
        ordered = sorted(
            self._pending.values(),
            key=lambda pending: (pending.first_seen_sec, pending.board.top),
        )
        bombs = [pending for pending in ordered if pending.end_reason is IngestEndReason.BOMB]
        non_bombs = [
            pending for pending in ordered if pending.end_reason is not IngestEndReason.BOMB
        ]
        if len(non_bombs) != len(self._bet_map):
            raise BetMapMismatchError(
                expected=len(self._bet_map),
                parsed=len(non_bombs),
                times=[pending.first_seen_sec for pending in non_bombs],
            )
        for pending in bombs:
            try:
                game = build_game(
                    pending.board,
                    np.empty((0, 0, 3), dtype=np.uint8),
                    pending.header,
                    pending.wallet,
                    pending.player,
                    self._video_sha256,
                    self._source_path,
                    pending.frame_time_sec,
                    self._crop_profile_id,
                    warnings=self.warnings,
                    bet_source="bomb_net",
                    production_wallet=True,
                )
            except GameBuildError as exc:
                self._reject(pending.frame_time_sec, pending.board.top, exc.reason)
                continue
            self._games[_grid_key(pending.board) + "|bomb"] = game
        for pending, bet in zip(non_bombs, self._bet_map, strict=True):
            try:
                game = build_game(
                    pending.board,
                    np.empty((0, 0, 3), dtype=np.uint8),
                    pending.header,
                    pending.wallet,
                    pending.player,
                    self._video_sha256,
                    self._source_path,
                    pending.frame_time_sec,
                    self._crop_profile_id,
                    warnings=self.warnings,
                    bet_override=bet,
                    bet_source="user_bet_map",
                    production_wallet=True,
                )
            except GameBuildError as exc:
                self._reject(pending.frame_time_sec, pending.board.top, exc.reason)
                continue
            self._games[_grid_key(pending.board) + "|win"] = game

    def _collapse_production_wallet_duplicates(self) -> None:
        """Collapse adjacent production sightings that share a cumulative Wallet identity.

        The normalized-grid dedup cannot catch a scrolled round whose top row is misread as
        blue in one sighting, because blue normalizes to green while gray stays distinct. The
        cumulative Wallet is stable for one round, so adjacent matching ``(balance, net)``
        sightings within :data:`PRODUCTION_DUPLICATE_WINDOW_SEC` are merged. This pass only
        runs with a production bet map; the test-environment dedup is unchanged.
        """
        ordered = sorted(
            self._pending.values(),
            key=lambda pending: (pending.first_seen_sec, pending.board.top),
        )
        kept: list[_PendingGame] = []
        for pending in ordered:
            previous = kept[-1] if kept else None
            if (
                previous is not None
                and _wallet_identity(previous) == _wallet_identity(pending)
                and pending.first_seen_sec - previous.first_seen_sec
                <= PRODUCTION_DUPLICATE_WINDOW_SEC
            ):
                best = pending if _pending_rank(pending) > _pending_rank(previous) else previous
                self.duplicates += 1
                self._note_conflicting_duplicate_headers(previous, pending, best)
                kept[-1] = _PendingGame(
                    board=best.board,
                    header=best.header,
                    wallet=best.wallet,
                    player=best.player,
                    frame_time_sec=best.frame_time_sec,
                    first_seen_sec=previous.first_seen_sec,
                    end_reason=best.end_reason,
                )
                continue
            kept.append(pending)
        self._pending = {_grid_key(pending.board): pending for pending in kept}

    def _note_conflicting_duplicate_headers(
        self,
        previous: _PendingGame,
        pending: _PendingGame,
        best: _PendingGame,
    ) -> None:
        previous_reason = _recognized_header_reason(previous)
        pending_reason = _recognized_header_reason(pending)
        if previous_reason is None or pending_reason is None or previous_reason is pending_reason:
            return
        best_reason = _recognized_header_reason(best)
        self.warnings.append(
            f"duplicate production sighting at {previous.first_seen_sec:.2f}s and "
            f"{pending.first_seen_sec:.2f}s shares Wallet {previous.wallet.balance} "
            f"({previous.wallet.net}) but headers conflict "
            f"({previous_reason.value} vs {pending_reason.value}); kept "
            f"{best.frame_time_sec:.2f}s ({best_reason.value if best_reason else 'unknown'})"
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
    bet_map: Sequence[int] | None = None,
    progress: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
) -> IngestResult:
    """Run board detection and OCR over a video and return validated games.

    Args:
        config: Video, crop profile, cuts, sampling stride, and board scale.
        max_frames: Stop after this many sampled frames when given.
        debug_dir: Optional directory for annotated frames and board crops.
        ocr_dedup_window_sec: Skip OCR for the same ``(top, grid)`` seen within this many
            seconds. Zero preserves one OCR pass per detected board.
        require_header: Reject boards without a recognized outcome header.
        min_confidence: Reject games below this combined confidence.
        bet_map: User-supplied bets for non-BOOM games in video appearance order. When set,
            production wallet balances are read without the test-environment bet check and
            ``payout = bet + net``; a count mismatch raises instead of guessing.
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
        BetMapMismatchError: If the bet map size does not match the parsed non-BOOM games.
    """
    sha256 = file_sha256(config.video_path)
    collector = IngestCollector(
        video_sha256=sha256,
        source_path=config.video_path,
        bet_map=bet_map,
    )
    geometry = BoardGeometry.from_scale(config.board_scale)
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
        boards = detect_boards(frame.image, geometry)
        boards_found += len(boards)
        if debug_dir is not None:
            _write_debug_frame(debug_dir, frame, boards, geometry)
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
                geometry=geometry,
                scale=config.board_scale,
                require_header=require_header,
                min_confidence=min_confidence,
                production_wallet=bet_map is not None,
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
    geometry: BoardGeometry,
    scale: float,
    require_header: bool,
    min_confidence: float,
    production_wallet: bool,
) -> None:
    header_text = ocr_board_header(frame.image, board.top, scale)
    wallet_text = ocr_board_wallet(frame.image, board.top, scale)
    player_text = ocr_player_line(frame.image, board.top, scale)

    header = _header(header_text)
    wallet = _wallet(wallet_text, validate_bet=not production_wallet)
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
        _write_debug_board(debug_dir, frame, board, geometry)


def _header(text: OcrText | None) -> HeaderInfo | None:
    return None if text is None else parse_header(text.text, text.confidence)


def _wallet(text: OcrText | None, *, validate_bet: bool = True) -> WalletInfo | None:
    return (
        None
        if text is None
        else parse_wallet(text.text, text.confidence, validate_bet=validate_bet)
    )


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


def _pending_confidence(pending: _PendingGame) -> float:
    return _combined_confidence(pending.board, pending.header, pending.wallet)


def _wallet_identity(pending: _PendingGame) -> tuple[int, int]:
    return (pending.wallet.balance, pending.wallet.net)


def _recognized_header_reason(pending: _PendingGame) -> IngestEndReason | None:
    if pending.header is None or pending.header.reason is IngestEndReason.UNKNOWN:
        return None
    return pending.header.reason


def _pending_rank(pending: _PendingGame) -> tuple[bool, float, float]:
    # A recognized outcome header is stronger evidence than a wallet-only fallback: a board
    # clipped at the crop edge can otherwise turn a BOOM into a CASH_OUT and consume a bet.
    header_known = _recognized_header_reason(pending) is not None
    return (header_known, _pending_confidence(pending), pending.frame_time_sec)


def _game_end_reason(game: Game) -> IngestEndReason:
    if game.outcome is GameOutcome.LOSS:
        return IngestEndReason.BOMB
    if any(cell.state is CellState.POST_LOSS for cell in game.board.cells):
        return IngestEndReason.CASH_OUT
    return IngestEndReason.PERFECT_CLEAR


def _grid_key(board: BoardObservation) -> str:
    return "/".join(row.replace("B", "G") for row in board.grid_rows())


def _dedup_key(
    board: BoardObservation,
    wallet: WalletInfo,
    reason: IngestEndReason,
) -> str:
    return f"{_grid_key(board)}|{wallet.balance}|{wallet.net}|{reason.value}"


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
    geometry: BoardGeometry,
) -> None:
    from PIL import Image  # noqa: PLC0415

    annotated = annotate_detections(frame.image, boards, geometry)
    name = f"frame_{round(frame.time_sec * 1000):09d}.png"
    Image.fromarray(annotated).save(debug_dir / name)


def _write_debug_board(
    debug_dir: Path,
    frame: FrameSample,
    board: BoardObservation,
    geometry: BoardGeometry,
) -> None:
    from PIL import Image  # noqa: PLC0415

    y0 = max(0, board.top - DEBUG_BOARD_MARGIN_TOP)
    y1 = min(frame.height, board.top + geometry.board_height + DEBUG_BOARD_MARGIN_BOTTOM)
    crop = frame.image[y0:y1]
    name = f"board_{round(frame.time_sec * 1000):09d}_{board.top:04d}.png"
    Image.fromarray(crop).save(debug_dir / name)
