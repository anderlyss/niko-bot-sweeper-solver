"""Repository that converts between SQLAlchemy rows and immutable domain models."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import cast
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from niko_sweeper.domain.board import Board
from niko_sweeper.domain.enums import GameOutcome, PayoutKind
from niko_sweeper.domain.game import Game, Provenance
from niko_sweeper.storage import models as db_models


class RepositoryError(Exception):
    """Base error for repository operations."""


class RecordNotFoundError(RepositoryError, LookupError):
    """Raised when a requested row does not exist."""


class GameNotFoundError(RecordNotFoundError):
    """Raised when a game id does not exist."""


@dataclass(frozen=True, slots=True)
class VideoRecord:
    id: int
    path: str
    sha256: str
    duration_sec: float | None
    fps: float | None
    width: int | None
    height: int | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class CropProfileRecord:
    id: int
    name: str
    left_px: int
    right_px: int
    top_px: int
    bottom_px: int
    start_sec: float
    end_sec: float | None
    source_width: int | None
    source_height: int | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class IngestJobRecord:
    id: int
    video_sha256: str
    profile_id: int
    status: str
    counters: dict[str, int]
    error: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class CorrectionRecord:
    id: int
    game_id: UUID
    field: str
    old_value: str | None
    new_value: str | None
    corrected_at: datetime


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _json_default(value: object) -> str:
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("settings datetimes must be timezone-aware")
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, UUID | Path):
        return str(value)
    if isinstance(value, Enum):
        return str(value.value)
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def _game_fields(game: Game) -> dict[str, object]:
    provenance = game.provenance
    return {
        "id": str(game.id),
        "player": game.player,
        "bet": game.bet,
        "payout": game.payout,
        "payout_kind": game.payout_kind.value,
        "outcome": game.outcome.value,
        "mine_count": game.mine_count,
        "board_json": game.board.to_json(),
        "payout_raw": game.payout_raw,
        "source_path": provenance.source_path,
        "source_sha256": provenance.source_sha256,
        "frame_time_sec": provenance.frame_time_sec,
        "crop_profile_id": provenance.crop_profile_id,
        "ocr_confidence": provenance.ocr_confidence,
        "reviewed_by_user": provenance.reviewed_by_user,
        "raw_text": provenance.raw_text,
        "confidence": game.confidence,
        "notes": game.notes,
        "created_at": game.created_at,
    }


def _apply_game_fields(row: db_models.Game, game: Game) -> None:
    for name, value in _game_fields(game).items():
        setattr(row, name, value)


def _row_to_game(row: db_models.Game) -> Game:
    return Game(
        id=UUID(row.id),
        player=row.player,
        bet=row.bet,
        payout=row.payout,
        payout_kind=PayoutKind(row.payout_kind),
        outcome=GameOutcome(row.outcome),
        mine_count=row.mine_count,
        board=Board.from_json(row.board_json),
        provenance=Provenance(
            source_path=row.source_path,
            source_sha256=row.source_sha256,
            frame_time_sec=row.frame_time_sec,
            crop_profile_id=row.crop_profile_id,
            ocr_confidence=row.ocr_confidence,
            reviewed_by_user=row.reviewed_by_user,
            raw_text=row.raw_text,
        ),
        payout_raw=row.payout_raw,
        confidence=row.confidence,
        notes=row.notes,
        created_at=row.created_at,
    )


def _video_record(row: db_models.Video) -> VideoRecord:
    return VideoRecord(
        id=row.id,
        path=row.path,
        sha256=row.sha256,
        duration_sec=row.duration_sec,
        fps=row.fps,
        width=row.width,
        height=row.height,
        created_at=row.created_at,
    )


def _crop_profile_record(row: db_models.CropProfile) -> CropProfileRecord:
    return CropProfileRecord(
        id=row.id,
        name=row.name,
        left_px=row.left_px,
        right_px=row.right_px,
        top_px=row.top_px,
        bottom_px=row.bottom_px,
        start_sec=row.start_sec,
        end_sec=row.end_sec,
        source_width=row.source_width,
        source_height=row.source_height,
        created_at=row.created_at,
    )


def _parse_counters(raw: str) -> dict[str, int]:
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RepositoryError("ingest job counters must be a JSON object")
    return {str(key): int(value) for key, value in parsed.items()}


def _ingest_job_record(row: db_models.IngestJob) -> IngestJobRecord:
    return IngestJobRecord(
        id=row.id,
        video_sha256=row.video_sha256,
        profile_id=row.profile_id,
        status=row.status,
        counters=_parse_counters(row.counters_json),
        error=row.error,
        started_at=row.started_at,
        finished_at=row.finished_at,
        created_at=row.created_at,
    )


def _correction_record(row: db_models.Correction) -> CorrectionRecord:
    return CorrectionRecord(
        id=row.id,
        game_id=UUID(row.game_id),
        field=row.field,
        old_value=row.old_value,
        new_value=row.new_value,
        corrected_at=row.corrected_at,
    )


class Repository:
    """Data access facade over a SQLAlchemy session.

    The caller owns the session and its transaction; methods flush changes but never
    commit. ORM objects never escape this class.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def add_game(self, game: Game) -> Game:
        """Persist a new game and return it as read back from storage."""
        row = db_models.Game(**_game_fields(game))
        self._session.add(row)
        self._session.flush()
        return _row_to_game(row)

    def get_game(self, game_id: UUID | str) -> Game:
        """Return a game by id.

        Raises:
            GameNotFoundError: If no game with this id exists.
        """
        row = self._session.get(db_models.Game, str(game_id))
        if row is None:
            raise GameNotFoundError(f"game {game_id} not found")
        return _row_to_game(row)

    def list_games(  # noqa: PLR0913 - filters are part of the repository contract
        self,
        *,
        player: str | None = None,
        outcome: GameOutcome | str | None = None,
        mine_count: int | None = None,
        min_confidence: float | None = None,
        limit: int | None = None,
        offset: int = 0,
        descending: bool = False,
    ) -> list[Game]:
        """Return games matching optional filters, ordered by ``created_at``.

        Ties are broken by id so results are deterministic. ``descending`` selects newest
        first when true.
        """
        statement = select(db_models.Game)
        if player is not None:
            statement = statement.where(db_models.Game.player == player)
        if outcome is not None:
            outcome_value = outcome.value if isinstance(outcome, GameOutcome) else outcome
            statement = statement.where(db_models.Game.outcome == outcome_value)
        if mine_count is not None:
            statement = statement.where(db_models.Game.mine_count == mine_count)
        if min_confidence is not None:
            statement = statement.where(db_models.Game.confidence >= min_confidence)

        if descending:
            statement = statement.order_by(
                db_models.Game.created_at.desc(),
                db_models.Game.id.desc(),
            )
        else:
            statement = statement.order_by(
                db_models.Game.created_at.asc(),
                db_models.Game.id.asc(),
            )
        if offset:
            statement = statement.offset(offset)
        if limit is not None:
            statement = statement.limit(limit)

        return [_row_to_game(row) for row in self._session.scalars(statement)]

    def update_game(self, game: Game) -> Game:
        """Replace a stored game with the supplied immutable instance.

        Raises:
            GameNotFoundError: If the game id does not exist.
        """
        row = self._session.get(db_models.Game, str(game.id))
        if row is None:
            raise GameNotFoundError(f"game {game.id} not found")
        _apply_game_fields(row, game)
        self._session.flush()
        return _row_to_game(row)

    def create_video(  # noqa: PLR0913 - mirrors the video metadata fields
        self,
        path: str,
        sha256: str,
        *,
        duration_sec: float | None = None,
        fps: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> VideoRecord:
        """Insert a video row and return it."""
        row = db_models.Video(
            path=path,
            sha256=sha256,
            duration_sec=duration_sec,
            fps=fps,
            width=width,
            height=height,
        )
        self._session.add(row)
        self._session.flush()
        return _video_record(row)

    def get_video(self, video_id: int) -> VideoRecord:
        """Return a video by id.

        Raises:
            RecordNotFoundError: If the video does not exist.
        """
        row = self._session.get(db_models.Video, video_id)
        if row is None:
            raise RecordNotFoundError(f"video {video_id} not found")
        return _video_record(row)

    def list_videos(self) -> list[VideoRecord]:
        """Return all videos ordered by id."""
        rows = self._session.scalars(select(db_models.Video).order_by(db_models.Video.id))
        return [_video_record(row) for row in rows]

    def create_crop_profile(  # noqa: PLR0913 - catalog rows mirror the crop spec fields
        self,
        name: str,
        left_px: int,
        right_px: int,
        *,
        top_px: int = 0,
        bottom_px: int = 0,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        source_width: int | None = None,
        source_height: int | None = None,
    ) -> CropProfileRecord:
        """Insert a crop profile and return it."""
        row = db_models.CropProfile(
            name=name,
            left_px=left_px,
            right_px=right_px,
            top_px=top_px,
            bottom_px=bottom_px,
            start_sec=start_sec,
            end_sec=end_sec,
            source_width=source_width,
            source_height=source_height,
        )
        self._session.add(row)
        self._session.flush()
        return _crop_profile_record(row)

    def get_crop_profile(self, profile_id: int) -> CropProfileRecord:
        """Return a crop profile by id.

        Raises:
            RecordNotFoundError: If the profile does not exist.
        """
        row = self._session.get(db_models.CropProfile, profile_id)
        if row is None:
            raise RecordNotFoundError(f"crop profile {profile_id} not found")
        return _crop_profile_record(row)

    def list_crop_profiles(self) -> list[CropProfileRecord]:
        """Return all crop profiles ordered by id."""
        rows = self._session.scalars(
            select(db_models.CropProfile).order_by(db_models.CropProfile.id)
        )
        return [_crop_profile_record(row) for row in rows]

    def create_ingest_job(self, video_sha256: str, profile_id: int) -> IngestJobRecord:
        """Create an ingest job, or return the existing job for the same key.

        The ``(video_sha256, profile_id)`` pair is unique so rerunning an ingest is
        idempotent instead of duplicating derived records.

        Raises:
            RecordNotFoundError: If the crop profile does not exist.
        """
        existing = self._session.scalar(
            select(db_models.IngestJob).where(
                db_models.IngestJob.video_sha256 == video_sha256,
                db_models.IngestJob.profile_id == profile_id,
            )
        )
        if existing is not None:
            return _ingest_job_record(existing)

        if self._session.get(db_models.CropProfile, profile_id) is None:
            raise RecordNotFoundError(f"crop profile {profile_id} not found")

        row = db_models.IngestJob(video_sha256=video_sha256, profile_id=profile_id)
        self._session.add(row)
        self._session.flush()
        return _ingest_job_record(row)

    def get_ingest_job(self, job_id: int) -> IngestJobRecord:
        """Return an ingest job by id.

        Raises:
            RecordNotFoundError: If the job does not exist.
        """
        row = self._session.get(db_models.IngestJob, job_id)
        if row is None:
            raise RecordNotFoundError(f"ingest job {job_id} not found")
        return _ingest_job_record(row)

    def list_ingest_jobs(
        self,
        *,
        video_sha256: str | None = None,
        profile_id: int | None = None,
        status: str | None = None,
    ) -> list[IngestJobRecord]:
        """Return ingest jobs matching optional filters, ordered by id."""
        statement = select(db_models.IngestJob)
        if video_sha256 is not None:
            statement = statement.where(db_models.IngestJob.video_sha256 == video_sha256)
        if profile_id is not None:
            statement = statement.where(db_models.IngestJob.profile_id == profile_id)
        if status is not None:
            statement = statement.where(db_models.IngestJob.status == status)
        statement = statement.order_by(db_models.IngestJob.id)
        return [_ingest_job_record(row) for row in self._session.scalars(statement)]

    def update_ingest_job_status(
        self,
        job_id: int,
        status: str,
        *,
        error: str | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
    ) -> IngestJobRecord:
        """Update a job's status and optional timing fields.

        Raises:
            RecordNotFoundError: If the job does not exist.
        """
        row = self._session.get(db_models.IngestJob, job_id)
        if row is None:
            raise RecordNotFoundError(f"ingest job {job_id} not found")
        row.status = status
        if error is not None:
            row.error = error
        if started_at is not None:
            row.started_at = started_at
        if finished_at is not None:
            row.finished_at = finished_at
        self._session.flush()
        return _ingest_job_record(row)

    def update_ingest_job_counters(
        self,
        job_id: int,
        counters: Mapping[str, int],
    ) -> IngestJobRecord:
        """Replace a job's counters with the supplied mapping.

        Raises:
            RecordNotFoundError: If the job does not exist.
        """
        row = self._session.get(db_models.IngestJob, job_id)
        if row is None:
            raise RecordNotFoundError(f"ingest job {job_id} not found")
        row.counters_json = json.dumps(
            {str(key): int(value) for key, value in counters.items()},
            sort_keys=True,
        )
        self._session.flush()
        return _ingest_job_record(row)

    def append_correction(
        self,
        game_id: UUID | str,
        field: str,
        old_value: str | None,
        new_value: str | None,
        *,
        corrected_at: datetime | None = None,
    ) -> CorrectionRecord:
        """Append an audit record for a manual edit.

        Raises:
            GameNotFoundError: If the game does not exist.
        """
        if self._session.get(db_models.Game, str(game_id)) is None:
            raise GameNotFoundError(f"game {game_id} not found")
        row = db_models.Correction(
            game_id=str(game_id),
            field=field,
            old_value=old_value,
            new_value=new_value,
            corrected_at=corrected_at or _utc_now(),
        )
        self._session.add(row)
        self._session.flush()
        return _correction_record(row)

    def list_corrections(self, game_id: UUID | str) -> list[CorrectionRecord]:
        """Return corrections for one game in creation order.

        Raises:
            GameNotFoundError: If the game does not exist.
        """
        if self._session.get(db_models.Game, str(game_id)) is None:
            raise GameNotFoundError(f"game {game_id} not found")
        statement = (
            select(db_models.Correction)
            .where(db_models.Correction.game_id == str(game_id))
            .order_by(db_models.Correction.corrected_at, db_models.Correction.id)
        )
        return [_correction_record(row) for row in self._session.scalars(statement)]

    def get_setting(self, key: str, default: object = None) -> object:
        """Return a JSON-decoded setting value, or ``default`` when absent."""
        row = self._session.get(db_models.AppSetting, key)
        if row is None:
            return default
        return cast(object, json.loads(row.value_json))

    def set_setting(self, key: str, value: object) -> None:
        """Create or replace a JSON-encoded setting."""
        payload = json.dumps(value, default=_json_default, sort_keys=True)
        row = self._session.get(db_models.AppSetting, key)
        if row is None:
            self._session.add(db_models.AppSetting(key=key, value_json=payload))
        else:
            row.value_json = payload
            row.updated_at = _utc_now()
        self._session.flush()
