"""Persist ingested games through the existing storage repository."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from niko_sweeper.domain.game import Game
from niko_sweeper.ingest.config import CropProfile, IngestConfig
from niko_sweeper.ingest.pipeline import VideoMetadata, file_sha256
from niko_sweeper.storage import (
    CropProfileRecord,
    IngestJobRecord,
    Repository,
    VideoRecord,
    create_engine,
    init_db,
    session_scope,
)


@dataclass(frozen=True, slots=True)
class PersistResult:
    """Outcome of a persistence attempt for one video and crop profile."""

    job: IngestJobRecord
    video: VideoRecord
    crop_profile: CropProfileRecord
    games_added: int
    skipped: bool


def persist_games(
    games: Sequence[Game],
    config: IngestConfig,
    video_metadata: VideoMetadata | None,
    db_path: str | Path,
    *,
    counters: Mapping[str, int] | None = None,
) -> PersistResult:
    """Store games, their video, crop profile, and ingest job idempotently.

    The ``(video_sha256, profile_id)`` job key is unique. If it already exists with status
    ``completed``, no games are added again and the existing job is reported as skipped.

    Args:
        games: Validated games to store.
        config: Video and crop profile that produced the games.
        video_metadata: Optional probed metadata; ``None`` leaves fields empty.
        db_path: SQLite database file or SQLAlchemy URL.
        counters: Optional job counters, for example frames and rejections.

    Returns:
        The stored job, video, profile, and the number of games inserted.
    """
    sha256 = video_metadata.sha256 if video_metadata is not None and video_metadata.sha256 else None
    if sha256 is None:
        sha256 = file_sha256(config.video_path)

    engine = create_engine(db_path)
    try:
        init_db(engine)
        with session_scope(engine) as session:
            repository = Repository(session)
            video = _video(repository, config.video_path, sha256, video_metadata)
            profile = _crop_profile(repository, config.crop)
            job = repository.create_ingest_job(sha256, profile.id)

            if job.status == "completed":
                return PersistResult(
                    job=job,
                    video=video,
                    crop_profile=profile,
                    games_added=0,
                    skipped=True,
                )

            started = datetime.now(UTC)
            repository.update_ingest_job_status(job.id, "running", started_at=started)
            added = 0
            for game in games:
                repository.add_game(_with_profile(game, profile.id))
                added += 1

            job_counters = dict(counters or {})
            job_counters.setdefault("games", added)
            repository.update_ingest_job_counters(job.id, job_counters)
            job = repository.update_ingest_job_status(
                job.id,
                "completed",
                finished_at=datetime.now(UTC),
            )
            return PersistResult(
                job=job,
                video=video,
                crop_profile=profile,
                games_added=added,
                skipped=False,
            )
    finally:
        engine.dispose()


def _video(
    repository: Repository,
    path: Path,
    sha256: str,
    metadata: VideoMetadata | None,
) -> VideoRecord:
    for existing in repository.list_videos():
        if existing.sha256 == sha256 and existing.path == str(path):
            return existing
    if metadata is None:
        return repository.create_video(str(path), sha256)
    return repository.create_video(
        str(path),
        sha256,
        duration_sec=metadata.duration_sec,
        fps=metadata.fps,
        width=metadata.width,
        height=metadata.height,
    )


def _crop_profile(repository: Repository, crop: CropProfile) -> CropProfileRecord:
    for existing in repository.list_crop_profiles():
        if _same_crop(existing, crop):
            return existing
    return repository.create_crop_profile(
        crop.name,
        crop.left_px,
        crop.right_px,
        top_px=crop.top_px,
        bottom_px=crop.bottom_px,
        start_sec=crop.start_sec,
        end_sec=crop.end_sec,
        source_width=crop.source_width,
        source_height=crop.source_height,
    )


def _same_crop(record: CropProfileRecord, crop: CropProfile) -> bool:
    return (
        record.name == crop.name
        and record.left_px == crop.left_px
        and record.right_px == crop.right_px
        and record.top_px == crop.top_px
        and record.bottom_px == crop.bottom_px
        and record.start_sec == crop.start_sec
        and record.end_sec == crop.end_sec
        and record.source_width == crop.source_width
        and record.source_height == crop.source_height
    )


def _with_profile(game: Game, profile_id: int) -> Game:
    provenance = game.provenance.model_copy(update={"crop_profile_id": profile_id})
    return game.model_copy(update={"provenance": provenance})
