from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from niko_sweeper.domain.board import Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind, RewardType
from niko_sweeper.domain.game import Game, Provenance
from niko_sweeper.ingest.config import CropProfile, IngestConfig
from niko_sweeper.ingest.persistence import persist_games
from niko_sweeper.ingest.pipeline import VideoMetadata
from niko_sweeper.storage import Repository, create_engine, session_scope


def loss_game() -> Game:
    bomb_coords = set(all_coords()[:8])
    cells = [
        Cell(coord=coord, state=CellState.BOMB)
        if coord in bomb_coords
        else Cell(
            coord=coord,
            state=CellState.POST_LOSS,
            reward=RewardType.MONEY_BAG,
        )
        for coord in all_coords()
    ]
    return Game(
        player="alice",
        bet=Decimal("1000"),
        payout=Decimal("0"),
        payout_kind=PayoutKind.GROSS,
        outcome=GameOutcome.LOSS,
        board=Board(cells=cells),
        payout_raw="Wallet: 0 (-1,000)",
        provenance=Provenance(
            source_path="samples/round.mkv",
            source_sha256="a" * 64,
            frame_time_sec=1.0,
            ocr_confidence=0.9,
            raw_text="BOOM! | Wallet: 0 (-1,000)",
        ),
        confidence=0.9,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )


def config(tmp_path: Path) -> IngestConfig:
    video = tmp_path / "round.mkv"
    video.write_bytes(b"not a real video")
    crop = CropProfile(
        name="cli",
        left_px=360,
        right_px=1245,
        top_px=290,
        bottom_px=130,
        start_sec=19.0,
        end_sec=223.0,
    )
    return IngestConfig(video_path=video, crop=crop)


def stored_games(db_path: Path) -> list[Game]:
    engine = create_engine(db_path)
    try:
        with session_scope(engine) as session:
            return Repository(session).list_games()
    finally:
        engine.dispose()


def test_persist_is_idempotent_for_a_completed_job(tmp_path: Path) -> None:
    ingest_config = config(tmp_path)
    game = loss_game()
    db_path = tmp_path / "niko.db"
    metadata = VideoMetadata(
        duration_sec=42.0,
        fps=30.0,
        width=1920,
        height=1080,
        sha256="a" * 64,
    )

    first = persist_games(
        [game],
        ingest_config,
        metadata,
        db_path,
        counters={"frames_seen": 10, "games": 1},
    )
    second = persist_games([game], ingest_config, metadata, db_path)

    assert first.skipped is False
    assert first.games_added == 1
    assert first.job.status == "completed"
    assert first.job.counters["frames_seen"] == 10
    assert second.skipped is True
    assert second.games_added == 0
    assert second.job.id == first.job.id
    assert second.crop_profile.id == first.crop_profile.id
    assert second.video.id == first.video.id

    games = stored_games(db_path)
    assert len(games) == 1
    assert games[0].provenance.crop_profile_id == first.crop_profile.id
    assert games[0].provenance.source_sha256 == "a" * 64

    engine = create_engine(db_path)
    try:
        with session_scope(engine) as session:
            repository = Repository(session)
            assert len(repository.list_videos()) == 1
            assert len(repository.list_crop_profiles()) == 1
    finally:
        engine.dispose()
