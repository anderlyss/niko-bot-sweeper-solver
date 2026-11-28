from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from niko_sweeper.domain.board import Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState, GameOutcome, PayoutKind, RewardType
from niko_sweeper.domain.game import Game, Provenance
from niko_sweeper.storage import (
    GameNotFoundError,
    RecordNotFoundError,
    Repository,
    create_engine,
    create_sessionmaker,
    init_db,
)


def loss_board(bombs: int = 8) -> Board:
    bomb_coords = set(all_coords()[:bombs])
    cells = [
        Cell(coord=coord, state=CellState.BOMB)
        if coord in bomb_coords
        else Cell(
            coord=coord,
            state=CellState.POST_LOSS,
            adjacent_mines=0,
            reward=RewardType.MONEY_BAG,
        )
        for coord in all_coords()
    ]
    return Board(cells=cells)


def win_board(visible_safe: int = 20) -> Board:
    coords = all_coords()
    visible = set(coords[:visible_safe])
    cells = [
        Cell(
            coord=coord,
            state=CellState.REVEALED,
            adjacent_mines=0,
            reward=RewardType.DIAMOND,
        )
        if coord in visible
        else Cell(coord=coord, state=CellState.HIDDEN)
        for coord in coords
    ]
    return Board(cells=cells)


def make_game(**overrides: object) -> Game:
    values: dict[str, object] = {
        "player": "alice",
        "bet": Decimal("100.00"),
        "payout": Decimal("12.50"),
        "payout_kind": PayoutKind.GROSS,
        "outcome": GameOutcome.LOSS,
        "board": loss_board(8),
        "payout_raw": "bet 100.00 won 12.50",
        "provenance": Provenance(
            source_path="samples/round.mp4",
            source_sha256="a" * 64,
            frame_time_sec=2.5,
            crop_profile_id=3,
            ocr_confidence=0.9,
            reviewed_by_user=True,
            raw_text="bet 10 won 12.50",
        ),
        "confidence": 0.9,
        "notes": "first pass",
        "created_at": datetime(2024, 1, 1, 12, 0, tzinfo=UTC),
    }
    values.update(overrides)
    return Game(**values)


@pytest.fixture
def session() -> Iterator[Session]:
    engine = create_engine("sqlite://")
    init_db(engine)
    factory = create_sessionmaker(engine)
    with factory() as session:
        yield session
    engine.dispose()


@pytest.fixture
def repo(session: Session) -> Repository:
    return Repository(session)


def test_game_round_trip_preserves_everything(repo: Repository, session: Session) -> None:
    game = make_game(bet=Decimal("100.1") + Decimal("0.2"), payout=Decimal("12.50"))

    stored = repo.add_game(game)
    fetched = repo.get_game(game.id)

    assert stored == game
    assert fetched == game
    assert fetched.bet == Decimal("100.3")
    assert str(fetched.bet) == "100.3"
    assert fetched.payout == Decimal("12.50")
    assert str(fetched.payout) == "12.50"
    assert fetched.outcome is GameOutcome.LOSS
    assert fetched.payout_kind is PayoutKind.GROSS
    assert fetched.mine_count == 8
    assert fetched.payout_raw == "bet 100.00 won 12.50"
    assert fetched.created_at == datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
    assert fetched.created_at.tzinfo is UTC
    assert fetched.board == game.board
    assert fetched.board.get_cell(all_coords()[0]).state is CellState.BOMB
    assert fetched.provenance == game.provenance

    row = session.execute(
        text(
            "SELECT bet, payout, payout_kind, payout_raw, outcome, board_json, created_at "
            "FROM games WHERE id = :id"
        ),
        {"id": str(game.id)},
    ).one()
    assert row.bet == "100.3"
    assert row.payout == "12.50"
    assert row.payout_kind == "gross"
    assert row.payout_raw == "bet 100.00 won 12.50"
    assert row.outcome == "loss"
    assert row.board_json == game.board.to_json()
    assert row.created_at.endswith("Z")


def test_decimal_storage_uses_plain_notation(repo: Repository, session: Session) -> None:
    game = make_game(bet=Decimal("1E+3"), payout=Decimal("100.30"))

    repo.add_game(game)
    fetched = repo.get_game(game.id)

    row = session.execute(
        text("SELECT bet, payout FROM games WHERE id = :id"),
        {"id": str(game.id)},
    ).one()
    assert row.bet == "1000"
    assert row.payout == "100.30"
    assert str(fetched.bet) == "1000"
    assert str(fetched.payout) == "100.30"
    assert isinstance(fetched.bet, Decimal)
    assert isinstance(fetched.payout, Decimal)


def test_list_games_filters_order_and_pagination(repo: Repository) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    first = make_game(
        player="alice",
        outcome=GameOutcome.LOSS,
        board=loss_board(8),
        confidence=0.9,
        created_at=start,
    )
    second = make_game(
        player="bob",
        outcome=GameOutcome.LOSS,
        board=loss_board(9),
        confidence=0.5,
        created_at=start + timedelta(hours=1),
    )
    third = make_game(
        player="alice",
        outcome=GameOutcome.WIN,
        board=win_board(19),
        confidence=0.95,
        created_at=start + timedelta(hours=2),
    )
    for game in (first, second, third):
        repo.add_game(game)

    assert [game.id for game in repo.list_games()] == [first.id, second.id, third.id]
    assert [game.id for game in repo.list_games(descending=True)] == [
        third.id,
        second.id,
        first.id,
    ]
    assert [game.id for game in repo.list_games(player="alice")] == [first.id, third.id]
    assert [game.id for game in repo.list_games(outcome=GameOutcome.WIN)] == [third.id]
    assert [game.id for game in repo.list_games(mine_count=9)] == [second.id, third.id]
    assert [game.id for game in repo.list_games(min_confidence=0.9)] == [first.id, third.id]
    assert [game.id for game in repo.list_games(limit=1, offset=1)] == [second.id]


def test_update_game_replaces_immutable_instance(repo: Repository) -> None:
    game = repo.add_game(make_game())
    updated = game.model_copy(
        update={
            "notes": "reviewed",
            "payout": Decimal("99.10"),
            "payout_kind": PayoutKind.NET,
        }
    )

    saved = repo.update_game(updated)
    fetched = repo.get_game(game.id)

    assert saved.notes == "reviewed"
    assert fetched.notes == "reviewed"
    assert fetched.payout == Decimal("99.10")
    assert fetched.net == Decimal("99.10")
    assert fetched.created_at == game.created_at


def test_missing_game_raises_clear_error(repo: Repository) -> None:
    missing = uuid4()
    with pytest.raises(GameNotFoundError, match="not found"):
        repo.get_game(missing)
    with pytest.raises(LookupError):
        repo.get_game(missing)
    with pytest.raises(GameNotFoundError):
        repo.update_game(make_game(id=missing))
    with pytest.raises(GameNotFoundError):
        repo.append_correction(missing, "notes", None, "x")
    with pytest.raises(GameNotFoundError):
        repo.list_corrections(missing)


def test_catalog_videos_and_crop_profiles(repo: Repository) -> None:
    video = repo.create_video(
        "samples/round.mp4",
        "b" * 64,
        duration_sec=42.0,
        fps=30.0,
        width=1920,
        height=1080,
    )
    assert repo.get_video(video.id) == video
    assert repo.list_videos() == [video]

    profile = repo.create_crop_profile(
        "discord-1080p",
        100,
        900,
        top_px=10,
        bottom_px=20,
        start_sec=5.0,
        end_sec=60.0,
        source_width=1920,
        source_height=1080,
    )
    assert repo.get_crop_profile(profile.id) == profile
    assert repo.list_crop_profiles() == [profile]

    with pytest.raises(RecordNotFoundError):
        repo.get_video(video.id + 999)
    with pytest.raises(RecordNotFoundError):
        repo.get_crop_profile(profile.id + 999)


def test_ingest_job_is_idempotent_by_video_and_profile(repo: Repository) -> None:
    profile = repo.create_crop_profile("primary", 0, 100, start_sec=0.0)
    other_profile = repo.create_crop_profile("secondary", 0, 100, start_sec=0.0)

    first = repo.create_ingest_job("c" * 64, profile.id)
    again = repo.create_ingest_job("c" * 64, profile.id)
    other = repo.create_ingest_job("c" * 64, other_profile.id)

    assert again.id == first.id
    assert other.id != first.id
    assert [job.id for job in repo.list_ingest_jobs(video_sha256="c" * 64)] == [
        first.id,
        other.id,
    ]
    assert [job.id for job in repo.list_ingest_jobs(profile_id=profile.id)] == [first.id]

    started = datetime(2024, 2, 1, tzinfo=UTC)
    finished = started + timedelta(minutes=5)
    updated = repo.update_ingest_job_status(
        first.id,
        "completed",
        started_at=started,
        finished_at=finished,
    )
    assert updated.status == "completed"
    assert updated.started_at == started
    assert updated.finished_at == finished

    counted = repo.update_ingest_job_counters(
        first.id,
        {"frames": 120, "boards": 4, "games": 3},
    )
    assert counted.counters == {"frames": 120, "boards": 4, "games": 3}
    assert repo.list_ingest_jobs(status="completed")[0].id == first.id
    assert repo.get_ingest_job(first.id).counters == counted.counters

    with pytest.raises(RecordNotFoundError):
        repo.create_ingest_job("d" * 64, 999)
    with pytest.raises(RecordNotFoundError):
        repo.update_ingest_job_status(999, "failed")


def test_corrections_are_appended_and_listed_by_game(repo: Repository) -> None:
    first = repo.add_game(make_game(notes="a"))
    second = repo.add_game(make_game(notes="b"))
    earlier = datetime(2024, 3, 1, tzinfo=UTC)
    later = earlier + timedelta(minutes=1)

    correction_one = repo.append_correction(
        first.id,
        "notes",
        "a",
        "A",
        corrected_at=earlier,
    )
    correction_two = repo.append_correction(
        first.id,
        "player",
        "alice",
        "Alice",
        corrected_at=later,
    )
    repo.append_correction(second.id, "notes", "b", "B")

    corrections = repo.list_corrections(first.id)
    assert [correction.id for correction in corrections] == [
        correction_one.id,
        correction_two.id,
    ]
    assert corrections[0].game_id == first.id
    assert corrections[1].new_value == "Alice"


def test_app_settings_get_and_set(repo: Repository) -> None:
    sentinel = object()
    assert repo.get_setting("missing") is None
    assert repo.get_setting("missing", sentinel) is sentinel

    repo.set_setting("theme", {"name": "dark", "accent": "#fff"})
    assert repo.get_setting("theme") == {"name": "dark", "accent": "#fff"}

    repo.set_setting("theme", ["light"])
    assert repo.get_setting("theme") == ["light"]

    repo.set_setting("stake", Decimal("1.50"))
    assert repo.get_setting("stake") == "1.50"
