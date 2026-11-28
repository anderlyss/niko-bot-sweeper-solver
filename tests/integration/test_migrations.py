from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from niko_sweeper.storage.db import create_engine

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_alembic_upgrade_head_creates_schema(tmp_path: Path) -> None:
    database_path = tmp_path / "migration.db"
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option(
        "script_location",
        str(PROJECT_ROOT / "src" / "niko_sweeper" / "storage" / "migrations"),
    )
    config.set_main_option("prepend_sys_path", str(PROJECT_ROOT))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{database_path.as_posix()}")

    command.upgrade(config, "head")

    engine = create_engine(database_path)
    try:
        inspector = inspect(engine)
        table_names = set(inspector.get_table_names())
        assert {
            "alembic_version",
            "app_settings",
            "corrections",
            "crop_profiles",
            "games",
            "ingest_jobs",
            "videos",
        } <= table_names

        game_columns = {column["name"] for column in inspector.get_columns("games")}
        assert {
            "board_json",
            "payout_raw",
            "source_path",
            "source_sha256",
            "frame_time_sec",
            "crop_profile_id",
            "ocr_confidence",
            "reviewed_by_user",
            "raw_text",
        } <= game_columns

        game_indexes = {index["name"] for index in inspector.get_indexes("games")}
        assert {
            "ix_games_player",
            "ix_games_created_at",
            "ix_games_outcome",
            "ix_games_mine_count",
        } <= game_indexes

        correction_indexes = {index["name"] for index in inspector.get_indexes("corrections")}
        assert "ix_corrections_game_id" in correction_indexes

        unique_constraints = inspector.get_unique_constraints("ingest_jobs")
        assert any(
            constraint["column_names"] == ["video_sha256", "profile_id"]
            for constraint in unique_constraints
        )
    finally:
        engine.dispose()
