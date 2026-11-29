from pathlib import Path

import pytest

from niko_sweeper.config import Settings
from niko_sweeper.ui.app_context import AppContext

pytestmark = pytest.mark.ui


def test_context_creates_data_dir_and_database(app_context: AppContext) -> None:
    assert app_context.data_dir.is_dir()
    assert app_context.database_path is not None
    assert not app_context.database_path.exists()

    app_context.init_db()

    assert app_context.database_path.exists()
    with app_context.repository() as repository:
        assert repository.list_games() == []
        assert repository.list_ingest_jobs() == []


def test_context_factory_is_not_a_global_singleton(tmp_path: Path) -> None:
    def settings() -> Settings:
        return Settings(
            _env_file=None,
            data_dir=tmp_path / "data",
            database_url=f"sqlite:///{tmp_path / 'data' / 'niko.db'}",
        )

    first = AppContext(settings())
    second = AppContext(settings())
    try:
        assert first is not second
        assert first.settings is not second.settings
    finally:
        first.dispose()
        second.dispose()


def test_database_path_is_none_for_memory_url(tmp_path: Path) -> None:
    context = AppContext(
        Settings(_env_file=None, data_dir=tmp_path, database_url="sqlite:///:memory:")
    )
    try:
        assert context.database_path is None
        context.init_db()
        with context.repository() as repository:
            assert repository.list_games() == []
    finally:
        context.dispose()
