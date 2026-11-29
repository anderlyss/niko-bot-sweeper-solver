from collections.abc import Iterator
from pathlib import Path

import pytest

from niko_sweeper.config import Settings
from niko_sweeper.ui.app_context import AppContext


@pytest.fixture
def app_context(tmp_path: Path) -> Iterator[AppContext]:
    data_dir = tmp_path / "data"
    settings = Settings(
        _env_file=None,
        data_dir=data_dir,
        database_url=f"sqlite:///{data_dir / 'niko.db'}",
    )
    context = AppContext(settings)
    try:
        yield context
    finally:
        context.dispose()
