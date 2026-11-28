from pathlib import Path

import pytest

from niko_sweeper.config import Settings


def test_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.data_dir == Path("data")
    assert settings.database_url == "sqlite:///data/niko.db"


def test_env_prefix_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NIKO_DATA_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("NIKO_DATABASE_URL", "sqlite:///:memory:")

    settings = Settings(_env_file=None)
    assert settings.data_dir == tmp_path / "runtime"
    assert settings.database_url == "sqlite:///:memory:"
