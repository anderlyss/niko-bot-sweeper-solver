import pytest

from niko_sweeper import __version__
from niko_sweeper.ui.app import main

pytestmark = pytest.mark.ui


def test_version_flag_exits_without_qt(capsys) -> None:
    # The version path must run before QApplication so a console-less packaged exe can still
    # report its build number to CI.
    assert main(["--version"]) == 0
    captured = capsys.readouterr()
    assert f"NikoSweeper {__version__}" in captured.out


def test_smoke_flag_constructs_and_exits(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NIKO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    # A separate QApplication is created inside main; ensure no previous instance is reused.
    assert main(["--smoke"]) == 0
    assert (tmp_path / "data").is_dir()
