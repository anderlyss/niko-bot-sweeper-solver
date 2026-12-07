from pathlib import Path

from typer.testing import CliRunner

from niko_sweeper.cli import app

# Typer/Rich renders help to the detected terminal width. CI runners can report a very narrow
# width, which can truncate the option table; pin a normal width and plain text for assertions.
HELP_ENV = {"COLUMNS": "120", "NO_COLOR": "1", "TERM": "dumb"}


def test_ingest_run_help_is_available() -> None:
    result = CliRunner().invoke(app, ["ingest", "run", "--help"], env=HELP_ENV)

    assert result.exit_code == 0
    assert "--video" in result.output
    assert "--left-px" in result.output
    assert "--right-px" in result.output
    assert "--cut" in result.output
    assert "--max-frames" in result.output
    assert "--board-scale" in result.output
    assert "--bet-map" in result.output
    assert "--crop-name" in result.output


def test_ingest_calibrate_help_is_available() -> None:
    result = CliRunner().invoke(app, ["ingest", "calibrate", "--help"], env=HELP_ENV)

    assert result.exit_code == 0
    assert "--time" in result.output
    assert "--out" in result.output


def test_ingest_calibrate_rejects_a_missing_video(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mkv"

    result = CliRunner().invoke(
        app,
        [
            "ingest",
            "calibrate",
            "--video",
            str(missing),
            "--left-px",
            "0",
            "--right-px",
            "0",
        ],
    )

    assert result.exit_code != 0
    assert "does not exist" in result.output.lower() or "invalid" in result.output.lower()


def test_ingest_run_requires_a_readable_video(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "ingest",
            "run",
            "--video",
            str(tmp_path / "missing.mkv"),
            "--left-px",
            "0",
            "--right-px",
            "0",
        ],
    )

    assert result.exit_code != 0
