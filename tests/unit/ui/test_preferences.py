import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from niko_sweeper.config import Settings
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.preferences import PreferencesStore, UserPreferences
from niko_sweeper.ui.theme import Theme

pytestmark = pytest.mark.ui


def _context(tmp_path: Path) -> AppContext:
    data_dir = tmp_path / "data"
    return AppContext(
        Settings(
            _env_file=None,
            data_dir=data_dir,
            database_url=f"sqlite:///{data_dir / 'niko.db'}",
        )
    )


def test_preferences_defaults_match_product_defaults() -> None:
    preferences = UserPreferences()

    assert preferences.theme is Theme.DARK
    assert preferences.games_per_hour == 20
    assert preferences.simulations == 300
    assert preferences.review_threshold == 0.85


def test_preferences_round_trip_through_json(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "preferences.json")
    preferences = UserPreferences(
        theme=Theme.LIGHT,
        games_per_hour=45,
        simulations=1200,
        review_threshold=0.6,
    )

    path = store.save(preferences)

    assert path.is_file()
    assert store.load() == preferences


def test_preferences_missing_file_uses_defaults(tmp_path: Path) -> None:
    store = PreferencesStore(tmp_path / "missing" / "preferences.json")

    assert store.load() == UserPreferences()


def test_preferences_corrupt_file_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "preferences.json"
    path.write_text("{not valid json", encoding="utf-8")

    assert PreferencesStore(path).load() == UserPreferences()


def test_preferences_out_of_range_file_uses_defaults(tmp_path: Path) -> None:
    path = tmp_path / "preferences.json"
    path.write_text(json.dumps({"games_per_hour": 0}), encoding="utf-8")

    assert PreferencesStore(path).load() == UserPreferences()


@pytest.mark.parametrize(
    "payload",
    (
        {"games_per_hour": 0},
        {"games_per_hour": 1001},
        {"simulations": 9},
        {"simulations": 5001},
        {"review_threshold": -0.01},
        {"review_threshold": 1.01},
        {"theme": "unknown"},
    ),
)
def test_preferences_reject_out_of_range_values(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        UserPreferences.model_validate(payload)


def test_preferences_save_is_atomic_and_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "preferences.json"
    store = PreferencesStore(target)
    replacements: list[tuple[Path, Path]] = []
    original = Path.replace

    def spy_replace(source: Path, destination: Path) -> Path:
        replacements.append((source, destination))
        return original(source, destination)

    monkeypatch.setattr(Path, "replace", spy_replace)
    store.save(UserPreferences())

    assert replacements
    source, destination = replacements[0]
    assert source.parent == target.parent
    assert source != target
    assert destination == target
    assert target.is_file()
    assert list(tmp_path.glob(".preferences.json.*.tmp")) == []


def test_app_context_lazily_loads_and_saves_preferences(tmp_path: Path) -> None:
    context = _context(tmp_path)
    try:
        path = context.preferences_path
        assert path == context.data_dir / "preferences.json"
        assert not path.exists()
        assert context.preferences == UserPreferences()

        saved = UserPreferences(theme=Theme.LIGHT, simulations=600)
        assert context.save_preferences(saved) == path

        assert path.is_file()
        assert context.preferences == saved
        assert PreferencesStore(path).load() == saved
    finally:
        context.dispose()
