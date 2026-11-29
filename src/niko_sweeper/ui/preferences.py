"""User preferences stored outside the verified game database.

Preferences are a small local JSON file under the configured data directory. The database
remains the system of record for games; losing or corrupting this file only resets UI defaults
and therefore never changes analysis results.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from niko_sweeper.ui.theme import Theme

_log = structlog.get_logger(__name__)

PREFERENCES_FILENAME = "preferences.json"


class UserPreferences(BaseModel):
    """Editable application defaults persisted as JSON.

    Values are range-checked at the boundary so screens can pass widget values without a
    second validation layer. Unknown keys are ignored to keep old preference files readable
    after a downgrade.
    """

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    theme: Theme = Theme.DARK
    games_per_hour: int = Field(default=20, ge=1, le=1000)
    simulations: int = Field(default=300, ge=10, le=5000)
    review_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


def default_preferences() -> UserPreferences:
    """Return a fresh preferences object populated with the product defaults."""
    return UserPreferences()


class PreferencesStore:
    """Read and write :class:`UserPreferences` atomically at ``path``.

    A missing file is not an error; a corrupt file is reported and replaced with defaults on
    the next save. Writes go to a sibling temporary file and are swapped in with
    :func:`os.replace`, so a crash cannot leave a partially written preferences file.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        """Return the JSON file this store reads and writes."""
        return self._path

    def load(self) -> UserPreferences:
        """Return the persisted preferences, or defaults when the file is absent or invalid."""
        if not self._path.exists():
            return default_preferences()
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            _log.warning(
                "preferences.read_failed",
                path=str(self._path),
                error=str(exc),
            )
            return default_preferences()
        try:
            return UserPreferences.model_validate(payload)
        except ValidationError as exc:
            _log.warning(
                "preferences.invalid",
                path=str(self._path),
                error=str(exc),
            )
            return default_preferences()

    def save(self, preferences: UserPreferences) -> Path:
        """Persist ``preferences`` atomically and return the written path.

        Raises:
            OSError: If the directory cannot be created or the file cannot be replaced.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = preferences.model_dump_json(indent=2)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self._path.parent,
            prefix=f".{self._path.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            temporary_path.replace(self._path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return self._path


__all__ = [
    "PREFERENCES_FILENAME",
    "PreferencesStore",
    "UserPreferences",
    "default_preferences",
]
