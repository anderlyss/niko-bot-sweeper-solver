"""Application services container: settings, data directory, and database access."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from sqlalchemy import Engine, make_url
from sqlalchemy.orm import Session

from niko_sweeper.config import Settings
from niko_sweeper.storage import (
    Repository,
    SessionFactory,
    create_engine,
    create_sessionmaker,
    init_db,
)
from niko_sweeper.storage import session_scope as _session_scope
from niko_sweeper.ui.preferences import PreferencesStore, UserPreferences


class AppContext:
    """Own the runtime state shared by screens and background workers.

    The engine and session factory are created on first use, so constructing a context is
    cheap and a UI window can be built before any database file exists. The context is not a
    singleton: each application or test creates its own instance.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings if settings is not None else Settings()
        self._settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._engine: Engine | None = None
        self._session_factory: SessionFactory | None = None
        self._preferences_store = PreferencesStore(self.preferences_path)
        self._preferences: UserPreferences | None = None
        self._lock = RLock()

    @property
    def settings(self) -> Settings:
        """Return the settings this context was built with."""
        return self._settings

    @property
    def data_dir(self) -> Path:
        """Return the existing directory for local runtime output."""
        return self._settings.data_dir

    @property
    def database_url(self) -> str:
        """Return the configured SQLAlchemy database URL."""
        return self._settings.database_url

    @property
    def preferences_path(self) -> Path:
        """Return the local JSON file used for user preferences."""
        return self.data_dir / "preferences.json"

    @property
    def preferences(self) -> UserPreferences:
        """Return the persisted user preferences, loading them on first access."""
        with self._lock:
            if self._preferences is None:
                self._preferences = self._preferences_store.load()
            return self._preferences

    def save_preferences(self, preferences: UserPreferences) -> Path:
        """Persist ``preferences`` atomically and cache them for this context.

        Returns:
            The path of the written JSON file.

        Raises:
            OSError: If the preferences file cannot be written.
        """
        with self._lock:
            path = self._preferences_store.save(preferences)
            self._preferences = preferences
            return path

    @property
    def database_path(self) -> Path | None:
        """Return the SQLite file path, or ``None`` for in-memory or non-SQLite URLs."""
        url = make_url(self.database_url)
        if url.get_backend_name() != "sqlite":
            return None
        database = url.database
        if not database or database == ":memory:" or "mode=memory" in database:
            return None
        return Path(database)

    @property
    def engine(self) -> Engine:
        """Return the lazily created SQLAlchemy engine."""
        with self._lock:
            if self._engine is None:
                database_path = self.database_path
                if database_path is not None:
                    database_path.parent.mkdir(parents=True, exist_ok=True)
                self._engine = create_engine(self.database_url)
            return self._engine

    @property
    def session_factory(self) -> SessionFactory:
        """Return the lazily created session factory bound to :attr:`engine`."""
        with self._lock:
            if self._session_factory is None:
                self._session_factory = create_sessionmaker(self.engine)
            return self._session_factory

    def init_db(self) -> None:
        """Create all tables if the database is fresh."""
        init_db(self.engine)

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Open a transactional session that commits on success and rolls back on error."""
        with _session_scope(self.session_factory) as session:
            yield session

    @contextmanager
    def repository(self) -> Iterator[Repository]:
        """Open a repository for one transactional unit of work."""
        with self.session_scope() as session:
            yield Repository(session)

    def dispose(self) -> None:
        """Close the engine and forget lazy resources; safe to call more than once."""
        with self._lock:
            if self._engine is not None:
                self._engine.dispose()
            self._engine = None
            self._session_factory = None
