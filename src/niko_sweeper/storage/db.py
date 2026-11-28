"""Engine, session, and schema helpers for the SQLite-backed storage layer."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, event
from sqlalchemy import create_engine as _sa_create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from niko_sweeper.storage.models import Base

SessionFactory = sessionmaker[Session]


def _normalize_database_url(database: str | Path) -> str:
    if isinstance(database, Path):
        return f"sqlite:///{database.as_posix()}"
    if database == ":memory:":
        return "sqlite:///:memory:"
    if "://" in database:
        return database
    return f"sqlite:///{database}"


def _is_file_database(url: URL) -> bool:
    if url.get_backend_name() != "sqlite":
        return False
    database = url.database
    if not database or database == ":memory:":
        return False
    return "mode=memory" not in database


def create_engine(database: str | Path, *, echo: bool = False) -> Engine:
    """Create an engine from a SQLAlchemy URL or a filesystem path.

    SQLite connections enable foreign keys. File-backed databases also use WAL so that the
    UI and background workers can read while an ingest job writes. In-memory databases keep
    their default journal mode.
    """
    engine = _sa_create_engine(_normalize_database_url(database), echo=echo, future=True)
    if engine.url.get_backend_name() != "sqlite":
        return engine

    file_backed = _is_file_database(engine.url)

    @event.listens_for(engine, "connect")
    def _configure_sqlite(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            if file_backed:
                cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()

    return engine


def create_sessionmaker(engine: Engine) -> SessionFactory:
    """Return a session factory bound to ``engine``."""
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope(target: Engine | SessionFactory) -> Iterator[Session]:
    """Provide a transactional session scope.

    Commits on success, rolls back on any exception, and always closes the session. Accepts
    either an engine or an existing session factory.
    """
    factory = create_sessionmaker(target) if isinstance(target, Engine) else target
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Engine) -> None:
    """Create all tables directly, intended for tests and fresh local databases."""
    Base.metadata.create_all(engine)
