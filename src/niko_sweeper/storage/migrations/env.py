"""Alembic environment wired to the project settings and SQLAlchemy metadata."""

from __future__ import annotations

from alembic import context

from niko_sweeper.config import Settings
from niko_sweeper.storage.db import create_engine
from niko_sweeper.storage.models import Base

config = context.config
target_metadata = Base.metadata


def _database_url() -> str:
    configured = config.get_main_option("sqlalchemy.url")
    if configured:
        return configured
    # Settings reads NIKO_DATABASE_URL; the default keeps local runs simple.
    return Settings().database_url


def run_migrations_offline() -> None:
    """Emit SQL for an offline migration run."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live SQLite database."""
    engine = create_engine(_database_url())
    try:
        with engine.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
                render_as_batch=True,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
