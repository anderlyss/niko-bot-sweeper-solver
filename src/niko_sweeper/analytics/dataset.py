"""Load game records from JSONL or the SQLite repository."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from niko_sweeper.domain.game import Game
from niko_sweeper.storage import Repository, create_engine, create_sessionmaker


def load_games_from_jsonl(path: Path) -> list[Game]:
    """Load one JSON-encoded :class:`Game` per non-empty line.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a line is not valid JSON or does not validate as a game, with the
            offending line number in the message.
    """
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")

    games: list[Game] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            payload = line.strip()
            if not payload:
                continue
            try:
                games.append(Game.model_validate_json(payload))
            except ValidationError as exc:
                raise ValueError(f"invalid game at line {line_number}: {exc}") from exc
    return games


def load_games_from_db(path: Path) -> list[Game]:
    """Load all games from a SQLite database ordered by ``created_at`` and id.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(f"database file does not exist: {path}")

    engine = create_engine(path)
    try:
        factory = create_sessionmaker(engine)
        with factory() as session:
            return Repository(session).list_games()
    finally:
        engine.dispose()


def load_games(jsonl: Path | None, db: Path | None) -> list[Game]:
    """Load games from exactly one source.

    Raises:
        ValueError: If both sources or neither source are provided.
    """
    if (jsonl is None) == (db is None):
        raise ValueError("provide exactly one source: --jsonl PATH or --db PATH")
    if jsonl is not None:
        return load_games_from_jsonl(jsonl)
    if db is not None:
        return load_games_from_db(db)
    raise AssertionError("unreachable: validated exactly one source")


def dataset_fingerprint(games: Iterable[Game]) -> str:
    """Return a stable SHA-256 over games sorted by id.

    The JSON form is Pydantic's deterministic serialization, so the fingerprint is stable for
    the same records regardless of input order.
    """
    digest = hashlib.sha256()
    for game in sorted(games, key=lambda item: str(item.id)):
        digest.update(game.model_dump_json().encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


__all__ = [
    "dataset_fingerprint",
    "load_games",
    "load_games_from_db",
    "load_games_from_jsonl",
]
