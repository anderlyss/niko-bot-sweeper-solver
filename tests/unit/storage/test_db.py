from decimal import Decimal
from pathlib import Path

from sqlalchemy import inspect, text

from niko_sweeper.domain.board import Board, Cell, all_coords
from niko_sweeper.domain.enums import CellState
from niko_sweeper.domain.game import Game
from niko_sweeper.storage.db import (
    create_engine,
    create_sessionmaker,
    init_db,
    session_scope,
)
from niko_sweeper.storage.repository import Repository


def minimal_game() -> Game:
    cells = [Cell(coord=coord, state=CellState.HIDDEN) for coord in all_coords()]
    return Game(bet=Decimal("100.00"), board=Board(cells=cells))


def test_file_engine_enables_foreign_keys_and_wal(tmp_path: Path) -> None:
    engine = create_engine(tmp_path / "test.db")
    try:
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
            assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
    finally:
        engine.dispose()


def test_memory_engine_enables_foreign_keys_without_wal() -> None:
    engine = create_engine("sqlite://")
    try:
        with engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
            assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() != "wal"
    finally:
        engine.dispose()


def test_session_scope_commits_and_accepts_engine(tmp_path: Path) -> None:
    engine = create_engine(tmp_path / "scope.db")
    init_db(engine)
    game = minimal_game()
    try:
        with session_scope(engine) as session:
            Repository(session).add_game(game)

        factory = create_sessionmaker(engine)
        with factory() as session:
            assert Repository(session).get_game(game.id) == game
    finally:
        engine.dispose()


def test_session_scope_rolls_back_on_error(tmp_path: Path) -> None:
    engine = create_engine(tmp_path / "rollback.db")
    init_db(engine)
    game = minimal_game()
    factory = create_sessionmaker(engine)
    try:
        try:
            with session_scope(factory) as session:
                Repository(session).add_game(game)
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        with factory() as session:
            assert session.execute(text("SELECT COUNT(*) FROM games")).scalar() == 0
    finally:
        engine.dispose()


def test_string_path_is_treated_as_sqlite_file(tmp_path: Path) -> None:
    path = tmp_path / "raw.db"
    engine = create_engine(str(path))
    try:
        init_db(engine)
        assert path.exists()
        assert "games" in inspect(engine).get_table_names()
    finally:
        engine.dispose()
