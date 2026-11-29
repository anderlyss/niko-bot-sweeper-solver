import json
from pathlib import Path
from uuid import UUID

import pytest
from pytestqt.qtbot import QtBot

from niko_sweeper.domain.board import Cell
from niko_sweeper.domain.enums import CellState, GameOutcome, RewardType
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.screens.games import GamesScreen

pytestmark = pytest.mark.ui


def _game_id_for(context: AppContext, player: str) -> UUID:
    with context.repository() as repository:
        return next(game.id for game in repository.list_games() if game.player == player)


def test_games_table_loads_and_filters(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    screen = GamesScreen(seeded_context)
    qtbot.addWidget(screen)

    assert screen.table.rowCount() == 2
    assert "2 of 2 games" in screen.table_hint.text()

    screen.player_filter.setText("ali")
    assert screen.table.rowCount() == 1
    assert screen.table.item(0, 0).text() == "alice"

    screen.player_filter.clear()
    screen.outcome_filter.setCurrentIndex(2)
    assert screen.table.rowCount() == 1
    assert screen.table.item(0, 0).text() == "alice"

    screen.outcome_filter.setCurrentIndex(0)
    screen.min_confidence_spin.setValue(0.90)
    assert screen.table.rowCount() == 1
    assert screen.table.item(0, 0).text() == "bob"


def test_games_detail_is_read_only_and_shows_provenance(
    seeded_context: AppContext,
    qtbot: QtBot,
) -> None:
    alice_id = _game_id_for(seeded_context, "alice")
    screen = GamesScreen(seeded_context)
    qtbot.addWidget(screen)

    screen.select_game(alice_id)

    assert screen.player_label.text() == "alice"
    assert screen.bet_label.text() == "100.00"
    assert screen.net_label.text() == "-50.00"
    assert screen.end_label.text() == "Bomb"
    assert screen.source_label.text() == "not recorded"
    assert screen.reviewed_label.text() == "no"
    board = screen.detail_board.board()
    assert board is not None
    assert screen.detail_board.read_only is True

    target = next(cell for cell in board.cells if cell.state is CellState.POST_LOSS)
    changed = Cell(
        coord=target.coord,
        state=CellState.REVEALED,
        adjacent_mines=2,
        reward=RewardType.DIAMOND,
    )
    assert screen.detail_board.set_cell(changed) is False
    assert screen.detail_board.board() is not None
    assert screen.detail_board.board().get_cell(target.coord) == target


def test_games_export_writes_jsonl_for_visible_rows(
    seeded_context: AppContext,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    screen = GamesScreen(seeded_context)
    qtbot.addWidget(screen)
    path = tmp_path / "games.jsonl"

    count = screen.export_to(path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert count == 2
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert {entry["player"] for entry in parsed} == {"alice", "bob"}
    assert all("board" in entry and "provenance" in entry for entry in parsed)
    assert screen.export_status.property("tone") == "success"


def test_games_export_respects_filters(
    seeded_context: AppContext,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    screen = GamesScreen(seeded_context)
    qtbot.addWidget(screen)
    screen.player_filter.setText("bob")
    path = tmp_path / "bob.jsonl"

    count = screen.export_to(path)

    assert count == 1
    entry = json.loads(path.read_text(encoding="utf-8").strip())
    assert entry["player"] == "bob"
    assert entry["outcome"] == GameOutcome.WIN.value


def test_games_empty_state_without_database(app_context: AppContext, qtbot: QtBot) -> None:
    screen = GamesScreen(app_context)
    qtbot.addWidget(screen)

    assert screen.table.rowCount() == 0
    assert "No games yet" in screen.table_hint.text()
    assert screen.detail_board.board() is None
