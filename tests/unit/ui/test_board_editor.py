from collections.abc import Callable

import pytest
from pytestqt.qtbot import QtBot

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState, RewardType
from niko_sweeper.ui.widgets.board_editor import BoardEditor

pytestmark = pytest.mark.ui

type BoardFactory = Callable[..., Board]


def test_board_editor_paints_and_selects_cells(
    qtbot: QtBot,
    board_factory: BoardFactory,
) -> None:
    board = board_factory(bombs=8, revealed=5)
    editor = BoardEditor()
    qtbot.addWidget(editor)
    editor.set_board(board)
    editor.resize(editor.sizeHint())
    editor.show()
    qtbot.wait(20)

    pixmap = editor.grab()
    assert not pixmap.isNull()
    assert (pixmap.width(), pixmap.height()) == (editor.width(), editor.height())

    seen: list[tuple[int, int]] = []
    editor.cellSelected.connect(lambda col, row: seen.append((col, row)))
    coord = CellCoord(col=2, row=3)
    editor.select(coord)

    assert editor.selected_coord == coord
    assert seen == [(2, 3)]
    assert editor.board() == board


def test_board_editor_applies_validated_cells_when_editable(
    qtbot: QtBot,
    board_factory: BoardFactory,
) -> None:
    board = board_factory(bombs=8, revealed=5)
    editor = BoardEditor()
    qtbot.addWidget(editor)
    editor.set_board(board)
    target = next(cell for cell in board.cells if cell.state is CellState.POST_LOSS)
    edited = Cell(
        coord=target.coord,
        state=CellState.REVEALED,
        adjacent_mines=3,
        reward=RewardType.DIAMOND,
        confidence=1.0,
    )

    assert editor.set_cell(edited) is True
    assert editor.board() is not None
    assert editor.board().get_cell(target.coord) == edited


def test_board_editor_read_only_ignores_edits(
    qtbot: QtBot,
    board_factory: BoardFactory,
) -> None:
    board = board_factory(bombs=8, revealed=5)
    editor = BoardEditor(read_only=True)
    qtbot.addWidget(editor)
    editor.set_board(board)
    target = next(cell for cell in board.cells if cell.state is CellState.POST_LOSS)

    changed = Cell(
        coord=target.coord,
        state=CellState.REVEALED,
        adjacent_mines=1,
        reward=RewardType.DIAMOND,
    )

    assert editor.set_cell(changed) is False
    assert editor.board() is not None
    assert editor.board().get_cell(target.coord) == target


def test_board_editor_paints_empty_state_without_a_board(qtbot: QtBot) -> None:
    editor = BoardEditor()
    qtbot.addWidget(editor)
    editor.resize(editor.sizeHint())
    editor.show()
    qtbot.wait(20)

    assert not editor.grab().isNull()
    assert editor.board() is None


def _hidden_board() -> Board:
    return Board(cells=tuple(Cell(coord=coord, state=CellState.HIDDEN) for coord in all_coords()))


def test_board_editor_stores_probabilities_and_best_click(qtbot: QtBot) -> None:
    editor = BoardEditor()
    qtbot.addWidget(editor)
    editor.set_board(_hidden_board())
    coord = CellCoord(col=1, row=2)

    editor.set_probabilities({coord: 0.25})
    editor.set_best_click(coord)

    assert editor.probabilities == {coord: 0.25}
    assert editor.best_click == coord

    editor.clear_probabilities()

    assert editor.probabilities == {}
    assert editor.best_click is None


def test_set_board_clears_a_stale_overlay(qtbot: QtBot) -> None:
    editor = BoardEditor()
    qtbot.addWidget(editor)
    editor.set_board(_hidden_board())
    coord = CellCoord(col=3, row=6)
    editor.set_probabilities({coord: 0.75})
    editor.set_best_click(coord)

    editor.set_board(_hidden_board())

    assert editor.probabilities == {}
    assert editor.best_click is None


def test_set_cell_clears_a_stale_overlay(qtbot: QtBot) -> None:
    editor = BoardEditor()
    qtbot.addWidget(editor)
    board = _hidden_board()
    editor.set_board(board)
    coord = CellCoord(col=0, row=0)
    editor.set_probabilities({coord: 0.4})
    editor.set_best_click(coord)

    assert editor.set_cell(Cell(coord=coord, state=CellState.HIDDEN)) is True

    assert editor.probabilities == {}
    assert editor.best_click is None
