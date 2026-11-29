import json
import random
from collections.abc import Iterable

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    Board,
    Cell,
    CellCoord,
    all_coords,
)
from niko_sweeper.domain.enums import CellState, RewardType


def hidden_cell(coord: CellCoord) -> Cell:
    return Cell(coord=coord, state=CellState.HIDDEN, confidence=0.5)


def hidden_cells(order: Iterable[CellCoord] | None = None) -> list[Cell]:
    coords = order if order is not None else all_coords()
    return [hidden_cell(coord) for coord in coords]


def test_constants_match_spec() -> None:
    assert BOARD_COLS == 4
    assert BOARD_ROWS == 7
    assert CELL_COUNT == 28


def test_board_orders_cells_row_major() -> None:
    coords = list(all_coords())
    random.Random(7).shuffle(coords)
    board = Board(cells=hidden_cells(coords))

    assert [cell.coord.index for cell in board.cells] == list(range(CELL_COUNT))
    assert [cell.coord for cell in board.cells] == list(all_coords())


def test_board_rejects_wrong_cell_count() -> None:
    with pytest.raises(ValidationError):
        Board(cells=hidden_cells(all_coords()[:-1]))


def test_board_rejects_duplicate_coordinates() -> None:
    cells = hidden_cells()
    cells[-1] = hidden_cell(CellCoord(col=0, row=0))
    with pytest.raises(ValidationError, match="duplicate"):
        Board(cells=cells)


def test_board_rejects_out_of_range_coordinate() -> None:
    cells = hidden_cells()
    cells[-1] = hidden_cell(CellCoord(col=BOARD_COLS, row=0))
    with pytest.raises(ValidationError, match="outside the board"):
        Board(cells=cells)


def test_get_cell_matches_coordinate() -> None:
    board = Board(cells=hidden_cells())
    cell = board.get_cell(CellCoord(col=3, row=6))
    assert cell.coord == CellCoord(col=3, row=6)


def test_get_cell_rejects_out_of_range() -> None:
    board = Board(cells=hidden_cells())
    with pytest.raises(KeyError):
        board.get_cell(CellCoord(col=-1, row=0))


@pytest.mark.parametrize(
    ("coord", "expected"),
    [
        (CellCoord(col=0, row=0), {(1, 0), (0, 1)}),
        (CellCoord(col=3, row=6), {(2, 6), (3, 5)}),
        (CellCoord(col=2, row=0), {(1, 0), (3, 0), (2, 1)}),
        (CellCoord(col=0, row=3), {(1, 3), (0, 2), (0, 4)}),
        (CellCoord(col=1, row=3), {(0, 3), (2, 3), (1, 2), (1, 4)}),
    ],
)
def test_neighbors_are_orthogonal_and_clipped(
    coord: CellCoord,
    expected: set[tuple[int, int]],
) -> None:
    board = Board(cells=hidden_cells())
    actual = {(neighbor.col, neighbor.row) for neighbor in board.neighbors(coord)}
    assert actual == expected
    assert board.neighbor_count(coord) == len(expected)


def test_neighbors_rejects_out_of_range() -> None:
    board = Board(cells=hidden_cells())
    with pytest.raises(KeyError):
        board.neighbors(CellCoord(col=4, row=0))


def test_json_round_trip_is_row_major() -> None:
    coords = list(all_coords())
    random.Random(11).shuffle(coords)
    board = Board(cells=hidden_cells(coords))

    payload = board.to_json()
    data = json.loads(payload)
    dumped_coords = [(cell["coord"]["col"], cell["coord"]["row"]) for cell in data["cells"]]
    assert dumped_coords == [(coord.col, coord.row) for coord in all_coords()]

    assert Board.from_json(payload) == board


def test_cell_rejects_bomb_with_number_or_reward() -> None:
    coord = CellCoord(col=0, row=0)
    with pytest.raises(ValidationError, match="bomb cell"):
        Cell(coord=coord, state=CellState.BOMB, adjacent_mines=2)
    with pytest.raises(ValidationError, match="bomb cell"):
        Cell(coord=coord, state=CellState.BOMB, reward=RewardType.DIAMOND)


def test_cell_revealed_and_post_loss_require_reward_but_allow_unknown_number() -> None:
    coord = CellCoord(col=0, row=0)
    for state in (CellState.REVEALED, CellState.POST_LOSS):
        with pytest.raises(ValidationError, match="requires a reward"):
            Cell(coord=coord, state=state)
        with pytest.raises(ValidationError, match="requires a reward"):
            Cell(coord=coord, state=state, adjacent_mines=1)

        cell = Cell(
            coord=coord,
            state=state,
            reward=RewardType.MONEY_BAG,
        )
        assert cell.adjacent_mines is None
        assert cell.reward is RewardType.MONEY_BAG

        with pytest.raises(ValidationError):
            Cell(coord=coord, state=state, adjacent_mines=5, reward=RewardType.DIAMOND)


def test_hidden_cell_may_have_no_known_number_or_reward() -> None:
    cell = Cell(coord=CellCoord(col=0, row=0), state=CellState.HIDDEN)
    assert cell.adjacent_mines is None
    assert cell.reward is None


def test_hidden_cell_rejects_number_or_reward() -> None:
    coord = CellCoord(col=0, row=0)
    with pytest.raises(ValidationError, match="hidden cell"):
        Cell(coord=coord, state=CellState.HIDDEN, adjacent_mines=0)
    with pytest.raises(ValidationError, match="hidden cell"):
        Cell(coord=coord, state=CellState.HIDDEN, reward=RewardType.MONEY_BAG)


def test_cell_rejects_out_of_range_numbers_and_confidence() -> None:
    coord = CellCoord(col=0, row=0)
    with pytest.raises(ValidationError):
        Cell(coord=coord, state=CellState.REVEALED, adjacent_mines=5, reward=RewardType.DIAMOND)
    with pytest.raises(ValidationError):
        Cell(coord=coord, state=CellState.HIDDEN, confidence=1.1)


@settings(max_examples=50, deadline=None)
@given(
    st.lists(
        st.integers(min_value=0, max_value=CELL_COUNT - 1), min_size=28, max_size=28, unique=True
    )
)
def test_board_property_round_trip_and_neighbors(order: list[int]) -> None:
    coords = all_coords()
    board = Board(cells=[hidden_cell(coords[index]) for index in order])

    assert [cell.coord.index for cell in board.cells] == list(range(CELL_COUNT))
    assert Board.from_json(board.to_json()) == board

    expected = set(coords)
    for coord in coords:
        neighbors = board.neighbors(coord)
        assert len(neighbors) == board.neighbor_count(coord)
        assert set(neighbors) <= expected
        assert coord not in neighbors
