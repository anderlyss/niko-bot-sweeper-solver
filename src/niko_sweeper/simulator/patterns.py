"""Orthogonal mine and safe-cell pattern helpers shared across simulator layers.

The generator, belief sampler, and analytics fitting all reason about the same board patterns:
straight mine runs, safe cells with many adjacent mines, mine-mine edges, and connectivity of
the non-mine cells. Keeping one bitmask implementation prevents the rules from drifting between
those modules.

A board is 4x7, so every pattern is computed on small integer bitmasks in row-major order:
bit ``row * BOARD_COLS + col`` represents ``(col, row)``. This is fast enough for rejection
sampling and exact enough to be the single source of truth.
"""

from __future__ import annotations

from collections.abc import Iterable

from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    CellCoord,
    all_coords,
)

_FULL_MASK = (1 << CELL_COUNT) - 1
_THREE_RUN_LENGTH = 3
_FOUR_RUN_LENGTH = 4
_THREE_ADJACENT_THRESHOLD = 3
_ORTHOGONAL_STEPS = ((0, -1), (0, 1), (-1, 0), (1, 0))


def neighbors(coord: CellCoord) -> tuple[CellCoord, ...]:
    """Return the in-bounds orthogonal neighbours of ``coord`` in row-major order."""
    result: list[CellCoord] = []
    for dcol, drow in _ORTHOGONAL_STEPS:
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
            result.append(CellCoord(col=col, row=row))
    return tuple(sorted(result, key=lambda candidate: candidate.index))


def neighbor_count(coord: CellCoord) -> int:
    """Return 2 for a corner, 3 for an edge, and 4 for an interior cell."""
    count = 0
    for dcol, drow in _ORTHOGONAL_STEPS:
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
            count += 1
    return count


_NEIGHBOR_MASKS: tuple[int, ...] = tuple(
    sum(1 << neighbor.index for neighbor in neighbors(coord)) for coord in all_coords()
)

_EDGE_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (coord.index, neighbor.index)
    for coord in all_coords()
    for neighbor in neighbors(coord)
    if neighbor.index > coord.index
)


def mines_mask(mines: Iterable[CellCoord]) -> int:
    """Return the row-major bitmask of ``mines``."""
    mask = 0
    for coord in mines:
        mask |= 1 << coord.index
    return mask


def run_windows(run_length: int) -> tuple[int, ...]:
    """Return bitmasks of every straight orthogonal window of ``run_length`` cells."""
    windows: list[int] = []
    for row in range(BOARD_ROWS):
        for start_col in range(BOARD_COLS - run_length + 1):
            mask = 0
            for offset in range(run_length):
                mask |= 1 << (row * BOARD_COLS + start_col + offset)
            windows.append(mask)
    for col in range(BOARD_COLS):
        for start_row in range(BOARD_ROWS - run_length + 1):
            mask = 0
            for offset in range(run_length):
                mask |= 1 << ((start_row + offset) * BOARD_COLS + col)
            windows.append(mask)
    return tuple(windows)


_FOUR_RUN_WINDOWS = run_windows(_FOUR_RUN_LENGTH)
_THREE_RUN_WINDOWS = run_windows(_THREE_RUN_LENGTH)


def has_four_run(mines: frozenset[CellCoord]) -> bool:
    """Return whether ``mines`` contains an orthogonal run of four or more cells.

    The board is 4x7, so an all-mine four-cell window is exactly a run of at least four.
    """
    mask = mines_mask(mines)
    return any(mask & window == window for window in _FOUR_RUN_WINDOWS)


def count_three_runs(mines: frozenset[CellCoord]) -> int:
    """Return the number of orthogonal three-cell windows filled entirely with mines.

    Windows may overlap, so a longer mine run contributes one window per three-cell slice.
    """
    mask = mines_mask(mines)
    return sum(mask & window == window for window in _THREE_RUN_WINDOWS)


def count_four_runs(mines: frozenset[CellCoord]) -> int:
    """Return the number of orthogonal four-cell windows filled entirely with mines."""
    mask = mines_mask(mines)
    return sum(mask & window == window for window in _FOUR_RUN_WINDOWS)


def has_three_adjacent_safe_cell(mines: frozenset[CellCoord]) -> bool:
    """Return whether any safe (non-mine) cell has at least three mine neighbours.

    Mines themselves are ignored: a mine surrounded by other mines does not violate H5, only
    a clickable cell would reveal a forbidden number.
    """
    mine_mask = mines_mask(mines)
    for index, neighbor_mask in enumerate(_NEIGHBOR_MASKS):
        if mine_mask & (1 << index):
            continue
        if (mine_mask & neighbor_mask).bit_count() >= _THREE_ADJACENT_THRESHOLD:
            return True
    return False


def safe_cells_with_three_adjacent_mines(mines: frozenset[CellCoord]) -> int:
    """Return how many safe cells have three or four orthogonal mine neighbours."""
    mine_mask = mines_mask(mines)
    count = 0
    for index, neighbor_mask in enumerate(_NEIGHBOR_MASKS):
        if mine_mask & (1 << index):
            continue
        if (mine_mask & neighbor_mask).bit_count() >= _THREE_ADJACENT_THRESHOLD:
            count += 1
    return count


def safe_adjacent_mine_histogram(mines: frozenset[CellCoord]) -> tuple[int, int, int, int, int]:
    """Return safe-cell counts by number of orthogonal mine neighbours (0 through 4)."""
    mine_mask = mines_mask(mines)
    histogram = [0, 0, 0, 0, 0]
    for index, neighbor_mask in enumerate(_NEIGHBOR_MASKS):
        if mine_mask & (1 << index):
            continue
        histogram[(mine_mask & neighbor_mask).bit_count()] += 1
    return (histogram[0], histogram[1], histogram[2], histogram[3], histogram[4])


def count_three_blocks(mines: frozenset[CellCoord]) -> int:
    """Return the number of 2x2 blocks containing at least three mines."""
    mine_mask = mines_mask(mines)
    count = 0
    for row in range(BOARD_ROWS - 1):
        for col in range(BOARD_COLS - 1):
            indices = (
                (col, row),
                (col + 1, row),
                (col, row + 1),
                (col + 1, row + 1),
            )
            total = sum(mine_mask & (1 << (r * BOARD_COLS + c)) != 0 for c, r in indices)
            if total >= _THREE_ADJACENT_THRESHOLD:
                count += 1
    return count


def count_mine_edges(mines: frozenset[CellCoord]) -> int:
    """Return the number of unordered orthogonal mine-mine edges."""
    mine_mask = mines_mask(mines)
    return sum(
        1 for first, second in _EDGE_PAIRS if mine_mask & (1 << first) and mine_mask & (1 << second)
    )


def _component_sizes(mask: int) -> tuple[int, ...]:
    """Return the sizes of the 4-connected components of ``mask``."""
    remaining = mask & _FULL_MASK
    sizes: list[int] = []
    while remaining:
        size = 0
        frontier = remaining & -remaining
        remaining &= ~frontier
        while frontier:
            bit = frontier & -frontier
            frontier &= ~bit
            size += 1
            index = bit.bit_length() - 1
            reachable = _NEIGHBOR_MASKS[index] & remaining
            remaining &= ~reachable
            frontier |= reachable
        sizes.append(size)
    return tuple(sizes)


def safe_component_sizes(mines: frozenset[CellCoord]) -> tuple[int, ...]:
    """Return the sizes of the 4-connected components of the non-mine cells."""
    return _component_sizes(_FULL_MASK & ~mines_mask(mines))


def safe_component_count(mines: frozenset[CellCoord]) -> int:
    """Return how many 4-connected components the non-mine cells form."""
    return len(safe_component_sizes(mines))


def safe_isolated_cells(mines: frozenset[CellCoord]) -> int:
    """Return how many safe cells are isolated (a safe component of size one)."""
    return sum(1 for size in safe_component_sizes(mines) if size == 1)


def mine_component_sizes(mines: frozenset[CellCoord]) -> tuple[int, ...]:
    """Return the sizes of the 4-connected components of the mine cells."""
    return _component_sizes(mines_mask(mines))


def mine_component_count(mines: frozenset[CellCoord]) -> int:
    """Return how many 4-connected components the mine cells form."""
    return len(mine_component_sizes(mines))


def isolated_mine_cells(mines: frozenset[CellCoord]) -> int:
    """Return how many mines are isolated (a mine component of size one)."""
    return sum(1 for size in mine_component_sizes(mines) if size == 1)


__all__ = [
    "count_four_runs",
    "count_mine_edges",
    "count_three_blocks",
    "count_three_runs",
    "has_four_run",
    "has_three_adjacent_safe_cell",
    "isolated_mine_cells",
    "mine_component_count",
    "mine_component_sizes",
    "mines_mask",
    "neighbor_count",
    "neighbors",
    "run_windows",
    "safe_adjacent_mine_histogram",
    "safe_cells_with_three_adjacent_mines",
    "safe_component_count",
    "safe_component_sizes",
    "safe_isolated_cells",
]
