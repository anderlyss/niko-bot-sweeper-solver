"""Constraint construction and propagation for the exact solver.

Constraints refer to *hidden* cells by their position in the row-major hidden-cell tuple.
Known-safe cells only contribute a residual requirement ``r`` after known bombs are removed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from niko_sweeper.domain.board import Board, CellCoord
from niko_sweeper.domain.enums import CellState
from niko_sweeper.solver.errors import UnsatisfiableBoardError


@dataclass(frozen=True)
class Constraint:
    """A set of hidden cells that must contain exactly ``required`` mines."""

    cells: frozenset[int]
    required: int


@dataclass(frozen=True)
class PropagationResult:
    """Forced cell assignments plus the constraints that remain after propagation."""

    fixed: dict[int, bool]
    constraints: tuple[Constraint, ...]


def known_bombs(board: Board) -> tuple[CellCoord, ...]:
    """Return all ``BOMB`` cells in row-major order."""
    return tuple(cell.coord for cell in board.cells if cell.state is CellState.BOMB)


def hidden_cells(board: Board) -> tuple[CellCoord, ...]:
    """Return all ``HIDDEN`` cells in row-major order."""
    return tuple(cell.coord for cell in board.cells if cell.state is CellState.HIDDEN)


def build_constraints(
    board: Board,
    hidden_positions: dict[CellCoord, int],
    bomb_coords: frozenset[CellCoord],
) -> list[Constraint]:
    """Build one residual constraint per known-safe cell.

    ``r = adjacent_mines - known_bombs_in_neighbors``. Out-of-range residuals mean the board
    is unsatisfiable and raise :class:`UnsatisfiableBoardError`.
    """
    result: list[Constraint] = []
    for cell in board.cells:
        if cell.state not in (CellState.REVEALED, CellState.POST_LOSS):
            continue

        number = cell.adjacent_mines
        if number is None:
            raise UnsatisfiableBoardError(
                f"known-safe cell ({cell.coord.col}, {cell.coord.row}) has no number"
            )

        neighbours = board.neighbors(cell.coord)
        known_bombs_here = sum(neighbour in bomb_coords for neighbour in neighbours)
        residual = number - known_bombs_here
        hidden_neighbours = frozenset(
            hidden_positions[neighbour] for neighbour in neighbours if neighbour in hidden_positions
        )

        if residual < 0 or residual > len(hidden_neighbours):
            raise UnsatisfiableBoardError(
                f"cell ({cell.coord.col}, {cell.coord.row}) requires {residual} mines "
                f"among {len(hidden_neighbours)} hidden neighbours"
            )
        if hidden_neighbours:
            result.append(Constraint(cells=hidden_neighbours, required=residual))
        elif residual != 0:
            raise UnsatisfiableBoardError(
                f"cell ({cell.coord.col}, {cell.coord.row}) requires {residual} mines "
                "but has no hidden neighbour"
            )
    return result


def _assign(fixed: dict[int, bool], position: int, is_mine: bool) -> bool:
    """Force ``position`` and report whether the assignment changed anything."""
    previous = fixed.get(position)
    if previous is not None:
        if previous is not is_mine:
            raise UnsatisfiableBoardError("a hidden cell was forced both safe and mined")
        return False
    fixed[position] = is_mine
    return True


def _simplify(
    constraints: Iterable[tuple[frozenset[int], int]],
    fixed: dict[int, bool],
) -> tuple[set[tuple[frozenset[int], int]], bool]:
    """Remove assigned cells, apply direct rules, and return the simplified constraints."""
    simplified: set[tuple[frozenset[int], int]] = set()
    changed = False

    for cells, constraint_required in constraints:
        mined = sum(1 for position in cells if fixed.get(position) is True)
        remaining = frozenset(position for position in cells if position not in fixed)
        required = constraint_required - mined

        if required < 0 or required > len(remaining):
            raise UnsatisfiableBoardError(
                "residual mine requirement is impossible for a known-safe cell"
            )
        if not remaining:
            if required != 0:
                raise UnsatisfiableBoardError(
                    "a known-safe cell still requires mines after all neighbours are fixed"
                )
            continue

        if required == 0:
            for position in remaining:
                changed |= _assign(fixed, position, False)
            continue
        if required == len(remaining):
            for position in remaining:
                changed |= _assign(fixed, position, True)
            continue

        simplified.add((remaining, required))

    return simplified, changed


def _merge_duplicate_cells(
    constraints: set[tuple[frozenset[int], int]],
) -> None:
    """Reject two constraints over the same cells with different requirements."""
    by_cells: dict[frozenset[int], int] = {}
    for cells, required in constraints:
        previous = by_cells.get(cells)
        if previous is not None and previous != required:
            raise UnsatisfiableBoardError("the same cell set is required to hold two mine counts")
        by_cells[cells] = required


def _add_subset_constraints(
    constraints: set[tuple[frozenset[int], int]],
) -> bool:
    """Add all one-step subset-difference constraints and report whether any were new."""
    items = list(constraints)
    added = False
    for left_cells, left_required in items:
        for right_cells, right_required in items:
            if left_cells == right_cells or not left_cells < right_cells:
                continue
            difference = right_cells - left_cells
            required = right_required - left_required
            if required < 0 or required > len(difference):
                raise UnsatisfiableBoardError("subset constraints contradict each other")
            candidate = (frozenset(difference), required)
            if candidate not in constraints:
                constraints.add(candidate)
                added = True
    return added


def propagate(constraints: Iterable[Constraint]) -> PropagationResult:
    """Propagate direct and subset rules to a fixed point.

    The returned constraints are logically equivalent to the input together with the forced
    assignments, so enumeration over them counts exactly the same solutions.
    """
    fixed: dict[int, bool] = {}
    current: set[tuple[frozenset[int], int]] = {
        (constraint.cells, constraint.required) for constraint in constraints
    }

    while True:
        simplified, changed = _simplify(current, fixed)
        if changed:
            current = simplified
            continue

        _merge_duplicate_cells(simplified)
        if _add_subset_constraints(simplified):
            current = simplified
            continue

        ordered = tuple(
            sorted(
                (Constraint(cells=cells, required=required) for cells, required in simplified),
                key=lambda constraint: (
                    tuple(sorted(constraint.cells)),
                    constraint.required,
                ),
            )
        )
        return PropagationResult(fixed=fixed, constraints=ordered)
