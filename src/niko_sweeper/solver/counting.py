"""Component enumeration, exact convolution, and sampled fallback support."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

from niko_sweeper.solver.constraints import Constraint


class _BudgetExceeded(Exception):
    """Internal signal that the shared exact-enumeration node budget is spent."""


class NodeBudget:
    """A mutable node counter shared by all component enumerations."""

    def __init__(self, max_nodes: int) -> None:
        self.remaining = max_nodes

    def consume(self) -> None:
        """Spend one node, raising :class:`_BudgetExceeded` when exhausted."""
        self.remaining -= 1
        if self.remaining < 0:
            raise _BudgetExceeded


@dataclass(frozen=True)
class ComponentCounts:
    """Exact solution counts for one disconnected constraint component."""

    cells: tuple[int, ...]
    counts: dict[int, int]
    per_cell: dict[int, list[int]]


def decompose_constraints(
    constraints: tuple[Constraint, ...],
) -> tuple[tuple[tuple[int, ...], tuple[Constraint, ...]], ...]:
    """Split constraints into connected components that share hidden cells."""
    parent = list(range(len(constraints)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    owner: dict[int, int] = {}
    for index, constraint in enumerate(constraints):
        for position in constraint.cells:
            previous = owner.get(position)
            if previous is None:
                owner[position] = index
            else:
                union(index, previous)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(constraints)):
        groups[find(index)].append(index)

    result: list[tuple[tuple[int, ...], tuple[Constraint, ...]]] = []
    for indices in groups.values():
        cells = tuple(
            sorted({position for index in indices for position in constraints[index].cells})
        )
        member_constraints = tuple(constraints[index] for index in indices)
        result.append((cells, member_constraints))
    result.sort(key=lambda item: item[0])
    return tuple(result)


def enumerate_component(  # noqa: PLR0915 - stateful DFS is clearer in one place
    cells: tuple[int, ...],
    constraints: tuple[Constraint, ...],
    budget: NodeBudget,
) -> ComponentCounts:
    """Enumerate every assignment of ``cells`` that satisfies ``constraints``.

    Results are grouped by the number of mines placed in the component. The shared ``budget``
    makes the total exact search bounded across all components.
    """
    size = len(cells)
    local = {position: index for index, position in enumerate(cells)}
    constraint_vars: list[tuple[int, ...]] = []
    constraint_requirements: list[int] = []
    variable_constraints: list[list[int]] = [[] for _ in range(size)]

    for constraint in constraints:
        local_vars = tuple(local[position] for position in sorted(constraint.cells))
        constraint_index = len(constraint_vars)
        constraint_vars.append(local_vars)
        constraint_requirements.append(constraint.required)
        for local_var in local_vars:
            variable_constraints[local_var].append(constraint_index)

    assignment = [-1] * size
    requirements = list(constraint_requirements)
    remaining = [len(vars_) for vars_ in constraint_vars]
    counts: dict[int, int] = {}
    per_cell: dict[int, list[int]] = {}
    mines = 0

    def record() -> None:
        counts[mines] = counts.get(mines, 0) + 1
        cell_counts = per_cell.get(mines)
        if cell_counts is None:
            cell_counts = [0] * size
            per_cell[mines] = cell_counts
        for local_var, value in enumerate(assignment):
            if value == 1:
                cell_counts[local_var] += 1

    def apply(local_var: int, value: int) -> None:
        nonlocal mines
        assignment[local_var] = value
        for constraint_index in variable_constraints[local_var]:
            remaining[constraint_index] -= 1
            if value == 1:
                requirements[constraint_index] -= 1
        if value == 1:
            mines += 1

    def undo(local_var: int, value: int) -> None:
        nonlocal mines
        if value == 1:
            mines -= 1
        for constraint_index in variable_constraints[local_var]:
            remaining[constraint_index] += 1
            if value == 1:
                requirements[constraint_index] += 1
        assignment[local_var] = -1

    def find_forced() -> tuple[int, int]:
        for constraint_index, variables in enumerate(constraint_vars):
            unassigned = remaining[constraint_index]
            required = requirements[constraint_index]
            if required < 0 or required > unassigned:
                return -1, -1
            if unassigned == 0:
                if required != 0:
                    return -1, -1
                continue
            if required == 0:
                for local_var in variables:
                    if assignment[local_var] == -1:
                        return local_var, 0
            elif required == unassigned:
                for local_var in variables:
                    if assignment[local_var] == -1:
                        return local_var, 1
        return -2, -2

    def dfs() -> None:
        budget.consume()
        forced_var, forced_value = find_forced()
        if forced_var == -1 and forced_value == -1:
            return
        if forced_var >= 0:
            apply(forced_var, forced_value)
            dfs()
            undo(forced_var, forced_value)
            return

        best_constraint = -1
        best_remaining = size + 1
        for constraint_index, unassigned in enumerate(remaining):
            if 0 < unassigned < best_remaining:
                best_remaining = unassigned
                best_constraint = constraint_index

        if best_constraint == -1:
            record()
            return

        chosen = -1
        for local_var in constraint_vars[best_constraint]:
            if assignment[local_var] == -1:
                chosen = local_var
                break
        if chosen == -1:
            record()
            return

        for value in (0, 1):
            apply(chosen, value)
            dfs()
            undo(chosen, value)

    dfs()
    return ComponentCounts(cells=cells, counts=counts, per_cell=per_cell)


def _comb(total: int, chosen: int) -> int:
    if total < 0 or chosen < 0 or chosen > total:
        return 0
    return math.comb(total, chosen)


def _convolve(left: dict[int, int], right: dict[int, int]) -> dict[int, int]:
    result: dict[int, int] = defaultdict(int)
    for left_mines, left_count in left.items():
        for right_mines, right_count in right.items():
            result[left_mines + right_mines] += left_count * right_count
    return dict(result)


def aggregate_candidate(  # noqa: PLR0912 - each branch is one distinct counting case
    components: tuple[ComponentCounts, ...],
    free_positions: tuple[int, ...],
    fixed: dict[int, bool],
    hidden_count: int,
    target_hidden_mines: int,
) -> tuple[int, list[int]]:
    """Count assignments for one total-mine candidate.

    Returns the number of assignments and, for every hidden position, how many of those
    assignments place a mine there.
    """
    fixed_mines = sum(1 for is_mine in fixed.values() if is_mine)
    remaining_mines = target_hidden_mines - fixed_mines
    empty = [0] * hidden_count
    if remaining_mines < 0:
        return 0, empty

    combined: dict[int, int] = {0: 1}
    for component in components:
        combined = _convolve(combined, component.counts)

    free_count = len(free_positions)
    total = 0
    for component_mines, ways in combined.items():
        free_mines = remaining_mines - component_mines
        total += ways * _comb(free_count, free_mines)
    if total == 0:
        return 0, empty

    counts = [0] * hidden_count
    for position, is_mine in fixed.items():
        if is_mine:
            counts[position] = total

    if free_count:
        free_mine_total = 0
        for component_mines, ways in combined.items():
            free_mines = remaining_mines - component_mines
            free_mine_total += ways * _comb(free_count - 1, free_mines - 1)
        for position in free_positions:
            counts[position] = free_mine_total

    for component_index, component in enumerate(components):
        others: dict[int, int] = {0: 1}
        for other_index, other in enumerate(components):
            if other_index != component_index:
                others = _convolve(others, other.counts)

        rest: dict[int, int] = defaultdict(int)
        for other_mines, ways in others.items():
            for free_mines in range(free_count + 1):
                rest[other_mines + free_mines] += ways * _comb(free_count, free_mines)

        for local_var, position in enumerate(component.cells):
            cell_total = 0
            for component_mines, cell_counts in component.per_cell.items():
                rest_mines = remaining_mines - component_mines
                if rest_mines < 0:
                    continue
                cell_total += cell_counts[local_var] * rest.get(rest_mines, 0)
            counts[position] = cell_total

    return total, counts


class RandomSampler:
    """Randomized constrained sampler used only by the Monte Carlo fallback."""

    def __init__(
        self,
        variables: tuple[int, ...],
        constraints: tuple[Constraint, ...],
    ) -> None:
        self._size = len(variables)
        local = {position: index for index, position in enumerate(variables)}
        self._constraint_vars: list[tuple[int, ...]] = []
        self._constraint_requirements: list[int] = []
        self._variable_constraints: list[list[int]] = [[] for _ in range(self._size)]

        for constraint in constraints:
            local_vars = tuple(local[position] for position in sorted(constraint.cells))
            constraint_index = len(self._constraint_vars)
            self._constraint_vars.append(local_vars)
            self._constraint_requirements.append(constraint.required)
            for local_var in local_vars:
                self._variable_constraints[local_var].append(constraint_index)

    def sample(  # noqa: PLR0915 - backtracking state machine
        self,
        target_mines: int,
        rng: random.Random,
        max_nodes: int = 200_000,
    ) -> list[bool] | None:
        """Draw one complete assignment with exactly ``target_mines`` mines, or ``None``."""
        if target_mines < 0 or target_mines > self._size:
            return None

        assignment = [-1] * self._size
        requirements = list(self._constraint_requirements)
        remaining = [len(vars_) for vars_ in self._constraint_vars]
        mines = 0
        nodes = 0

        def valid_bounds() -> bool:
            if mines > target_mines or mines + _unassigned() < target_mines:
                return False
            return all(
                0 <= requirement <= unassigned
                for requirement, unassigned in zip(requirements, remaining, strict=True)
            )

        def _unassigned() -> int:
            return sum(1 for value in assignment if value == -1)

        def find_forced() -> tuple[int, int]:
            for constraint_index, variables in enumerate(self._constraint_vars):
                unassigned = remaining[constraint_index]
                required = requirements[constraint_index]
                if required < 0 or required > unassigned:
                    return -1, -1
                if unassigned == 0:
                    if required != 0:
                        return -1, -1
                    continue
                if required == 0:
                    for local_var in variables:
                        if assignment[local_var] == -1:
                            return local_var, 0
                elif required == unassigned:
                    for local_var in variables:
                        if assignment[local_var] == -1:
                            return local_var, 1
            return -2, -2

        def dfs() -> bool:  # noqa: PLR0912 - constrained randomized backtracking
            nonlocal mines, nodes
            nodes += 1
            if nodes > max_nodes:
                return False
            if not valid_bounds():
                return False

            forced_var, forced_value = find_forced()
            explicit_forced = forced_var >= 0
            if forced_var == -1 and forced_value == -1:
                return False

            unassigned = _unassigned()
            if not explicit_forced:
                if unassigned == 0:
                    return mines == target_mines
                best_constraint = -1
                best_remaining = self._size + 1
                for constraint_index, count in enumerate(remaining):
                    if 0 < count < best_remaining:
                        best_remaining = count
                        best_constraint = constraint_index
                if best_constraint == -1:
                    choices = [index for index, value in enumerate(assignment) if value == -1]
                else:
                    choices = [
                        local_var
                        for local_var in self._constraint_vars[best_constraint]
                        if assignment[local_var] == -1
                    ]
                forced_var = rng.choice(choices)
                values = [0, 1]
                rng.shuffle(values)
            else:
                values = [forced_value]

            for value in values:
                assignment[forced_var] = value
                for constraint_index in self._variable_constraints[forced_var]:
                    remaining[constraint_index] -= 1
                    if value == 1:
                        requirements[constraint_index] -= 1
                if value == 1:
                    mines += 1

                if dfs():
                    return True

                if value == 1:
                    mines -= 1
                for constraint_index in self._variable_constraints[forced_var]:
                    remaining[constraint_index] += 1
                    if value == 1:
                        requirements[constraint_index] += 1
                assignment[forced_var] = -1
            return False

        if dfs():
            return [value == 1 for value in assignment]
        return None
