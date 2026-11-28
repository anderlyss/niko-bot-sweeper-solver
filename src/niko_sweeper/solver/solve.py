"""Public solver entry point: exact counting with a bounded Monte Carlo fallback."""

from __future__ import annotations

import random
from decimal import Decimal
from time import perf_counter

from niko_sweeper.domain.board import CellCoord
from niko_sweeper.solver.constraints import (
    Constraint,
    build_constraints,
    hidden_cells,
    known_bombs,
    propagate,
)
from niko_sweeper.solver.counting import (
    ComponentCounts,
    NodeBudget,
    RandomSampler,
    _BudgetExceeded,
    aggregate_candidate,
    decompose_constraints,
    enumerate_component,
)
from niko_sweeper.solver.errors import SolveBudgetExceededError, UnsatisfiableBoardError
from niko_sweeper.solver.types import (
    MonteCarloConfig,
    SolveRequest,
    SolveResult,
)


def _candidate_totals(request: SolveRequest) -> tuple[tuple[int, float], ...]:
    if request.mine_count is not None:
        return ((request.mine_count, 1.0),)
    return ((8, request.mine_prior[0]), (9, request.mine_prior[1]))


def _build_result(  # noqa: PLR0913, PLR0917 - explicit result assembly
    request: SolveRequest,
    hidden: tuple[CellCoord, ...],
    bombs: tuple[CellCoord, ...],
    probabilities_by_position: list[float],
    feasible_mine_counts: tuple[int, ...],
    solution_count: int,
    method: str,
    seed: int | None,
    iterations: int,
    started: float,
) -> SolveResult:
    probabilities: dict[CellCoord, float] = {}
    safe_cells: list[CellCoord] = []
    mine_cells: list[CellCoord] = list(bombs)

    for position, coord in enumerate(hidden):
        probability = min(1.0, max(0.0, probabilities_by_position[position]))
        probabilities[coord] = probability
        if probability == 0.0:
            safe_cells.append(coord)
        elif probability == 1.0:
            mine_cells.append(coord)

    safe_cells.sort(key=lambda coord: coord.index)
    mine_cells.sort(key=lambda coord: coord.index)

    expected_rewards: dict[CellCoord, Decimal] = {}
    if request.reward_model is not None:
        mean_safe_reward = request.reward_model.mean_safe_reward
        for coord, probability in probabilities.items():
            safe_probability = Decimal(str(1.0 - probability))
            expected_rewards[coord] = safe_probability * mean_safe_reward

    best_click: CellCoord | None = None
    best_click_survival: float | None = None
    best_key: tuple[float, Decimal, int] | None = None
    for coord in hidden:
        survival = 1.0 - probabilities[coord]
        reward = expected_rewards.get(coord, Decimal(0))
        key = (survival, reward, -coord.index)
        if best_key is None or key > best_key:
            best_click = coord
            best_click_survival = survival
            best_key = key

    elapsed_ms = (perf_counter() - started) * 1000.0
    return SolveResult(
        safe_cells=safe_cells,
        mine_cells=mine_cells,
        probabilities=probabilities,
        expected_rewards=expected_rewards,
        best_click=best_click,
        best_click_survival=best_click_survival,
        solution_count=solution_count,
        mine_count_used=request.mine_count,
        feasible_mine_counts=feasible_mine_counts,
        method="monte_carlo" if method == "monte_carlo" else "exact",
        seed=seed,
        iterations=iterations,
        elapsed_ms=elapsed_ms,
    )


def _solve_exact(  # noqa: PLR0913, PLR0917 - explicit solver context
    request: SolveRequest,
    hidden: tuple[CellCoord, ...],
    bombs: tuple[CellCoord, ...],
    fixed: dict[int, bool],
    constraints: tuple[Constraint, ...],
    candidates: tuple[tuple[int, float], ...],
    started: float,
    *,
    node_limit: int,
) -> SolveResult:
    groups = decompose_constraints(constraints)
    budget = NodeBudget(node_limit)
    components: tuple[ComponentCounts, ...] = tuple(
        enumerate_component(cells, member_constraints, budget)
        for cells, member_constraints in groups
    )

    constrained = {position for constraint in constraints for position in constraint.cells}
    free_positions = tuple(
        position
        for position in range(len(hidden))
        if position not in fixed and position not in constrained
    )

    weighted_total = 0.0
    weighted_counts = [0.0] * len(hidden)
    feasible: list[int] = []
    solution_count = 0

    for mine_total, weight in candidates:
        total, counts = aggregate_candidate(
            components=components,
            free_positions=free_positions,
            fixed=fixed,
            hidden_count=len(hidden),
            target_hidden_mines=mine_total - len(bombs),
        )
        if total == 0:
            continue
        feasible.append(mine_total)
        solution_count += total
        if weight > 0.0:
            weighted_total += weight * total
            for position, count in enumerate(counts):
                weighted_counts[position] += weight * count

    if not feasible:
        raise UnsatisfiableBoardError("no mine total is consistent with the board")
    if weighted_total <= 0.0:
        raise UnsatisfiableBoardError("no feasible mine total has positive prior weight")

    probabilities = [count / weighted_total for count in weighted_counts]
    return _build_result(
        request=request,
        hidden=hidden,
        bombs=bombs,
        probabilities_by_position=probabilities,
        feasible_mine_counts=tuple(sorted(feasible)),
        solution_count=solution_count,
        method="exact",
        seed=None,
        iterations=0,
        started=started,
    )


def _solve_monte_carlo(  # noqa: PLR0912, PLR0913, PLR0917 - explicit fallback context
    request: SolveRequest,
    hidden: tuple[CellCoord, ...],
    bombs: tuple[CellCoord, ...],
    fixed: dict[int, bool],
    constraints: tuple[Constraint, ...],
    candidates: tuple[tuple[int, float], ...],
    started: float,
) -> SolveResult:
    config = request.monte_carlo
    if config is None:  # pragma: no cover - guarded by the caller
        raise SolveBudgetExceededError("exact enumeration exceeded its budget")

    seed = config.seed
    rng = random.Random(seed)
    variables = tuple(position for position in range(len(hidden)) if position not in fixed)
    sampler = RandomSampler(variables, constraints)
    fixed_mines = sum(1 for is_mine in fixed.values() if is_mine)
    sample_node_limit = config.max_sample_nodes

    feasible: list[tuple[int, float, int, list[bool]]] = []
    for mine_total, weight in candidates:
        if weight <= 0.0:
            continue
        target = mine_total - len(bombs) - fixed_mines
        first_solution = sampler.sample(target, rng, max_nodes=sample_node_limit)
        if first_solution is not None:
            feasible.append((mine_total, weight, target, first_solution))

    if not feasible:
        raise SolveBudgetExceededError(
            "exact enumeration hit its budget and Monte Carlo found no consistent assignment"
        )

    total_weight = sum(weight for _, weight, _, _ in feasible)
    weighted_counts = [0.0] * len(hidden)
    accepted = 0
    denominator = 0.0

    for _mine_total, weight, target, first_solution in feasible:
        samples_wanted = max(1, round(config.samples * weight / total_weight))
        raw_counts = [0] * len(hidden)
        accepted_here = 0
        for attempt in range(samples_wanted):
            solution = (
                first_solution
                if attempt == 0
                else sampler.sample(target, rng, max_nodes=sample_node_limit)
            )
            if solution is None:
                continue
            accepted_here += 1
            for position, is_mine in fixed.items():
                if is_mine:
                    raw_counts[position] += 1
            for local_index, is_mine in enumerate(solution):
                if is_mine:
                    raw_counts[variables[local_index]] += 1

        if accepted_here == 0:
            continue
        candidate_weight = weight / total_weight
        denominator += candidate_weight
        per_sample_weight = candidate_weight / accepted_here
        for position, count in enumerate(raw_counts):
            weighted_counts[position] += per_sample_weight * count
        accepted += accepted_here

    if accepted == 0 or denominator <= 0.0:
        raise SolveBudgetExceededError(
            "exact enumeration hit its budget and Monte Carlo found no consistent assignment"
        )

    probabilities = [count / denominator for count in weighted_counts]
    return _build_result(
        request=request,
        hidden=hidden,
        bombs=bombs,
        probabilities_by_position=probabilities,
        feasible_mine_counts=tuple(sorted(mine_total for mine_total, _, _, _ in feasible)),
        solution_count=accepted,
        method="monte_carlo",
        seed=seed,
        iterations=accepted,
        started=started,
    )


def solve(request: SolveRequest) -> SolveResult:
    """Solve one board exactly, falling back to seeded sampling if the node budget is hit.

    Raises:
        UnsatisfiableBoardError: If no mine assignment matches the numbers and totals.
        SolveBudgetExceededError: If exact enumeration is too large and no fallback is set.
    """
    started = perf_counter()
    board = request.board
    hidden = hidden_cells(board)
    bombs = known_bombs(board)
    hidden_positions = {coord: position for position, coord in enumerate(hidden)}
    constraints = build_constraints(board, hidden_positions, frozenset(bombs))
    propagation = propagate(constraints)
    candidates = _candidate_totals(request)

    config = request.monte_carlo
    exact_limit = (
        config.max_exact_nodes if config is not None else MonteCarloConfig().max_exact_nodes
    )

    try:
        return _solve_exact(
            request=request,
            hidden=hidden,
            bombs=bombs,
            fixed=propagation.fixed,
            constraints=propagation.constraints,
            candidates=candidates,
            started=started,
            node_limit=exact_limit,
        )
    except _BudgetExceeded:
        if config is None:
            raise SolveBudgetExceededError(
                "exact enumeration exceeded its node budget and no fallback is configured"
            ) from None
        return _solve_monte_carlo(
            request=request,
            hidden=hidden,
            bombs=bombs,
            fixed=propagation.fixed,
            constraints=propagation.constraints,
            candidates=candidates,
            started=started,
        )
