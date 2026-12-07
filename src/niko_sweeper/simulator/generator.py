"""Board generation under the candidate clear-cell and mine-placement hypotheses."""

from __future__ import annotations

import math
import random
from collections.abc import Callable

from niko_sweeper.domain.board import CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.simulator.patterns import (
    count_mine_edges as _count_mine_edges,
)
from niko_sweeper.simulator.patterns import (
    count_three_runs as _count_three_runs,
)
from niko_sweeper.simulator.patterns import (
    has_four_run as _has_four_run,
)
from niko_sweeper.simulator.patterns import (
    has_three_adjacent_safe_cell as _has_three_adjacent_safe_cell,
)
from niko_sweeper.simulator.patterns import (
    neighbor_count as _neighbor_count,
)
from niko_sweeper.simulator.patterns import (
    neighbors as _neighbors,
)
from niko_sweeper.simulator.patterns import (
    safe_component_count as _safe_component_count,
)
from niko_sweeper.simulator.types import (
    GeneratedRound,
    GeneratorConfig,
    GeneratorHypothesis,
)

_CORNER_DEGREE = 2
_EDGE_DEGREE = 3
_H4_MAX_ATTEMPTS = 1000
_H5_MAX_ATTEMPTS = 100_000
_H6_MAX_ATTEMPTS = 100_000
_H7_MAX_ATTEMPTS = 100_000
_H8_MAX_ATTEMPTS = 100_000


def _sample_mines_without_four_run(
    available: list[CellCoord],
    mine_count: int,
    rng: random.Random,
) -> frozenset[CellCoord]:
    """Rejection-sample a uniform mine placement with no orthogonal four-in-a-row.

    Raises:
        RuntimeError: If no valid placement is found within the bounded attempt budget. The
            generator never falls back to an invalid uniform placement.
    """
    for _ in range(_H4_MAX_ATTEMPTS):
        mines = frozenset(rng.sample(available, mine_count))
        if not _has_four_run(mines):
            return mines
    raise RuntimeError(
        f"could not sample an H4 board without a four-in-a-row mine run after "
        f"{_H4_MAX_ATTEMPTS} attempts"
    )


def _sample_mines_without_four_run_or_three_adjacent(
    available: list[CellCoord],
    mine_count: int,
    rng: random.Random,
) -> frozenset[CellCoord]:
    """Rejection-sample a mine placement with no four-run and no safe 3+ cell.

    Both constraints belong to H5: an orthogonal run of four mines and a safe cell with
    three or four adjacent mines are each forbidden.

    Raises:
        RuntimeError: If no valid placement is found within the bounded attempt budget. The
            generator never falls back to an invalid placement.
    """
    for _ in range(_H5_MAX_ATTEMPTS):
        mines = frozenset(rng.sample(available, mine_count))
        if _has_four_run(mines):
            continue
        if _has_three_adjacent_safe_cell(mines):
            continue
        return mines
    raise RuntimeError(
        f"could not sample an H5 board without a four-in-a-row mine run or a safe cell with "
        f"three or more adjacent mines after {_H5_MAX_ATTEMPTS} attempts"
    )


def _sample_mines_h6(
    available: list[CellCoord],
    mine_count: int,
    rng: random.Random,
    soft_three_run_lambda: float,
) -> frozenset[CellCoord]:
    """Rejection-sample an H5-valid placement with a soft three-run penalty.

    Each candidate is drawn from the H5 distribution and accepted with probability
    ``exp(-lambda * n3)``, where ``n3`` is the number of orthogonal three-run mine windows. A
    zero lambda accepts every H5 candidate and therefore reproduces the H5 distribution exactly.

    Raises:
        RuntimeError: If no candidate is accepted within the bounded attempt budget. The
            generator never falls back to an unweighted or invalid placement.
    """
    for _ in range(_H6_MAX_ATTEMPTS):
        mines = _sample_mines_without_four_run_or_three_adjacent(available, mine_count, rng)
        if soft_three_run_lambda == 0.0:
            return mines
        three_runs = _count_three_runs(mines)
        if rng.random() < math.exp(-soft_three_run_lambda * three_runs):
            return mines
    raise RuntimeError(
        f"could not sample an H6 board after {_H6_MAX_ATTEMPTS} attempts with "
        f"lambda={soft_three_run_lambda}"
    )


def _sample_mines_h7(
    available: list[CellCoord],
    mine_count: int,
    rng: random.Random,
) -> frozenset[CellCoord]:
    """Rejection-sample a uniform placement whose safe cells are one 4-connected component.

    H7 is the connectivity baseline. Every observed final board, across the old 8/9-mine
    sample and the 2026-12-07 all-8 sample, has a single connected non-mine component; uniform
    and H5/H6 placements violate it often enough that it is treated as a real constraint.

    Raises:
        RuntimeError: If no connected placement is found within the bounded attempt budget.
    """
    for _ in range(_H7_MAX_ATTEMPTS):
        mines = frozenset(rng.sample(available, mine_count))
        if _safe_component_count(mines) == 1:
            return mines
    raise RuntimeError(
        f"could not sample an H7 board with connected safe cells after {_H7_MAX_ATTEMPTS} attempts"
    )


def _sample_mines_h8(
    available: list[CellCoord],
    mine_count: int,
    rng: random.Random,
    soft_mine_edge_lambda: float,
) -> frozenset[CellCoord]:
    """Rejection-sample an H7-valid placement with a soft mine-adjacency penalty.

    H8 is the new-era statistical model. It keeps the H7 connectivity constraint and accepts
    a uniform connected placement with probability ``exp(-lambda * E)``, where ``E`` is the
    number of unordered orthogonal mine-mine edges. The penalty disperses mines; it is soft, so
    three-runs, safe cells with three adjacent mines, and rare four-runs all remain possible, as
    the 2026-12-07 boards require. A zero lambda reproduces H7 exactly.

    Raises:
        RuntimeError: If no candidate is accepted within the bounded attempt budget.
    """
    for _ in range(_H8_MAX_ATTEMPTS):
        mines = _sample_mines_h7(available, mine_count, rng)
        if soft_mine_edge_lambda == 0.0:
            return mines
        edges = _count_mine_edges(mines)
        if rng.random() < math.exp(-soft_mine_edge_lambda * edges):
            return mines
    raise RuntimeError(
        f"could not sample an H8 board after {_H8_MAX_ATTEMPTS} attempts with "
        f"lambda_edges={soft_mine_edge_lambda}"
    )


def _cell_weight(coord: CellCoord, config: GeneratorConfig) -> float:
    count = _neighbor_count(coord)
    if count == _CORNER_DEGREE:
        return config.corner_weight
    if count == _EDGE_DEGREE:
        return config.edge_weight
    return config.interior_weight


def _weighted_sample_without_replacement(
    candidates: list[CellCoord],
    weight_of: Callable[[CellCoord], float],
    count: int,
    rng: random.Random,
) -> list[CellCoord]:
    """Draw ``count`` distinct cells with probability proportional to their weight."""
    pool = list(candidates)
    chosen: list[CellCoord] = []
    for _ in range(count):
        weights = [weight_of(cell) for cell in pool]
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("cannot sample cells with non-positive total weight")
        target = rng.random() * total
        cumulative = 0.0
        chosen_index = len(pool) - 1
        for index, weight in enumerate(weights):
            cumulative += weight
            if target < cumulative:
                chosen_index = index
                break
        chosen.append(pool.pop(chosen_index))
    return chosen


def _clear_set(
    config: GeneratorConfig,
    first_click: CellCoord,
    rng: random.Random,
) -> frozenset[CellCoord]:
    coords = all_coords()
    others = [coord for coord in coords if coord != first_click]

    if config.hypothesis is GeneratorHypothesis.H1:
        extra = rng.sample(others, 2)
    elif config.hypothesis in (
        GeneratorHypothesis.H2,
        GeneratorHypothesis.H4,
        GeneratorHypothesis.H5,
        GeneratorHypothesis.H6,
        GeneratorHypothesis.H7,
        GeneratorHypothesis.H8,
    ):
        extra = rng.sample(list(_neighbors(first_click)), 2)
    else:
        extra = _weighted_sample_without_replacement(
            others,
            lambda coord: _cell_weight(coord, config),
            2,
            rng,
        )
    return frozenset({first_click, *extra})


def _mine_count(config: GeneratorConfig, rng: random.Random) -> int:
    return rng.choices((8, 9), weights=config.mine_prior, k=1)[0]


def generate_round(
    config: GeneratorConfig,
    first_click: CellCoord,
    rng: random.Random,
    *,
    diamond_probability: float = 0.1,
) -> GeneratedRound:
    """Generate one board whose first click is inside the guaranteed-clear set.

    The first click only determines generation; opening behaviour is a separate rule encoded
    by :class:`~niko_sweeper.simulator.types.FirstClickMode`. ``diamond_probability`` lives in
    the reward config, so it is passed in rather than duplicated inside ``GeneratorConfig``.

    Raises:
        ValueError: If ``first_click`` is outside the board or the probability is invalid.
        RuntimeError: If H4-H8 cannot find a valid mine placement within its bounded attempt
            budget.
    """
    if not 0.0 <= diamond_probability <= 1.0:
        raise ValueError("diamond_probability must be in [0, 1]")

    coords = all_coords()
    if first_click not in coords:
        raise ValueError(f"first click ({first_click.col}, {first_click.row}) is outside the board")

    clear_cells = _clear_set(config, first_click, rng)
    available = [coord for coord in coords if coord not in clear_cells]
    mine_count = _mine_count(config, rng)
    if config.hypothesis is GeneratorHypothesis.H4:
        mines = _sample_mines_without_four_run(available, mine_count, rng)
    elif config.hypothesis is GeneratorHypothesis.H5:
        mines = _sample_mines_without_four_run_or_three_adjacent(available, mine_count, rng)
    elif config.hypothesis is GeneratorHypothesis.H6:
        mines = _sample_mines_h6(
            available,
            mine_count,
            rng,
            config.soft_three_run_lambda,
        )
    elif config.hypothesis is GeneratorHypothesis.H7:
        mines = _sample_mines_h7(available, mine_count, rng)
    elif config.hypothesis is GeneratorHypothesis.H8:
        mines = _sample_mines_h8(
            available,
            mine_count,
            rng,
            config.soft_mine_edge_lambda,
        )
    else:
        mines = frozenset(rng.sample(available, mine_count))

    rewards: dict[CellCoord, RewardType] = {}
    for coord in coords:
        if coord in mines:
            continue
        rewards[coord] = (
            RewardType.DIAMOND if rng.random() < diamond_probability else RewardType.MONEY_BAG
        )

    return GeneratedRound(
        mines=mines,
        clear_cells=clear_cells,
        rewards=rewards,
        mine_count=mine_count,
        first_click=first_click,
    )
