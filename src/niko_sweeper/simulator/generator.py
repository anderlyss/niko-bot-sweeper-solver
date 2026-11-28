"""Board generation under the three candidate clear-cell hypotheses."""

from __future__ import annotations

import random
from collections.abc import Callable

from niko_sweeper.domain.board import BOARD_COLS, BOARD_ROWS, CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.simulator.types import (
    GeneratedRound,
    GeneratorConfig,
    GeneratorHypothesis,
)

_CORNER_DEGREE = 2
_EDGE_DEGREE = 3


def _neighbors(coord: CellCoord) -> tuple[CellCoord, ...]:
    result: list[CellCoord] = []
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
            result.append(CellCoord(col=col, row=row))
    return tuple(sorted(result, key=lambda candidate: candidate.index))


def _neighbor_count(coord: CellCoord) -> int:
    return len(_neighbors(coord))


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
    elif config.hypothesis is GeneratorHypothesis.H2:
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
    """
    if not 0.0 <= diamond_probability <= 1.0:
        raise ValueError("diamond_probability must be in [0, 1]")

    coords = all_coords()
    if first_click not in coords:
        raise ValueError(f"first click ({first_click.col}, {first_click.row}) is outside the board")

    clear_cells = _clear_set(config, first_click, rng)
    available = [coord for coord in coords if coord not in clear_cells]
    mine_count = _mine_count(config, rng)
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
