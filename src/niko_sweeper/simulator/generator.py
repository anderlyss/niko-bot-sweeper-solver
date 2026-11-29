"""Board generation under the candidate clear-cell and mine-placement hypotheses."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable

from niko_sweeper.domain.board import BOARD_COLS, BOARD_ROWS, CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.simulator.types import (
    GeneratedRound,
    GeneratorConfig,
    GeneratorHypothesis,
)

_CORNER_DEGREE = 2
_EDGE_DEGREE = 3
_FOUR_RUN_LENGTH = 4
_THREE_ADJACENT_THRESHOLD = 3
_H4_MAX_ATTEMPTS = 1000
_H5_MAX_ATTEMPTS = 100_000
_H6_MAX_ATTEMPTS = 100_000
_THREE_RUN_LENGTH = 3


def _run_windows(run_length: int) -> tuple[int, ...]:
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


_FOUR_RUN_WINDOWS = _run_windows(_FOUR_RUN_LENGTH)
_THREE_RUN_WINDOWS = _run_windows(_THREE_RUN_LENGTH)


def _mines_mask(mines: Iterable[CellCoord]) -> int:
    mask = 0
    for coord in mines:
        mask |= 1 << coord.index
    return mask


def _has_four_run(mines: frozenset[CellCoord]) -> bool:
    """Return whether ``mines`` contains an orthogonal run of four or more cells.

    The board is 4x7, so an all-mine four-cell window is exactly a run of at least four.
    Checking the precomputed windows is cheaper than scanning the full grid.
    """
    mask = _mines_mask(mines)
    return any(mask & window == window for window in _FOUR_RUN_WINDOWS)


def _count_three_runs(mines: frozenset[CellCoord]) -> int:
    """Return the number of orthogonal three-cell windows filled entirely with mines.

    Windows may overlap, so a longer mine run contributes one window per three-cell slice.
    """
    mask = _mines_mask(mines)
    return sum(mask & window == window for window in _THREE_RUN_WINDOWS)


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


def _neighbors(coord: CellCoord) -> tuple[CellCoord, ...]:
    result: list[CellCoord] = []
    for dcol, drow in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        col = coord.col + dcol
        row = coord.row + drow
        if 0 <= col < BOARD_COLS and 0 <= row < BOARD_ROWS:
            result.append(CellCoord(col=col, row=row))
    return tuple(sorted(result, key=lambda candidate: candidate.index))


_NEIGHBOR_MASKS: tuple[int, ...] = tuple(
    sum(1 << neighbor.index for neighbor in _neighbors(coord)) for coord in all_coords()
)


def _neighbor_count(coord: CellCoord) -> int:
    return len(_neighbors(coord))


def _has_three_adjacent_safe_cell(mines: frozenset[CellCoord]) -> bool:
    """Return whether any safe (non-mine) cell has at least three mine neighbours.

    Mines themselves are ignored: a mine surrounded by other mines does not violate H5, only
    a clickable cell would reveal a forbidden number.
    """
    mine_mask = _mines_mask(mines)
    for index, neighbor_mask in enumerate(_NEIGHBOR_MASKS):
        if mine_mask & (1 << index):
            continue
        if (mine_mask & neighbor_mask).bit_count() >= _THREE_ADJACENT_THRESHOLD:
            return True
    return False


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
        RuntimeError: If H4, H5, or H6 cannot find a valid mine placement within its bounded
            attempt budget.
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
