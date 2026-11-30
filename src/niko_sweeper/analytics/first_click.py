"""Parallel first-click tournament under the H6-aware live policy.

Every first click is safe by rule. The only strategic effect is the H2 clear set: the click plus
two orthogonal neighbours. This module measures whether that clear-set location changes the
expected net after the first click.

The 28 positions are reduced to the eight orbits of the 4x7 board under horizontal and vertical
reflection. A single representative per orbit is simulated, then class summaries weight each
orbit by the number of cells it represents. This avoids pretending that symmetry-equivalent
starts are independent evidence.
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np

from niko_sweeper.domain.board import BOARD_COLS, BOARD_ROWS, CellCoord, all_coords
from niko_sweeper.simulator.belief import H6MCMCSampler
from niko_sweeper.simulator.montecarlo import simulate_round
from niko_sweeper.simulator.strategy import (
    FixedFirstClick,
    H6AwareGreedy,
    H6EVCashOut,
    Strategy,
)
from niko_sweeper.simulator.types import (
    EndReason,
    GeneratorConfig,
    RewardPayoutConfig,
)

_NORMAL_95_Z = 1.96
_MIN_SAMPLES_FOR_SPREAD = 2
_ORBIT_SEED_STRIDE = 1_000_003
_SHARD_SEED_STRIDE = 10_007
_SAMPLER_SEED_OFFSET = 50_000_003
_ORBIT_KIND = Literal["corner", "edge", "interior"]


@dataclass(frozen=True, slots=True)
class FirstClickOrbit:
    """One symmetry class of first-click positions."""

    representative: CellCoord
    cells: tuple[CellCoord, ...]
    kind: _ORBIT_KIND

    @property
    def name(self) -> str:
        """Return the row-major name of the representative."""
        return f"({self.representative.col},{self.representative.row})"


@dataclass(frozen=True, slots=True)
class FirstClickTournamentConfig:
    """Reproducible tournament settings.

    ``shards`` splits each orbit across processes. Keeping shards at or above the worker count
    prevents one slow orbit from leaving most cores idle.
    """

    games_per_orbit: int = 2_000
    seed: int = 20_261_201
    workers: int = 1
    shards: int = 16
    mcmc_samples: int = 200
    mcmc_burn_in: int = 200
    games_per_hour: int = 20
    bootstrap_resamples: int = 2_000

    def __post_init__(self) -> None:
        if self.games_per_orbit < 1:
            raise ValueError("games_per_orbit must be at least 1")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if self.shards < 1:
            raise ValueError("shards must be at least 1")
        if self.mcmc_samples < 1:
            raise ValueError("mcmc_samples must be at least 1")
        if self.mcmc_burn_in < 0:
            raise ValueError("mcmc_burn_in must be non-negative")
        if self.games_per_hour < 1:
            raise ValueError("games_per_hour must be at least 1")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be at least 1")


@dataclass(frozen=True, slots=True)
class FirstClickOrbitResult:
    """Outcome of one simulated first-click orbit."""

    orbit: FirstClickOrbit
    games: int
    mean_net: Decimal
    net_per_hour: Decimal
    stderr: Decimal
    ci_low: Decimal
    ci_high: Decimal
    bomb_rate: float
    cash_out_rate: float
    perfect_clear_rate: float


@dataclass(frozen=True, slots=True)
class FirstClickClassResult:
    """Weighted summary of all cells in a corner/edge/interior class."""

    kind: _ORBIT_KIND
    orbits: tuple[FirstClickOrbit, ...]
    cells: int
    games: int
    mean_net: Decimal
    net_per_hour: Decimal
    stderr: Decimal
    ci_low: Decimal
    ci_high: Decimal


@dataclass(frozen=True, slots=True)
class FirstClickComparison:
    """Descriptive difference between a class and the corner class."""

    kind: _ORBIT_KIND
    mean_difference: Decimal
    ci_low: Decimal
    ci_high: Decimal


@dataclass(frozen=True, slots=True)
class FirstClickTournamentResult:
    """Complete tournament output, including assumptions and per-orbit evidence."""

    config: FirstClickTournamentConfig
    bet: Decimal
    mine_prior: tuple[float, float]
    orbits: tuple[FirstClickOrbitResult, ...]
    classes: tuple[FirstClickClassResult, ...]
    comparisons: tuple[FirstClickComparison, ...]


@dataclass(frozen=True, slots=True)
class _Task:
    orbit_index: int
    col: int
    row: int
    games: int
    seed: int
    shard: int


@dataclass(frozen=True, slots=True)
class _ChunkResult:
    orbit_index: int
    nets: tuple[Decimal, ...]
    end_reasons: dict[str, int]


def _canonical(coord: CellCoord) -> CellCoord:
    reflected = (
        CellCoord(col=coord.col, row=coord.row),
        CellCoord(col=BOARD_COLS - 1 - coord.col, row=coord.row),
        CellCoord(col=coord.col, row=BOARD_ROWS - 1 - coord.row),
        CellCoord(col=BOARD_COLS - 1 - coord.col, row=BOARD_ROWS - 1 - coord.row),
    )
    return min(reflected, key=lambda cell: cell.index)


def _kind(coord: CellCoord) -> _ORBIT_KIND:
    on_vertical_edge = coord.col in (0, BOARD_COLS - 1)
    on_horizontal_edge = coord.row in (0, BOARD_ROWS - 1)
    if on_vertical_edge and on_horizontal_edge:
        return "corner"
    if on_vertical_edge or on_horizontal_edge:
        return "edge"
    return "interior"


def first_click_orbits() -> tuple[FirstClickOrbit, ...]:
    """Return the eight symmetry orbits of first-click positions.

    Returns:
        Orbits in row-major representative order. Their cells partition all 28 board cells.
    """
    grouped: dict[CellCoord, list[CellCoord]] = {}
    for coord in all_coords():
        grouped.setdefault(_canonical(coord), []).append(coord)

    orbits: list[FirstClickOrbit] = []
    for representative, cells in sorted(grouped.items(), key=lambda item: item[0].index):
        orbits.append(
            FirstClickOrbit(
                representative=representative,
                cells=tuple(sorted(cells, key=lambda cell: cell.index)),
                kind=_kind(representative),
            )
        )
    return tuple(orbits)


def _run_chunk(
    task: _Task,
    generator_config: GeneratorConfig,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    config: FirstClickTournamentConfig,
) -> _ChunkResult:
    first_click = CellCoord(col=task.col, row=task.row)
    nets: list[Decimal] = []
    counts: dict[str, int] = {reason.value: 0 for reason in EndReason}

    for local in range(task.games):
        game_seed = (
            task.seed
            + task.orbit_index * _ORBIT_SEED_STRIDE
            + task.shard * _SHARD_SEED_STRIDE
            + local
        )
        rng = random.Random(game_seed)
        sampler = H6MCMCSampler(
            sample_count=config.mcmc_samples,
            burn_in=config.mcmc_burn_in,
            mine_prior=generator_config.mine_prior,
            seed=game_seed + _SAMPLER_SEED_OFFSET,
        )
        strategy = Strategy(
            first_click=FixedFirstClick(first_click),
            continuation=H6AwareGreedy(sampler=sampler),
            cash_out=H6EVCashOut(sampler=sampler),
            mine_prior=generator_config.mine_prior,
        )
        result = simulate_round(generator_config, strategy, reward_config, bet, rng)
        nets.append(result.net)
        counts[result.end_reason.value] += 1

    return _ChunkResult(orbit_index=task.orbit_index, nets=tuple(nets), end_reasons=counts)


def _decimal_mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal(0)) / Decimal(len(values))


def _bootstrap_ci(values: Sequence[Decimal], resamples: int, seed: int) -> tuple[Decimal, Decimal]:
    if len(values) < _MIN_SAMPLES_FOR_SPREAD:
        mean = values[0]
        return mean, mean
    array = np.asarray([float(value) for value in values], dtype=np.float64)
    generator = np.random.default_rng(seed % (2**64))
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Decimal(str(float(low))), Decimal(str(float(high)))


def _summarize_nets(
    nets: Sequence[Decimal],
    *,
    resamples: int,
    seed: int,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    mean = _decimal_mean(nets)
    if len(nets) < _MIN_SAMPLES_FOR_SPREAD:
        return mean, Decimal(0), mean, mean
    variance = sum(((net - mean) ** 2 for net in nets), Decimal(0)) / Decimal(len(nets) - 1)
    stderr = (variance / Decimal(len(nets))).sqrt()
    low, high = _bootstrap_ci(nets, resamples, seed)
    return mean, stderr, min(low, mean), max(high, mean)


def _summarize_orbit(
    orbit: FirstClickOrbit,
    nets: Sequence[Decimal],
    counts: dict[str, int],
    config: FirstClickTournamentConfig,
) -> FirstClickOrbitResult:
    mean, stderr, low, high = _summarize_nets(
        nets,
        resamples=config.bootstrap_resamples,
        seed=config.seed + orbit.representative.index,
    )
    total = len(nets)
    return FirstClickOrbitResult(
        orbit=orbit,
        games=total,
        mean_net=mean,
        net_per_hour=mean * Decimal(config.games_per_hour),
        stderr=stderr,
        ci_low=low,
        ci_high=high,
        bomb_rate=counts[EndReason.BOMB.value] / total,
        cash_out_rate=counts[EndReason.CASH_OUT.value] / total,
        perfect_clear_rate=counts[EndReason.PERFECT_CLEAR.value] / total,
    )


def _summarize_class(
    kind: _ORBIT_KIND,
    members: Sequence[FirstClickOrbitResult],
    *,
    games_per_hour: int,
) -> FirstClickClassResult:
    total_weight = sum(len(member.orbit.cells) for member in members)
    mean = sum(member.mean_net * Decimal(len(member.orbit.cells)) for member in members) / Decimal(
        total_weight
    )
    variance = sum(
        (member.stderr * Decimal(len(member.orbit.cells))) ** 2 for member in members
    ) / Decimal(total_weight**2)
    stderr = variance.sqrt()
    half_width = Decimal(str(_NORMAL_95_Z)) * stderr
    return FirstClickClassResult(
        kind=kind,
        orbits=tuple(member.orbit for member in members),
        cells=total_weight,
        games=sum(member.games for member in members),
        mean_net=mean,
        net_per_hour=mean * Decimal(games_per_hour),
        stderr=stderr,
        ci_low=mean - half_width,
        ci_high=mean + half_width,
    )


def run_first_click_tournament(
    generator_config: GeneratorConfig,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    config: FirstClickTournamentConfig,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> FirstClickTournamentResult:
    """Run every symmetry orbit and aggregate the first-click evidence.

    Args:
        generator_config: H6 generator and mine prior used for every start.
        reward_config: Fitted per-bet payout model.
        bet: Fixed bet in the tournament.
        config: Games, seed, MCMC budget, and process/shard settings.
        progress: Optional callback ``(completed_chunks, total_chunks)`` for CLI reporting.

    Returns:
        Per-orbit results, weighted class summaries, and corner comparisons.

    Raises:
        ValueError: If the bet is non-positive or no tasks can be built.
    """
    if bet <= 0:
        raise ValueError("bet must be positive")

    orbit_defs = first_click_orbits()
    tasks = _build_tasks(orbit_defs, config)
    if not tasks:
        raise ValueError("no first-click tasks were generated")

    nets_by_orbit: dict[int, list[Decimal]] = {index: [] for index in range(len(orbit_defs))}
    counts_by_orbit: dict[int, dict[str, int]] = {
        index: {reason.value: 0 for reason in EndReason} for index in range(len(orbit_defs))
    }

    if config.workers == 1:
        for completed, task in enumerate(tasks, start=1):
            chunk = _run_chunk(task, generator_config, reward_config, bet, config)
            _merge_chunk(chunk, nets_by_orbit, counts_by_orbit)
            if progress is not None:
                progress(completed, len(tasks))
    else:
        completed = 0
        with ProcessPoolExecutor(max_workers=config.workers) as executor:
            futures = {
                executor.submit(
                    _run_chunk,
                    task,
                    generator_config,
                    reward_config,
                    bet,
                    config,
                ): task
                for task in tasks
            }
            for future in as_completed(futures):
                _merge_chunk(future.result(), nets_by_orbit, counts_by_orbit)
                completed += 1
                if progress is not None:
                    progress(completed, len(tasks))

    orbit_results = tuple(
        _summarize_orbit(
            orbit,
            nets_by_orbit[index],
            counts_by_orbit[index],
            config,
        )
        for index, orbit in enumerate(orbit_defs)
    )
    class_results = tuple(
        _summarize_class(
            kind,
            tuple(result for result in orbit_results if result.orbit.kind == kind),
            games_per_hour=config.games_per_hour,
        )
        for kind in ("corner", "edge", "interior")
    )
    corner = next(result for result in class_results if result.kind == "corner")
    comparisons = tuple(
        _compare_to_corner(result, corner) for result in class_results if result.kind != "corner"
    )
    return FirstClickTournamentResult(
        config=config,
        bet=bet,
        mine_prior=generator_config.mine_prior,
        orbits=orbit_results,
        classes=class_results,
        comparisons=comparisons,
    )


def _build_tasks(
    orbit_defs: Sequence[FirstClickOrbit],
    config: FirstClickTournamentConfig,
) -> list[_Task]:
    tasks: list[_Task] = []
    for orbit_index, orbit in enumerate(orbit_defs):
        base = config.games_per_orbit // config.shards
        remainder = config.games_per_orbit % config.shards
        for shard in range(config.shards):
            games = base + (1 if shard < remainder else 0)
            if games:
                tasks.append(
                    _Task(
                        orbit_index=orbit_index,
                        col=orbit.representative.col,
                        row=orbit.representative.row,
                        games=games,
                        seed=config.seed,
                        shard=shard,
                    )
                )
    return tasks


def _merge_chunk(
    chunk: _ChunkResult,
    nets_by_orbit: dict[int, list[Decimal]],
    counts_by_orbit: dict[int, dict[str, int]],
) -> None:
    nets_by_orbit[chunk.orbit_index].extend(chunk.nets)
    for reason, count in chunk.end_reasons.items():
        counts_by_orbit[chunk.orbit_index][reason] += count


def _compare_to_corner(
    result: FirstClickClassResult,
    corner: FirstClickClassResult,
) -> FirstClickComparison:
    difference = result.mean_net - corner.mean_net
    stderr = math.sqrt(float(result.stderr**2 + corner.stderr**2))
    half_width = Decimal(str(_NORMAL_95_Z * stderr))
    return FirstClickComparison(
        kind=result.kind,
        mean_difference=difference,
        ci_low=difference - half_width,
        ci_high=difference + half_width,
    )


def default_workers() -> int:
    """Return the process count used by the CLI by default."""
    return os.cpu_count() or 1


def result_to_dict(result: FirstClickTournamentResult) -> dict[str, object]:
    """Return a JSON-serializable representation with decimal strings."""
    return {
        "config": {
            "games_per_orbit": result.config.games_per_orbit,
            "seed": result.config.seed,
            "workers": result.config.workers,
            "shards": result.config.shards,
            "mcmc_samples": result.config.mcmc_samples,
            "mcmc_burn_in": result.config.mcmc_burn_in,
            "games_per_hour": result.config.games_per_hour,
            "bootstrap_resamples": result.config.bootstrap_resamples,
        },
        "bet": str(result.bet),
        "mine_prior": list(result.mine_prior),
        "orbits": [
            {
                "orbit": item.orbit.name,
                "kind": item.orbit.kind,
                "size": len(item.orbit.cells),
                "cells": [cell.model_dump() for cell in item.orbit.cells],
                "games": item.games,
                "mean_net": str(item.mean_net),
                "net_per_hour": str(item.net_per_hour),
                "stderr": str(item.stderr),
                "ci_low": str(item.ci_low),
                "ci_high": str(item.ci_high),
                "bomb_rate": item.bomb_rate,
                "cash_out_rate": item.cash_out_rate,
                "perfect_clear_rate": item.perfect_clear_rate,
            }
            for item in result.orbits
        ],
        "classes": [
            {
                "kind": item.kind,
                "orbits": [orbit.name for orbit in item.orbits],
                "cells": item.cells,
                "games": item.games,
                "mean_net": str(item.mean_net),
                "net_per_hour": str(item.net_per_hour),
                "stderr": str(item.stderr),
                "ci_low": str(item.ci_low),
                "ci_high": str(item.ci_high),
            }
            for item in result.classes
        ],
        "comparisons": [
            {
                "kind": item.kind,
                "mean_difference": str(item.mean_difference),
                "ci_low": str(item.ci_low),
                "ci_high": str(item.ci_high),
            }
            for item in result.comparisons
        ],
    }


def result_to_markdown(result: FirstClickTournamentResult) -> str:
    """Render the tournament as deterministic Markdown."""
    lines = [
        "# First-click tournament",
        "",
        f"- Bet: {result.bet}; P(8)={result.mine_prior[0]:.4f}, P(9)={result.mine_prior[1]:.4f}.",
        f"- Games per orbit: {result.config.games_per_orbit}; "
        f"MCMC {result.config.mcmc_samples}/{result.config.mcmc_burn_in}; "
        f"{result.config.games_per_hour} games/hour.",
        "- Every first click is safe; this measures clear-set/continuation EV only.",
        "",
        "## Orbit starts",
        "",
        "| Start | Kind | Cells | Mean net | 95% CI | Net/hour | Bomb | Cash-out | Perfect |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {item.orbit.name} | {item.orbit.kind} | {len(item.orbit.cells)} | "
        f"{item.mean_net:,.2f} | {item.ci_low:,.2f} to {item.ci_high:,.2f} | "
        f"{item.net_per_hour:,.2f} | "
        f"{item.bomb_rate:.3f} | {item.cash_out_rate:.3f} | {item.perfect_clear_rate:.3f} |"
        for item in result.orbits
    )
    lines.extend(
        [
            "",
            "## Classes",
            "",
            "| Class | Orbits | Mean net | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for item in result.classes:
        names = ", ".join(orbit.name for orbit in item.orbits)
        lines.append(
            f"| {item.kind} | {names} | {item.mean_net} | {item.ci_low} to {item.ci_high} |"
        )
    lines.extend(
        [
            "",
            "## Corner comparisons",
            "",
            "| Class | Difference | Descriptive 95% CI |",
            "|---|---:|---:|",
        ]
    )
    lines.extend(
        f"| {item.kind} | {item.mean_difference:,.2f} | {item.ci_low:,.2f} to {item.ci_high:,.2f} |"
        for item in result.comparisons
    )
    return "\n".join(lines) + "\n"
