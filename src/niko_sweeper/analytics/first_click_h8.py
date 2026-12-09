"""New-era first-click tournament over all 28 cells under the H8 generator.

The legacy :mod:`niko_sweeper.analytics.first_click` tournament collapses the 4x7 board into
eight reflection orbits and runs the H6-aware policy. This module answers a different question
for the 2026-12-08 era: which *individual* first-click cell is best when the board is generated
by H8 and the player uses the H8-aware 200-particle policy or the H8 EV 200-particle policy.

The design keeps the legacy tournament untouched. Each screened cell is evaluated by the public
paired benchmark :func:`niko_sweeper.analytics.h8_pilot.run_h8_pilot` on one shard of boards, so
both strategies replay the same generated board. Shards are spread across processes; the runner
first evaluates all 28 cells at the screening budget, ranks them, then re-runs the selected
finalists at the full budget.

Ranking rule (also emitted in the artifacts): cells are ordered by the mean of the two
strategies' mean net. With equal games per strategy this equals the grand mean of all games.
Ties are broken by the higher worst-strategy mean, then by row-major cell index. This is one
reasonable interpretation of "most profitable cell"; ranking by the worse strategy alone would
produce a different order and is deliberately not used silently.
"""

from __future__ import annotations

import math
import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from decimal import Decimal
from time import perf_counter

import numpy as np

from niko_sweeper.analytics.h8_pilot import (
    H8PilotConfig,
    H8PilotRound,
    _parse_variant,
    run_h8_pilot,
)
from niko_sweeper.domain.board import (
    BOARD_COLS,
    BOARD_ROWS,
    CELL_COUNT,
    CellCoord,
    all_coords,
)
from niko_sweeper.simulator.types import EndReason, GeneratorConfig, RewardPayoutConfig

_DEFAULT_STRATEGIES = ("h8_aware_200", "h8_ev_200")
_REQUIRED_STRATEGY_COUNT = 2
_DEFAULT_SEED = 20_261_208
DEFAULT_BET = Decimal("30000")
_MIN_SAMPLES_FOR_SPREAD = 2
_CELL_SEED_STRIDE = 100_000_019
_SHARD_SEED_STRIDE = 10_007
_FINALIST_PHASE_OFFSET = 7_000_000_007

RANKING_RULE = (
    "Cells are ranked by the mean of the two strategies' mean net over the screening games "
    "(equal to the grand mean when both strategies play the same number of games). Ties are "
    "broken by the higher worst-strategy mean, then by row-major cell index. Ranking by the "
    "worse strategy alone would be a different interpretation and is not used here."
)


@dataclass(frozen=True, slots=True)
class FirstClickH8Config:
    """Reproducible settings for the new-era first-click tournament.

    ``screening_games_per_cell`` is the cheap pass over all 28 cells. The best
    ``finalist_count`` cells are then re-run with ``finalist_games_per_cell`` using an
    independent seed block. ``shards_per_cell`` splits each cell across processes; the total
    task count is ``cells * shards_per_cell`` so several cores stay busy even for the six-cell
    follow-up.
    """

    screening_games_per_cell: int = 300
    finalist_games_per_cell: int = 2_000
    finalist_count: int = 6
    strategies: tuple[str, ...] = _DEFAULT_STRATEGIES
    seed: int = _DEFAULT_SEED
    workers: int = 1
    shards_per_cell: int = 8
    mcmc_burn_in: int = 500
    thinning: int = 5
    chains: int = 4
    games_per_hour: int = 20
    bootstrap_resamples: int = 2_000
    soft_mine_edge_lambda: float = 0.48

    def __post_init__(self) -> None:
        if self.screening_games_per_cell < 1:
            raise ValueError("screening_games_per_cell must be at least 1")
        if self.finalist_games_per_cell < 1:
            raise ValueError("finalist_games_per_cell must be at least 1")
        if not 1 <= self.finalist_count <= CELL_COUNT:
            raise ValueError(f"finalist_count must be between 1 and {CELL_COUNT}")
        if len(self.strategies) != _REQUIRED_STRATEGY_COUNT:
            raise ValueError("exactly two strategies are required")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must be unique")
        for label in self.strategies:
            _parse_variant(label)
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if self.shards_per_cell < 1:
            raise ValueError("shards_per_cell must be at least 1")
        if self.mcmc_burn_in < 0 or self.thinning < 1 or self.chains < 1:
            raise ValueError("sampler settings are invalid")
        if self.games_per_hour < 1:
            raise ValueError("games_per_hour must be at least 1")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be at least 1")
        if not math.isfinite(self.soft_mine_edge_lambda) or self.soft_mine_edge_lambda < 0.0:
            raise ValueError("soft_mine_edge_lambda must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class FirstClickH8StrategyResult:
    """Per-strategy outcome for one first-click cell."""

    policy: str
    games: int
    mean_net: Decimal
    stderr: Decimal
    ci_low: Decimal
    ci_high: Decimal
    net_per_hour: Decimal
    bomb_rate: float
    cash_out_rate: float
    perfect_clear_rate: float
    mean_clicks: float
    mean_seconds: float


@dataclass(frozen=True, slots=True)
class FirstClickH8CellResult:
    """Both strategies' outcome at one first-click cell."""

    cell: CellCoord
    games_per_strategy: int
    strategies: tuple[FirstClickH8StrategyResult, ...]

    @property
    def name(self) -> str:
        """Return the row-major ``(col,row)`` display name."""
        return f"({self.cell.col},{self.cell.row})"

    @property
    def kind(self) -> str:
        """Return the coarse corner/edge/interior class of the cell."""
        on_vertical_edge = self.cell.col in (0, BOARD_COLS - 1)
        on_horizontal_edge = self.cell.row in (0, BOARD_ROWS - 1)
        if on_vertical_edge and on_horizontal_edge:
            return "corner"
        if on_vertical_edge or on_horizontal_edge:
            return "edge"
        return "interior"

    @property
    def ranking_mean(self) -> Decimal:
        """Return the mean net averaged across the configured strategies."""
        return sum((strategy.mean_net for strategy in self.strategies), Decimal(0)) / Decimal(
            len(self.strategies)
        )

    @property
    def worst_strategy_mean(self) -> Decimal:
        """Return the lower of the strategies' mean nets (the ranking tie-break)."""
        return min(strategy.mean_net for strategy in self.strategies)


@dataclass(frozen=True, slots=True)
class FirstClickH8TournamentResult:
    """Complete two-phase tournament output, including the selected cells."""

    config: FirstClickH8Config
    bet: Decimal
    mine_prior: tuple[float, float]
    generator_config: GeneratorConfig
    reward_config: RewardPayoutConfig
    screening: tuple[FirstClickH8CellResult, ...]
    finalists: tuple[FirstClickH8CellResult, ...]
    screening_elapsed_s: float
    finalist_elapsed_s: float
    total_elapsed_s: float


@dataclass(frozen=True, slots=True)
class _ShardTask:
    cell: CellCoord
    shard: int
    games: int
    board_offset: int
    seed: int
    generator: GeneratorConfig
    reward: RewardPayoutConfig
    bet: Decimal
    config: FirstClickH8Config


@dataclass(frozen=True, slots=True)
class _ShardResult:
    cell_index: int
    shard: int
    board_offset: int
    rounds: tuple[H8PilotRound, ...]
    elapsed_s: float


def _cell_seed(cell: CellCoord, *, finalist_phase: bool, config: FirstClickH8Config) -> int:
    base = config.seed + (_FINALIST_PHASE_OFFSET if finalist_phase else 0)
    return base + cell.index * _CELL_SEED_STRIDE


def _shard_seed(
    cell: CellCoord,
    shard: int,
    *,
    finalist_phase: bool,
    config: FirstClickH8Config,
) -> int:
    return (
        _cell_seed(cell, finalist_phase=finalist_phase, config=config) + shard * _SHARD_SEED_STRIDE
    )


def split_games(total: int, shards: int) -> tuple[int, ...]:
    """Split ``total`` games into ``shards`` nearly equal non-negative parts.

    Raises:
        ValueError: If ``total`` is negative or ``shards`` is not positive.
    """
    if total < 0:
        raise ValueError("total must be non-negative")
    if shards < 1:
        raise ValueError("shards must be at least 1")
    base, remainder = divmod(total, shards)
    return tuple(base + (1 if index < remainder else 0) for index in range(shards))


def _build_tasks(  # noqa: PLR0913 - explicit scenario parameters
    cells: Sequence[CellCoord],
    games_per_cell: int,
    *,
    finalist_phase: bool,
    config: FirstClickH8Config,
    generator: GeneratorConfig,
    reward: RewardPayoutConfig,
    bet: Decimal,
) -> list[_ShardTask]:
    tasks: list[_ShardTask] = []
    for cell in cells:
        offset = 0
        for shard, games in enumerate(split_games(games_per_cell, config.shards_per_cell)):
            if games == 0:
                continue
            tasks.append(
                _ShardTask(
                    cell=cell,
                    shard=shard,
                    games=games,
                    board_offset=offset,
                    seed=_shard_seed(cell, shard, finalist_phase=finalist_phase, config=config),
                    generator=generator,
                    reward=reward,
                    bet=bet,
                    config=config,
                )
            )
            offset += games
    return tasks


def _run_shard(task: _ShardTask) -> _ShardResult:
    pilot_config = H8PilotConfig(
        boards=task.games,
        variants=task.config.strategies,
        seed=task.seed,
        workers=1,
        first_click=task.cell,
        mcmc_burn_in=task.config.mcmc_burn_in,
        thinning=task.config.thinning,
        chains=task.config.chains,
        games_per_hour=task.config.games_per_hour,
        bootstrap_resamples=task.config.bootstrap_resamples,
        soft_mine_edge_lambda=task.config.soft_mine_edge_lambda,
    )
    result = run_h8_pilot(task.generator, task.reward, task.bet, pilot_config)
    return _ShardResult(
        cell_index=task.cell.index,
        shard=task.shard,
        board_offset=task.board_offset,
        rounds=result.rounds,
        elapsed_s=result.elapsed_s,
    )


def _execute(
    tasks: Sequence[_ShardTask],
    *,
    workers: int,
    progress: Callable[[int, int], None] | None,
) -> tuple[_ShardResult, ...]:
    if not tasks:
        return ()
    if workers == 1 or len(tasks) == 1:
        results: list[_ShardResult] = []
        for completed, task in enumerate(tasks, start=1):
            results.append(_run_shard(task))
            if progress is not None:
                progress(completed, len(tasks))
        return tuple(results)

    completed = 0
    results = []
    context = multiprocessing.get_context("fork") if os.name == "posix" else None
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=context,
    ) as executor:
        futures = {executor.submit(_run_shard, task): task for task in tasks}
        for future in as_completed(futures):
            results.append(future.result())
            completed += 1
            if progress is not None:
                progress(completed, len(tasks))
    return tuple(results)


def _group_by_cell(
    shards: Sequence[_ShardResult],
) -> dict[int, list[H8PilotRound]]:
    grouped: dict[int, list[H8PilotRound]] = {}
    for shard in shards:
        rounds = grouped.setdefault(shard.cell_index, [])
        rounds.extend(
            replace(round_, board_index=shard.board_offset + round_.board_index)
            for round_ in shard.rounds
        )
    for rounds in grouped.values():
        rounds.sort(key=lambda item: (item.board_index, item.policy))
    return grouped


def _bootstrap_ci(
    values: Sequence[Decimal],
    resamples: int,
    seed: int,
) -> tuple[Decimal, Decimal]:
    if len(values) < _MIN_SAMPLES_FOR_SPREAD:
        mean = values[0] if values else Decimal(0)
        return mean, mean
    array = np.asarray([float(value) for value in values], dtype=np.float64)
    generator = np.random.default_rng(seed % (2**64))
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Decimal(str(float(low))), Decimal(str(float(high)))


def _stderr(values: Sequence[Decimal], mean: Decimal) -> Decimal:
    if len(values) < _MIN_SAMPLES_FOR_SPREAD:
        return Decimal(0)
    variance = sum(((value - mean) ** 2 for value in values), Decimal(0)) / Decimal(len(values) - 1)
    return (variance / Decimal(len(values))).sqrt()


def _summarize_cell(
    cell: CellCoord,
    rounds: Sequence[H8PilotRound],
    *,
    config: FirstClickH8Config,
    finalist_phase: bool,
) -> FirstClickH8CellResult:
    strategies: list[FirstClickH8StrategyResult] = []
    base_seed = _cell_seed(cell, finalist_phase=finalist_phase, config=config)
    for policy_index, policy in enumerate(config.strategies):
        policy_rounds = [round_ for round_ in rounds if round_.policy == policy]
        if not policy_rounds:
            raise ValueError(f"no rounds for policy {policy!r} at cell {cell.col},{cell.row}")
        nets = [round_.net for round_ in policy_rounds]
        mean = sum(nets, Decimal(0)) / Decimal(len(nets))
        low, high = _bootstrap_ci(
            nets,
            config.bootstrap_resamples,
            base_seed + policy_index,
        )
        total = len(policy_rounds)
        strategies.append(
            FirstClickH8StrategyResult(
                policy=policy,
                games=total,
                mean_net=mean,
                stderr=_stderr(nets, mean),
                ci_low=min(low, mean),
                ci_high=max(high, mean),
                net_per_hour=mean * Decimal(config.games_per_hour),
                bomb_rate=sum(r.end_reason is EndReason.BOMB for r in policy_rounds) / total,
                cash_out_rate=sum(r.end_reason is EndReason.CASH_OUT for r in policy_rounds)
                / total,
                perfect_clear_rate=sum(r.perfect_clear for r in policy_rounds) / total,
                mean_clicks=sum(r.clicks for r in policy_rounds) / total,
                mean_seconds=sum(r.elapsed_s for r in policy_rounds) / total,
            )
        )
    return FirstClickH8CellResult(
        cell=cell,
        games_per_strategy=min(strategy.games for strategy in strategies),
        strategies=tuple(strategies),
    )


def rank_cells(
    cells: Sequence[FirstClickH8CellResult],
) -> tuple[FirstClickH8CellResult, ...]:
    """Return cells ordered by the documented ranking rule.

    Higher ranking mean first, then higher worst-strategy mean, then row-major cell index.
    """
    return tuple(
        sorted(
            cells,
            key=lambda item: (
                -item.ranking_mean,
                -item.worst_strategy_mean,
                item.cell.index,
            ),
        )
    )


def select_finalists(
    screening: Sequence[FirstClickH8CellResult],
    count: int,
) -> tuple[FirstClickH8CellResult, ...]:
    """Return the best ``count`` screening cells under :func:`rank_cells`.

    Raises:
        ValueError: If ``count`` is not in ``1..len(screening)``.
    """
    if not 1 <= count <= len(screening):
        raise ValueError("count must be between 1 and the number of screening cells")
    return rank_cells(screening)[:count]


def run_first_click_h8_tournament(
    generator_config: GeneratorConfig,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    config: FirstClickH8Config,
    *,
    progress: Callable[[str, int, int], None] | None = None,
) -> FirstClickH8TournamentResult:
    """Run the two-phase H8 first-click tournament.

    Phase one evaluates all 28 cells at ``screening_games_per_cell``. The selected finalists are
    re-run on an independent seed block at ``finalist_games_per_cell``.

    Args:
        generator_config: H8 generator with ``mine_prior=(1.0, 0.0)`` and the matching edge lambda.
        reward_config: New-era all-8 payout model.
        bet: Fixed bet for every round.
        config: Budgets, strategies, seeds, process and shard settings.
        progress: Optional callback ``(phase, completed, total)`` where ``phase`` is
            ``"screening"`` or ``"finalist"``.

    Returns:
        Screening results for all 28 cells, full-budget finalist results, seeds, and runtimes.

    Raises:
        ValueError: If the bet is non-positive, the generator is not H8, or the edge lambda
            differs from the generator's.
    """
    if bet <= 0:
        raise ValueError("bet must be positive")
    if generator_config.hypothesis.value != "H8":
        raise ValueError("run_first_click_h8_tournament requires the H8 generator hypothesis")
    if config.soft_mine_edge_lambda != generator_config.soft_mine_edge_lambda:
        raise ValueError("config and generator soft_mine_edge_lambda must match")

    cells = all_coords()
    started = perf_counter()
    screening_tasks = _build_tasks(
        cells,
        config.screening_games_per_cell,
        finalist_phase=False,
        config=config,
        generator=generator_config,
        reward=reward_config,
        bet=bet,
    )
    screening_started = perf_counter()
    screening_shards = _execute(
        screening_tasks,
        workers=config.workers,
        progress=(
            None
            if progress is None
            else lambda completed, total: progress("screening", completed, total)
        ),
    )
    screening_elapsed = perf_counter() - screening_started

    screening_rounds = _group_by_cell(screening_shards)
    screening = tuple(
        _summarize_cell(
            cell,
            screening_rounds[cell.index],
            config=config,
            finalist_phase=False,
        )
        for cell in cells
    )
    finalist_cells = tuple(
        result.cell for result in select_finalists(screening, config.finalist_count)
    )

    finalist_tasks = _build_tasks(
        finalist_cells,
        config.finalist_games_per_cell,
        finalist_phase=True,
        config=config,
        generator=generator_config,
        reward=reward_config,
        bet=bet,
    )
    finalist_started = perf_counter()
    finalist_shards = _execute(
        finalist_tasks,
        workers=config.workers,
        progress=(
            None
            if progress is None
            else lambda completed, total: progress("finalist", completed, total)
        ),
    )
    finalist_elapsed = perf_counter() - finalist_started

    finalist_rounds = _group_by_cell(finalist_shards)
    finalists = tuple(
        _summarize_cell(
            cell,
            finalist_rounds[cell.index],
            config=config,
            finalist_phase=True,
        )
        for cell in finalist_cells
    )

    return FirstClickH8TournamentResult(
        config=config,
        bet=bet,
        mine_prior=generator_config.mine_prior,
        generator_config=generator_config,
        reward_config=reward_config,
        screening=screening,
        finalists=finalists,
        screening_elapsed_s=screening_elapsed,
        finalist_elapsed_s=finalist_elapsed,
        total_elapsed_s=perf_counter() - started,
    )


def best_cell_by_strategy(
    finalists: Sequence[FirstClickH8CellResult],
    policies: Sequence[str],
) -> dict[str, tuple[CellCoord, FirstClickH8StrategyResult]]:
    """Return the highest-mean finalist cell for each strategy.

    Ties are broken by row-major cell index, so the mapping is deterministic.
    """
    best: dict[str, tuple[CellCoord, FirstClickH8StrategyResult]] = {}
    for policy in policies:
        candidates: list[tuple[CellCoord, FirstClickH8StrategyResult]] = [
            (cell.cell, strategy)
            for cell in finalists
            for strategy in cell.strategies
            if strategy.policy == policy
        ]
        if not candidates:
            continue
        best[policy] = min(
            candidates,
            key=lambda item: (-item[1].mean_net, item[0].index),
        )
    return best


def _strategy_dict(strategy: FirstClickH8StrategyResult) -> dict[str, object]:
    return {
        "policy": strategy.policy,
        "games": strategy.games,
        "mean_net": str(strategy.mean_net),
        "stderr": str(strategy.stderr),
        "ci_low": str(strategy.ci_low),
        "ci_high": str(strategy.ci_high),
        "net_per_hour": str(strategy.net_per_hour),
        "bomb_rate": strategy.bomb_rate,
        "cash_out_rate": strategy.cash_out_rate,
        "perfect_clear_rate": strategy.perfect_clear_rate,
        "mean_clicks": strategy.mean_clicks,
        "mean_seconds": strategy.mean_seconds,
    }


def _cell_dict(result: FirstClickH8CellResult) -> dict[str, object]:
    return {
        "cell": result.name,
        "kind": result.kind,
        "col": result.cell.col,
        "row": result.cell.row,
        "games_per_strategy": result.games_per_strategy,
        "ranking_mean": str(result.ranking_mean),
        "worst_strategy_mean": str(result.worst_strategy_mean),
        "strategies": [_strategy_dict(strategy) for strategy in result.strategies],
    }


def result_to_dict(result: FirstClickH8TournamentResult) -> dict[str, object]:
    """Return a JSON-serializable tournament result with decimal strings."""
    best = best_cell_by_strategy(result.finalists, result.config.strategies)
    return {
        "ranking_rule": RANKING_RULE,
        "config": {
            "screening_games_per_cell": result.config.screening_games_per_cell,
            "finalist_games_per_cell": result.config.finalist_games_per_cell,
            "finalist_count": result.config.finalist_count,
            "strategies": list(result.config.strategies),
            "seed": result.config.seed,
            "workers": result.config.workers,
            "shards_per_cell": result.config.shards_per_cell,
            "mcmc_burn_in": result.config.mcmc_burn_in,
            "thinning": result.config.thinning,
            "chains": result.config.chains,
            "games_per_hour": result.config.games_per_hour,
            "bootstrap_resamples": result.config.bootstrap_resamples,
            "soft_mine_edge_lambda": result.config.soft_mine_edge_lambda,
        },
        "bet": str(result.bet),
        "mine_prior": list(result.mine_prior),
        "generator_hypothesis": result.generator_config.hypothesis.value,
        "generator_config": result.generator_config.model_dump(mode="json"),
        "reward_config": result.reward_config.model_dump(mode="json"),
        "elapsed_s": {
            "screening": result.screening_elapsed_s,
            "finalist": result.finalist_elapsed_s,
            "total": result.total_elapsed_s,
        },
        "screening": [_cell_dict(cell) for cell in result.screening],
        "selected_cells": [cell.name for cell in result.finalists],
        "finalists": [_cell_dict(cell) for cell in result.finalists],
        "best_cell_by_strategy": {
            policy: {
                "cell": f"({cell.col},{cell.row})",
                "col": cell.col,
                "row": cell.row,
                "mean_net": str(strategy.mean_net),
                "ci_low": str(strategy.ci_low),
                "ci_high": str(strategy.ci_high),
                "net_per_hour": str(strategy.net_per_hour),
            }
            for policy, (cell, strategy) in best.items()
        },
    }


def _strategy_cells(strategy: FirstClickH8StrategyResult) -> str:
    return f"{strategy.mean_net:,.2f} ({strategy.ci_low:,.2f} to {strategy.ci_high:,.2f})"


def result_to_markdown(result: FirstClickH8TournamentResult) -> str:
    """Render the tournament as deterministic Markdown."""
    config = result.config
    best = best_cell_by_strategy(result.finalists, config.strategies)
    lines = [
        "# H8 first-click tournament (new era, 2026-12-08)",
        "",
        f"- Generator: {result.generator_config.hypothesis.value}; "
        f"P(8)={result.mine_prior[0]:.4f}, P(9)={result.mine_prior[1]:.4f}; "
        f"lambda_edges={config.soft_mine_edge_lambda}.",
        f"- Payout: {result.reward_config.era} all-8 model; bet {result.bet}; "
        f"{config.games_per_hour} games/hour.",
        f"- Strategies: {', '.join(config.strategies)}.",
        f"- Screening: {config.screening_games_per_cell} games per cell per strategy across "
        f"all 28 cells; finalists: {config.finalist_games_per_cell} games per cell per strategy.",
        f"- Sampler: burn-in {config.mcmc_burn_in}, thinning {config.thinning}, "
        f"chains {config.chains}; shards/cell {config.shards_per_cell}.",
        f"- Seed {config.seed}; {config.workers} workers.",
        f"- Runtime: screening {result.screening_elapsed_s:.1f} s, finalist "
        f"{result.finalist_elapsed_s:.1f} s, total {result.total_elapsed_s:.1f} s.",
        f"- Ranking: {RANKING_RULE}",
        "",
        "## Screening: all 28 cells",
        "",
        "| Cell | Kind | Rank mean | Worst mean | "
        + " | ".join(f"{policy} mean (95% CI)" for policy in config.strategies)
        + " |",
        "|---|---:|---:|---:|" + "---:|" * len(config.strategies),
    ]
    for cell in rank_cells(result.screening):
        strategy_cells = " | ".join(_strategy_cells(strategy) for strategy in cell.strategies)
        lines.append(
            f"| {cell.name} | {cell.kind} | {cell.ranking_mean:,.2f} | "
            f"{cell.worst_strategy_mean:,.2f} | {strategy_cells} |"
        )

    selected_names = {cell.name for cell in result.finalists}
    selected_screening = [
        cell for cell in rank_cells(result.screening) if cell.name in selected_names
    ]
    lines.extend(
        [
            "",
            "## Selected finalists",
            "",
            f"Selected on the {config.screening_games_per_cell}-game screening mean and "
            f"re-run below at {config.finalist_games_per_cell} games.",
            "",
            "| Rank | Cell | Kind | Screening rank mean | Screening worst mean |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for rank, cell in enumerate(selected_screening, start=1):
        lines.append(
            f"| {rank} | {cell.name} | {cell.kind} | {cell.ranking_mean:,.2f} | "
            f"{cell.worst_strategy_mean:,.2f} |"
        )

    lines.extend(
        [
            "",
            f"## Finalist results ({config.finalist_games_per_cell} games per cell per strategy)",
            "",
            "| Cell | Policy | Mean net | 95% CI | Net/hour | Bomb | Cash-out | Perfect | "
            "Clicks | s/round |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    lines.extend(
        f"| {cell.name} | {strategy.policy} | {strategy.mean_net:,.2f} | "
        f"{strategy.ci_low:,.2f} to {strategy.ci_high:,.2f} | "
        f"{strategy.net_per_hour:,.2f} | {strategy.bomb_rate:.3f} | "
        f"{strategy.cash_out_rate:.3f} | {strategy.perfect_clear_rate:.3f} | "
        f"{strategy.mean_clicks:.2f} | {strategy.mean_seconds:.3f} |"
        for cell in result.finalists
        for strategy in cell.strategies
    )

    lines.extend(["", "## Best finalist cell per strategy", ""])
    for policy, (best_cell, best_strategy) in best.items():
        lines.append(
            f"- `{policy}`: {best_cell.col},{best_cell.row} with "
            f"{best_strategy.mean_net:,.2f}/game "
            f"(95% CI {best_strategy.ci_low:,.2f} to {best_strategy.ci_high:,.2f}; "
            f"net/hour {best_strategy.net_per_hour:,.2f})."
        )
    return "\n".join(lines) + "\n"


def default_workers() -> int:
    """Return the default worker count used by the CLI."""
    return os.cpu_count() or 1


__all__ = [
    "DEFAULT_BET",
    "RANKING_RULE",
    "FirstClickH8CellResult",
    "FirstClickH8Config",
    "FirstClickH8StrategyResult",
    "FirstClickH8TournamentResult",
    "best_cell_by_strategy",
    "default_workers",
    "rank_cells",
    "result_to_dict",
    "result_to_markdown",
    "run_first_click_h8_tournament",
    "select_finalists",
    "split_games",
]
