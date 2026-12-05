"""Paired pilot for POMCP against the H6-aware policy.

Every board is generated once and replayed by every policy, so the comparison is paired by
world. This is a research benchmark: it uses the same fitted payout model and H6 generator as
the simulator's H6-aware target, and it never feeds true hidden mines or rewards to POMCP.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import random
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from decimal import Decimal
from time import perf_counter

import numpy as np

from niko_sweeper.domain.board import CELL_COUNT, CellCoord
from niko_sweeper.simulator.belief import H6MCMCSampler
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.pomcp import POMCPPolicy
from niko_sweeper.simulator.state import RoundState
from niko_sweeper.simulator.strategy import (
    BayesianGreedy,
    CashOut,
    EVGreedyCashOut,
    FixedFirstClick,
    H6AwareGreedy,
    H6EVCashOut,
    Strategy,
)
from niko_sweeper.simulator.types import (
    EndReason,
    GeneratedRound,
    GeneratorConfig,
    RewardPayoutConfig,
)

_H6_LABEL = "h6_aware"
_POLICY_SEED_STRIDE = 10_007
_BOARD_SEED_STRIDE = 1_000_003
_NORMAL_95_Z = 1.96
_MIN_SAMPLES_FOR_SPREAD = 2
_PROMISING_DELTA = 1_000.0


@dataclass(frozen=True, slots=True)
class PomcpPilotConfig:
    """Paired pilot settings.

    ``budgets`` are POMCP simulation counts per decision. The H6-aware baseline is always run.
    The board seed and each policy's RNG seed are derived from ``seed`` and the board index, so
    the run is reproducible.
    """

    boards: int = 300
    budgets: tuple[int, ...] = (100, 500, 2_000)
    seed: int = 20_261_201
    workers: int = 16
    first_click: CellCoord = field(default_factory=lambda: CellCoord(col=1, row=0))
    mcmc_samples: int = 200
    mcmc_burn_in: int = 200
    pomcp_worlds: int = 200
    pomcp_max_depth: int = 16
    pomcp_max_rollout_steps: int = 16
    pomcp_max_actions: int | None = 6
    rollout: str = "cheap"
    rollout_h6_samples: int = 20
    rollout_h6_burn_in: int = 20
    exploration: float = 1.4
    games_per_hour: int = 20
    bootstrap_resamples: int = 2_000

    def __post_init__(self) -> None:
        if self.boards < 1:
            raise ValueError("boards must be at least 1")
        if not self.budgets or any(budget < 1 for budget in self.budgets):
            raise ValueError("budgets must contain positive simulation counts")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if self.mcmc_samples < 1 or self.mcmc_burn_in < 0:
            raise ValueError("MCMC settings are invalid")
        if self.pomcp_worlds < 1:
            raise ValueError("pomcp_worlds must be at least 1")
        if self.pomcp_max_depth < 1 or self.pomcp_max_rollout_steps < 1:
            raise ValueError("POMCP depth limits must be positive")
        if self.pomcp_max_actions is not None and self.pomcp_max_actions < 1:
            raise ValueError("pomcp_max_actions must be positive when set")
        if self.rollout not in {"cheap", "h6_aware"}:
            raise ValueError("rollout must be 'cheap' or 'h6_aware'")
        if self.rollout_h6_samples < 1 or self.rollout_h6_burn_in < 0:
            raise ValueError("H6 rollout MCMC settings are invalid")
        if not math.isfinite(self.exploration) or self.exploration <= 0.0:
            raise ValueError("exploration must be finite and positive")
        if self.games_per_hour < 1:
            raise ValueError("games_per_hour must be at least 1")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be at least 1")


@dataclass(frozen=True, slots=True)
class PilotRound:
    """One policy replay of one pre-generated board."""

    board_index: int
    policy: str
    simulations: int | None
    net: Decimal
    end_reason: EndReason
    opened_cells: int
    clicks: int
    perfect_clear: bool
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class PilotPolicySummary:
    """Aggregate and paired statistics for one policy."""

    policy: str
    simulations: int | None
    games: int
    mean_net: Decimal
    net_per_hour: Decimal
    ci_low: Decimal
    ci_high: Decimal
    bomb_rate: float
    cash_out_rate: float
    perfect_clear_rate: float
    mean_clicks: float
    mean_seconds: float
    paired_mean_difference: Decimal
    paired_ci_low: Decimal
    paired_ci_high: Decimal
    improved_boards: int
    promising: bool


@dataclass(frozen=True, slots=True)
class PomcpPilotResult:
    """Complete paired pilot output."""

    config: PomcpPilotConfig
    bet: Decimal
    mine_prior: tuple[float, float]
    rounds: tuple[PilotRound, ...]
    policies: tuple[PilotPolicySummary, ...]


@dataclass(frozen=True, slots=True)
class _BoardTask:
    board_index: int
    seed: int
    generator_config: GeneratorConfig
    reward_config: RewardPayoutConfig
    bet: Decimal
    config: PomcpPilotConfig


@dataclass(frozen=True, slots=True)
class _BoardResult:
    board_index: int
    rounds: tuple[PilotRound, ...]


def _policy_seed(board_seed: int, policy_index: int) -> int:
    return board_seed + policy_index * _POLICY_SEED_STRIDE


def _baseline_strategy(
    first_click: CellCoord,
    mine_prior: tuple[float, float],
    config: PomcpPilotConfig,
    seed: int,
) -> Strategy:
    sampler = H6MCMCSampler(
        sample_count=config.mcmc_samples,
        burn_in=config.mcmc_burn_in,
        mine_prior=mine_prior,
        seed=seed,
    )
    return Strategy(
        first_click=FixedFirstClick(first_click),
        continuation=H6AwareGreedy(sampler=sampler),
        cash_out=H6EVCashOut(sampler=sampler),
        mine_prior=mine_prior,
    )


def _pomcp_strategy(
    first_click: CellCoord,
    mine_prior: tuple[float, float],
    config: PomcpPilotConfig,
    seed: int,
    simulations: int,
) -> Strategy:
    sampler = H6MCMCSampler(
        sample_count=config.pomcp_worlds,
        burn_in=config.mcmc_burn_in,
        mine_prior=mine_prior,
        seed=seed,
    )
    rollout_continuation = None
    rollout_cash_out = None
    if config.rollout == "h6_aware":
        rollout_sampler = H6MCMCSampler(
            sample_count=config.rollout_h6_samples,
            burn_in=config.rollout_h6_burn_in,
            mine_prior=mine_prior,
            seed=seed + 1,
        )
        rollout_continuation = H6AwareGreedy(sampler=rollout_sampler)
        rollout_cash_out = H6EVCashOut(sampler=rollout_sampler)
    policy = POMCPPolicy(
        worlds=config.pomcp_worlds,
        simulations=simulations,
        max_depth=config.pomcp_max_depth,
        max_rollout_steps=config.pomcp_max_rollout_steps,
        max_actions=config.pomcp_max_actions,
        exploration=config.exploration,
        mine_prior=mine_prior,
        seed=seed,
        sampler=sampler,
        rollout_continuation=rollout_continuation or BayesianGreedy(),
        rollout_cash_out=rollout_cash_out or EVGreedyCashOut(),
    )
    return Strategy(
        first_click=FixedFirstClick(first_click),
        continuation=policy,
        cash_out=policy,
        mine_prior=mine_prior,
    )


def _play_generated(  # noqa: PLR0913, PLR0917 - explicit replay settings
    generated: GeneratedRound,
    strategy: Strategy,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    generator_config: GeneratorConfig,
    rng: random.Random,
    *,
    board_index: int,
    label: str,
    simulations: int | None,
) -> PilotRound:
    state = RoundState(
        generated,
        reward_config,
        bet,
        generator_config.first_click_mode,
    )
    started = perf_counter()
    for _ in range(CELL_COUNT):
        if state.is_over:
            break
        move = strategy.choose_move(state, rng)
        if isinstance(move, CashOut):
            state.cash_out()
        else:
            state.reveal(move.cell)
    if not state.is_over or state.end_reason is None:
        raise RuntimeError("pilot round did not terminate")
    return PilotRound(
        board_index=board_index,
        policy=label,
        simulations=simulations,
        net=state.net,
        end_reason=state.end_reason,
        opened_cells=state.opened_cells,
        clicks=state.clicks,
        perfect_clear=state.perfect_clear,
        elapsed_s=perf_counter() - started,
    )


def _run_board(task: _BoardTask) -> _BoardResult:
    first_click = task.config.first_click
    board_rng = random.Random(task.seed)
    generated = generate_round(
        task.generator_config,
        first_click,
        board_rng,
        diamond_probability=task.reward_config.diamond_probability,
    )
    play_state = board_rng.getstate()
    rounds: list[PilotRound] = []
    policy_specs: list[tuple[str, int | None]] = [(_H6_LABEL, None)]
    policy_specs.extend((f"pomcp_{budget}", budget) for budget in task.config.budgets)
    for policy_index, (label, simulations) in enumerate(policy_specs):
        seed = _policy_seed(task.seed, policy_index)
        if simulations is None:
            strategy = _baseline_strategy(
                first_click,
                task.generator_config.mine_prior,
                task.config,
                seed,
            )
        else:
            strategy = _pomcp_strategy(
                first_click,
                task.generator_config.mine_prior,
                task.config,
                seed,
                simulations,
            )
        policy_rng = random.Random()
        policy_rng.setstate(play_state)
        rounds.append(
            _play_generated(
                generated,
                strategy,
                task.reward_config,
                task.bet,
                task.generator_config,
                policy_rng,
                board_index=task.board_index,
                label=label,
                simulations=simulations,
            )
        )
    return _BoardResult(board_index=task.board_index, rounds=tuple(rounds))


def _bootstrap_ci(
    values: Sequence[float],
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    if len(values) < _MIN_SAMPLES_FOR_SPREAD:
        return (values[0], values[0])
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed % (2**64))
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _summarize_policy(  # noqa: PLR0913 - explicit summary inputs
    policy: str,
    simulations: int | None,
    rounds: Sequence[PilotRound],
    baseline_by_board: Mapping[int, Decimal],
    config: PomcpPilotConfig,
    *,
    seed: int,
) -> PilotPolicySummary:
    nets = [round_.net for round_ in rounds]
    mean_net = sum(nets, Decimal(0)) / Decimal(len(nets))
    net_per_hour = mean_net * Decimal(config.games_per_hour)
    low, high = _bootstrap_ci(
        [float(net) for net in nets],
        config.bootstrap_resamples,
        seed,
    )
    differences = [float(round_.net - baseline_by_board[round_.board_index]) for round_ in rounds]
    paired_mean = sum(differences) / len(differences)
    paired_low, paired_high = _bootstrap_ci(
        differences,
        config.bootstrap_resamples,
        seed + 1,
    )
    total = len(rounds)
    return PilotPolicySummary(
        policy=policy,
        simulations=simulations,
        games=total,
        mean_net=mean_net,
        net_per_hour=net_per_hour,
        ci_low=Decimal(str(low)),
        ci_high=Decimal(str(high)),
        bomb_rate=sum(round_.end_reason is EndReason.BOMB for round_ in rounds) / total,
        cash_out_rate=sum(round_.end_reason is EndReason.CASH_OUT for round_ in rounds) / total,
        perfect_clear_rate=sum(round_.perfect_clear for round_ in rounds) / total,
        mean_clicks=sum(round_.clicks for round_ in rounds) / total,
        mean_seconds=sum(round_.elapsed_s for round_ in rounds) / total,
        paired_mean_difference=Decimal(str(paired_mean)),
        paired_ci_low=Decimal(str(paired_low)),
        paired_ci_high=Decimal(str(paired_high)),
        improved_boards=sum(difference > 0.0 for difference in differences),
        promising=paired_mean >= _PROMISING_DELTA and paired_low > 0.0,
    )


def run_paired_pilot(
    generator_config: GeneratorConfig,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    config: PomcpPilotConfig,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> PomcpPilotResult:
    """Generate paired boards and evaluate H6-aware plus every POMCP budget.

    Args:
        generator_config: H6 generator and mine prior.
        reward_config: Fitted payout model.
        bet: Fixed bet.
        config: Boards, budgets, seeds, workers, and POMCP budgets.
        progress: Optional ``(completed_boards, total_boards)`` callback.

    Returns:
        Per-round outcomes and paired policy summaries.

    Raises:
        ValueError: If ``bet`` is not positive.
    """
    if bet <= 0:
        raise ValueError("bet must be positive")
    tasks = tuple(
        _BoardTask(
            board_index=index,
            seed=config.seed + index * _BOARD_SEED_STRIDE,
            generator_config=generator_config,
            reward_config=reward_config,
            bet=bet,
            config=config,
        )
        for index in range(config.boards)
    )
    results: list[_BoardResult] = []
    if config.workers == 1:
        for completed, task in enumerate(tasks, start=1):
            results.append(_run_board(task))
            if progress is not None:
                progress(completed, len(tasks))
    else:
        completed = 0
        context = multiprocessing.get_context("fork") if os.name == "posix" else None
        with ProcessPoolExecutor(max_workers=config.workers, mp_context=context) as executor:
            futures = {executor.submit(_run_board, task): task for task in tasks}
            for future in as_completed(futures):
                results.append(future.result())
                completed += 1
                if progress is not None:
                    progress(completed, len(tasks))

    results.sort(key=lambda result: result.board_index)
    rounds = tuple(round_ for result in results for round_ in result.rounds)
    baseline_rounds = tuple(round_ for round_ in rounds if round_.policy == _H6_LABEL)
    baseline_by_board = {round_.board_index: round_.net for round_ in baseline_rounds}
    policy_order = (_H6_LABEL, *(f"pomcp_{budget}" for budget in config.budgets))
    policies = tuple(
        _summarize_policy(
            label,
            None if label == _H6_LABEL else int(label.removeprefix("pomcp_")),
            tuple(round_ for round_ in rounds if round_.policy == label),
            baseline_by_board,
            config,
            seed=config.seed + index,
        )
        for index, label in enumerate(policy_order)
    )
    return PomcpPilotResult(
        config=config,
        bet=bet,
        mine_prior=generator_config.mine_prior,
        rounds=rounds,
        policies=policies,
    )


def result_to_dict(result: PomcpPilotResult) -> dict[str, object]:
    """Return a JSON-serializable pilot result."""
    return {
        "config": {
            "boards": result.config.boards,
            "budgets": list(result.config.budgets),
            "seed": result.config.seed,
            "workers": result.config.workers,
            "first_click": result.config.first_click.model_dump(),
            "mcmc_samples": result.config.mcmc_samples,
            "mcmc_burn_in": result.config.mcmc_burn_in,
            "pomcp_worlds": result.config.pomcp_worlds,
            "pomcp_max_depth": result.config.pomcp_max_depth,
            "pomcp_max_rollout_steps": result.config.pomcp_max_rollout_steps,
            "pomcp_max_actions": result.config.pomcp_max_actions,
            "rollout": result.config.rollout,
            "rollout_h6_samples": result.config.rollout_h6_samples,
            "rollout_h6_burn_in": result.config.rollout_h6_burn_in,
            "exploration": result.config.exploration,
            "games_per_hour": result.config.games_per_hour,
            "bootstrap_resamples": result.config.bootstrap_resamples,
        },
        "bet": str(result.bet),
        "mine_prior": list(result.mine_prior),
        "policies": [
            {
                "policy": policy.policy,
                "simulations": policy.simulations,
                "games": policy.games,
                "mean_net": str(policy.mean_net),
                "net_per_hour": str(policy.net_per_hour),
                "ci_low": str(policy.ci_low),
                "ci_high": str(policy.ci_high),
                "bomb_rate": policy.bomb_rate,
                "cash_out_rate": policy.cash_out_rate,
                "perfect_clear_rate": policy.perfect_clear_rate,
                "mean_clicks": policy.mean_clicks,
                "mean_seconds": policy.mean_seconds,
                "paired_mean_difference": str(policy.paired_mean_difference),
                "paired_ci_low": str(policy.paired_ci_low),
                "paired_ci_high": str(policy.paired_ci_high),
                "improved_boards": policy.improved_boards,
                "promising": policy.promising,
            }
            for policy in result.policies
        ],
        "rounds": [
            {
                "board": round_.board_index,
                "policy": round_.policy,
                "simulations": round_.simulations,
                "net": str(round_.net),
                "end_reason": round_.end_reason.value,
                "opened_cells": round_.opened_cells,
                "clicks": round_.clicks,
                "perfect_clear": round_.perfect_clear,
                "elapsed_s": round_.elapsed_s,
            }
            for round_ in result.rounds
        ],
    }


def result_to_markdown(result: PomcpPilotResult) -> str:
    """Render the paired pilot as deterministic Markdown."""
    lines = [
        "# POMCP paired pilot",
        "",
        f"- Boards: {result.config.boards}; bet: {result.bet}; "
        f"mine prior P(8)={result.mine_prior[0]:.4f}, P(9)={result.mine_prior[1]:.4f}.",
        f"- First click: {result.config.first_click.col},{result.config.first_click.row}; "
        f"H6-aware MCMC {result.config.mcmc_samples}/{result.config.mcmc_burn_in}; "
        f"POMCP worlds {result.config.pomcp_worlds}.",
        "",
        "| Policy | Mean net | 95% CI | Net/hour | Paired Δ vs H6 | Δ 95% CI | "
        "Improved | Bomb | Cash | Perfect | Mean s/round |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {policy.policy} | {policy.mean_net:,.2f} | "
        f"{policy.ci_low:,.2f} to {policy.ci_high:,.2f} | "
        f"{policy.net_per_hour:,.2f} | {policy.paired_mean_difference:,.2f} | "
        f"{policy.paired_ci_low:,.2f} to {policy.paired_ci_high:,.2f} | "
        f"{policy.improved_boards}/{policy.games} | {policy.bomb_rate:.3f} | "
        f"{policy.cash_out_rate:.3f} | {policy.perfect_clear_rate:.3f} | "
        f"{policy.mean_seconds:.3f} |"
        for policy in result.policies
    )
    lines.extend(
        [
            "",
            "A policy is marked promising only when the paired Δ is at least 1,000/game and its "
            "descriptive 95% CI is entirely above zero.",
            "",
        ]
    )
    return "\n".join(lines)


def default_workers() -> int:
    """Return the default worker count."""
    return os.cpu_count() or 1


__all__ = [
    "PilotPolicySummary",
    "PilotRound",
    "PomcpPilotConfig",
    "PomcpPilotResult",
    "default_workers",
    "result_to_dict",
    "result_to_markdown",
    "run_paired_pilot",
]
