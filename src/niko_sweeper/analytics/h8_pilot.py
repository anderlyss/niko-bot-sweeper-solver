"""Paired H8-aware strategy benchmark, originally for the 2026-12-07 all-8 era.

Every board is generated once with the H8 generator and replayed by every configured policy on
the same board. The variant dimension is the policy family (H8-aware greedy/cash-out or H8 EV
action) and the particle budget. This is a research benchmark, not a live policy switch.

The default config and the ``niko h8-pilot`` command keep the historical all-8 settings. The
mixed 8/9 first-click tournament reuses :func:`run_h8_pilot` with an explicit mixed prior,
``lambda_edges=0.05``, and the mixed payout.

The H8-aware policies reuse :class:`~niko_sweeper.simulator.strategy.H6AwareGreedy`,
:class:`~niko_sweeper.simulator.strategy.H6EVCashOut`, and
:class:`~niko_sweeper.simulator.strategy.H6EVAction`; only their injected belief sampler changes.
The legacy H6 sampler and policies are untouched.
"""

from __future__ import annotations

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
from niko_sweeper.simulator.belief import H8MCMCSampler
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.state import RoundState
from niko_sweeper.simulator.strategy import (
    CashOut,
    FixedFirstClick,
    H6AwareGreedy,
    H6EVAction,
    H6EVCashOut,
    Strategy,
)
from niko_sweeper.simulator.types import (
    EndReason,
    GeneratedRound,
    GeneratorConfig,
    RewardPayoutConfig,
)

_DEFAULT_VARIANTS = ("h8_aware_200", "h8_aware_1000", "h8_ev_200", "h8_ev_1000")
_BOARD_SEED_STRIDE = 1_000_003
_POLICY_SEED_STRIDE = 10_007
_MIN_SAMPLES_FOR_SPREAD = 2
_EDGE_LAMBDA = 0.48


@dataclass(frozen=True, slots=True)
class H8PilotConfig:
    """Settings for the paired H8-aware strategy benchmark.

    The defaults reproduce the historical all-8 benchmark (``lambda_edges=0.48``). Mixed-era
    callers pass the mixed prior and lambda explicitly.
    """

    boards: int = 2_000
    variants: tuple[str, ...] = _DEFAULT_VARIANTS
    seed: int = 20_261_207
    workers: int = 16
    first_click: CellCoord = field(default_factory=lambda: CellCoord(col=3, row=3))
    mcmc_burn_in: int = 500
    thinning: int = 5
    chains: int = 4
    games_per_hour: int = 20
    bootstrap_resamples: int = 2_000
    soft_mine_edge_lambda: float = _EDGE_LAMBDA

    def __post_init__(self) -> None:
        if self.boards < 1:
            raise ValueError("boards must be at least 1")
        if not self.variants:
            raise ValueError("variants must not be empty")
        for label in self.variants:
            _parse_variant(label)
        if len(set(self.variants)) != len(self.variants):
            raise ValueError("variants must be unique")
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        if self.mcmc_burn_in < 0 or self.thinning < 1 or self.chains < 1:
            raise ValueError("sampler settings are invalid")
        if self.games_per_hour < 1:
            raise ValueError("games_per_hour must be at least 1")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be at least 1")
        if self.soft_mine_edge_lambda < 0.0:
            raise ValueError("soft_mine_edge_lambda must be non-negative")


@dataclass(frozen=True, slots=True)
class H8PilotRound:
    """One policy replay of one generated board."""

    board_index: int
    policy: str
    net: Decimal
    end_reason: EndReason
    opened_cells: int
    clicks: int
    perfect_clear: bool
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class H8PilotSummary:
    """Aggregate and paired statistics for one variant."""

    policy: str
    particles: int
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


@dataclass(frozen=True, slots=True)
class H8PilotResult:
    """Complete paired benchmark output, including every assumption and seed."""

    config: H8PilotConfig
    bet: Decimal
    mine_prior: tuple[float, float]
    generator_config: GeneratorConfig
    reward_config: RewardPayoutConfig
    rounds: tuple[H8PilotRound, ...]
    policies: tuple[H8PilotSummary, ...]
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class _Task:
    board_index: int
    seed: int
    generator: GeneratorConfig
    reward: RewardPayoutConfig
    bet: Decimal
    config: H8PilotConfig


@dataclass(frozen=True, slots=True)
class _BoardResult:
    board_index: int
    rounds: tuple[H8PilotRound, ...]


def _parse_variant(label: str) -> tuple[str, int]:
    """Split a variant label into its policy family and particle count."""
    if label.startswith("h8_aware_"):
        kind, raw = "aware", label.removeprefix("h8_aware_")
    elif label.startswith("h8_ev_"):
        kind, raw = "ev", label.removeprefix("h8_ev_")
    elif label.startswith("ev_"):
        kind, raw = "ev", label.removeprefix("ev_")
    else:
        raise ValueError(f"unsupported variant {label!r}")
    try:
        samples = int(raw)
    except ValueError as exc:
        raise ValueError(f"variant {label!r} needs an integer particle count") from exc
    if samples < 1:
        raise ValueError("variant particle count must be positive")
    return kind, samples


def _strategy(
    label: str,
    prior: tuple[float, float],
    config: H8PilotConfig,
    seed: int,
) -> Strategy:
    kind, samples = _parse_variant(label)
    sampler = H8MCMCSampler(
        sample_count=samples,
        burn_in=config.mcmc_burn_in,
        thinning=config.thinning,
        chains=config.chains,
        soft_mine_edge_lambda=config.soft_mine_edge_lambda,
        seed=seed,
    )
    if kind == "aware":
        return Strategy(
            first_click=FixedFirstClick(config.first_click),
            continuation=H6AwareGreedy(sampler=sampler),
            cash_out=H6EVCashOut(sampler=sampler),
            mine_prior=prior,
        )
    policy = H6EVAction(sampler=sampler, seed=seed)
    return Strategy(
        first_click=FixedFirstClick(config.first_click),
        continuation=policy,
        cash_out=policy,
        mine_prior=prior,
    )


def _play(  # noqa: PLR0913, PLR0917 - explicit replay settings
    generated: GeneratedRound,
    strategy: Strategy,
    reward: RewardPayoutConfig,
    bet: Decimal,
    generator: GeneratorConfig,
    rng: random.Random,
    *,
    board_index: int,
    policy: str,
) -> H8PilotRound:
    state = RoundState(generated, reward, bet, generator.first_click_mode)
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
        raise RuntimeError("H8 pilot round did not terminate")
    return H8PilotRound(
        board_index=board_index,
        policy=policy,
        net=state.net,
        end_reason=state.end_reason,
        opened_cells=state.opened_cells,
        clicks=state.clicks,
        perfect_clear=state.perfect_clear,
        elapsed_s=perf_counter() - started,
    )


def _run_board(task: _Task) -> _BoardResult:
    board_rng = random.Random(task.seed)
    generated = generate_round(
        task.generator,
        task.config.first_click,
        board_rng,
        diamond_probability=task.reward.diamond_probability,
    )
    play_state = board_rng.getstate()
    rounds: list[H8PilotRound] = []
    for policy_index, label in enumerate(task.config.variants):
        seed = task.seed + policy_index * _POLICY_SEED_STRIDE
        rng = random.Random()
        rng.setstate(play_state)
        rounds.append(
            _play(
                generated,
                _strategy(label, task.generator.mine_prior, task.config, seed),
                task.reward,
                task.bet,
                task.generator,
                rng,
                board_index=task.board_index,
                policy=label,
            )
        )
    return _BoardResult(board_index=task.board_index, rounds=tuple(rounds))


def _bootstrap_ci(values: Sequence[float], resamples: int, seed: int) -> tuple[float, float]:
    if len(values) < _MIN_SAMPLES_FOR_SPREAD:
        return (values[0], values[0]) if values else (0.0, 0.0)
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed % (2**64))
    means = array[generator.integers(0, len(array), size=(resamples, len(array)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _summarize(
    label: str,
    rounds: Sequence[H8PilotRound],
    baseline_by_board: Mapping[int, Decimal],
    config: H8PilotConfig,
    seed: int,
) -> H8PilotSummary:
    nets = [round_.net for round_ in rounds]
    mean = sum(nets, Decimal(0)) / Decimal(len(nets))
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
    _, particles = _parse_variant(label)
    return H8PilotSummary(
        policy=label,
        particles=particles,
        games=total,
        mean_net=mean,
        net_per_hour=mean * Decimal(config.games_per_hour),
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
    )


def run_h8_pilot(
    generator_config: GeneratorConfig,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    config: H8PilotConfig,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> H8PilotResult:
    """Generate paired H8 boards and compare the configured H8-aware variants.

    Args:
        generator_config: H8 generator configuration, including the mine prior and edge lambda.
        reward_config: Fitted all-8 payout model.
        bet: Fixed bet for every round.
        config: Boards, seed, particles, MCMC settings, and worker count.
        progress: Optional callback ``(completed_boards, total_boards)``.

    Returns:
        Per-round results and paired summaries. The first variant is the paired baseline.

    Raises:
        ValueError: If the bet is non-positive or the generator is not H8.
    """
    if bet <= 0:
        raise ValueError("bet must be positive")
    if generator_config.hypothesis.value != "H8":
        raise ValueError("run_h8_pilot requires the H8 generator hypothesis")
    if config.soft_mine_edge_lambda != generator_config.soft_mine_edge_lambda:
        raise ValueError("config and generator soft_mine_edge_lambda must match")

    tasks = tuple(
        _Task(
            board_index=index,
            seed=config.seed + index * _BOARD_SEED_STRIDE,
            generator=generator_config,
            reward=reward_config,
            bet=bet,
            config=config,
        )
        for index in range(config.boards)
    )
    started = perf_counter()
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
    elapsed_s = perf_counter() - started

    results.sort(key=lambda item: item.board_index)
    rounds = tuple(round_ for result in results for round_ in result.rounds)
    baseline_label = config.variants[0]
    baseline_by_board = {
        round_.board_index: round_.net for round_ in rounds if round_.policy == baseline_label
    }
    policies = tuple(
        _summarize(
            label,
            tuple(round_ for round_ in rounds if round_.policy == label),
            baseline_by_board,
            config,
            config.seed + index,
        )
        for index, label in enumerate(config.variants)
    )
    return H8PilotResult(
        config=config,
        bet=bet,
        mine_prior=generator_config.mine_prior,
        generator_config=generator_config,
        reward_config=reward_config,
        rounds=rounds,
        policies=policies,
        elapsed_s=elapsed_s,
    )


def result_to_dict(result: H8PilotResult) -> dict[str, object]:
    """Return a JSON-serializable H8 pilot result with decimal strings."""
    return {
        "config": {
            "boards": result.config.boards,
            "variants": list(result.config.variants),
            "seed": result.config.seed,
            "workers": result.config.workers,
            "first_click": result.config.first_click.model_dump(),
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
        "elapsed_s": result.elapsed_s,
        "policies": [
            {
                "policy": policy.policy,
                "particles": policy.particles,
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
            }
            for policy in result.policies
        ],
        "rounds": [
            {
                "board": round_.board_index,
                "policy": round_.policy,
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


def result_to_markdown(result: H8PilotResult) -> str:
    """Render the H8 benchmark as deterministic Markdown."""
    lines = [
        "# H8-aware strategy benchmark (all-8 era)",
        "",
        f"- Boards: {result.config.boards}; bet: {result.bet}; "
        f"mine prior P(8)={result.mine_prior[0]:.4f}, P(9)={result.mine_prior[1]:.4f}.",
        f"- First click: {result.config.first_click.col},{result.config.first_click.row}; "
        f"generator {result.generator_config.hypothesis.value} "
        f"lambda_edges={result.config.soft_mine_edge_lambda}.",
        f"- Sampler: burn-in {result.config.mcmc_burn_in}; thinning {result.config.thinning}; "
        f"chains {result.config.chains}; {result.config.games_per_hour} games/hour.",
        f"- Runtime: {result.elapsed_s:.1f} s across {result.config.workers} workers.",
        "- Policies reuse the H6AwareGreedy/H6EVCashOut/H6EVAction classes with the H8 sampler.",
        "",
        "| Policy | Particles | Mean net | 95% CI | Net/hour | Paired Δ¹ | Δ 95% CI | "
        "Improved | Bomb | Cash | Perfect | s/round |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    baseline = result.config.variants[0]
    lines.extend(
        f"| {policy.policy} | {policy.particles} | {policy.mean_net:,.2f} | "
        f"{policy.ci_low:,.2f} to {policy.ci_high:,.2f} | {policy.net_per_hour:,.2f} | "
        f"{policy.paired_mean_difference:,.2f} | "
        f"{policy.paired_ci_low:,.2f} to {policy.paired_ci_high:,.2f} | "
        f"{policy.improved_boards}/{policy.games} | {policy.bomb_rate:.3f} | "
        f"{policy.cash_out_rate:.3f} | {policy.perfect_clear_rate:.3f} | "
        f"{policy.mean_seconds:.3f} |"
        for policy in result.policies
    )
    lines.extend(["", f"¹ Paired against `{baseline}`.", ""])
    return "\n".join(lines)


def default_workers() -> int:
    """Return the default worker count."""
    return os.cpu_count() or 1


__all__ = [
    "H8PilotConfig",
    "H8PilotResult",
    "H8PilotRound",
    "H8PilotSummary",
    "default_workers",
    "result_to_dict",
    "result_to_markdown",
    "run_h8_pilot",
]
