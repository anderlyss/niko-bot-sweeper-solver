"""Seeded round simulation and Monte Carlo aggregation."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal

import numpy as np

from niko_sweeper.domain.board import CELL_COUNT
from niko_sweeper.simulator.generator import generate_round
from niko_sweeper.simulator.state import RoundState
from niko_sweeper.simulator.strategy import CashOut, Strategy
from niko_sweeper.simulator.types import (
    EndReason,
    GeneratorConfig,
    RewardPayoutConfig,
    RoundResult,
    SimulationSummary,
)

_BOOTSTRAP_RESAMPLES = 1000
_MIN_SAMPLES_FOR_SPREAD = 2


def _effective_strategy(strategy: Strategy, prior: tuple[float, float]) -> Strategy:
    """Align the player's belief prior with the generator prior before a run."""
    if strategy.mine_prior == prior:
        return strategy
    return replace(strategy, mine_prior=prior)


def simulate_round(
    generator_config: GeneratorConfig,
    strategy: Strategy,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    rng: random.Random,
) -> RoundResult:
    """Simulate one complete round and return its outcome and money accounting."""
    effective = _effective_strategy(strategy, generator_config.mine_prior)
    first_click = effective.choose_first_click(rng)
    generated = generate_round(
        generator_config,
        first_click,
        rng,
        diamond_probability=reward_config.diamond_probability,
    )
    state = RoundState(
        generated,
        reward_config,
        bet,
        generator_config.first_click_mode,
    )

    for _ in range(CELL_COUNT):
        if state.is_over:
            break
        move = effective.choose_move(state, rng)
        if isinstance(move, CashOut):
            state.cash_out()
        else:
            state.reveal(move.cell)

    if not state.is_over or state.end_reason is None:
        raise RuntimeError("round did not terminate within the click limit")

    return RoundResult(
        end_reason=state.end_reason,
        opened_cells=state.opened_cells,
        accumulated=state.accumulated,
        payout=state.payout,
        net=state.net,
        perfect_clear=state.perfect_clear,
        mine_count=generated.mine_count,
        first_click=first_click,
        clicks=state.clicks,
    )


def _decimal_mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal(0)) / Decimal(len(values))


def _decimal_median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / Decimal(2)


def _standard_error(values: Sequence[Decimal], mean: Decimal) -> Decimal:
    count = len(values)
    if count < _MIN_SAMPLES_FOR_SPREAD:
        return Decimal(0)
    variance = sum((value - mean) ** 2 for value in values) / Decimal(count - 1)
    return (variance / Decimal(count)).sqrt()


def _bootstrap_ci(
    nets: Sequence[Decimal],
    mean_net: Decimal,
    seed: int,
) -> tuple[Decimal, Decimal]:
    """Return a seeded 95% percentile bootstrap interval for the mean net.

    The interval is widened to contain the point estimate when a tiny or degenerate sample
    produces a percentile interval that does not bracket its own mean.
    """
    count = len(nets)
    if count < _MIN_SAMPLES_FOR_SPREAD:
        return mean_net, mean_net

    values = np.array([float(net) for net in nets], dtype=np.float64)
    generator = np.random.default_rng(seed % (2**64))
    bootstrap_means = np.empty(_BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for index in range(_BOOTSTRAP_RESAMPLES):
        sample = generator.integers(0, count, size=count)
        bootstrap_means[index] = values[sample].mean()

    low = Decimal(str(float(np.percentile(bootstrap_means, 2.5))))
    high = Decimal(str(float(np.percentile(bootstrap_means, 97.5))))
    return min(low, mean_net), max(high, mean_net)


def run_monte_carlo(  # noqa: PLR0913, PLR0917 - explicit scenario parameters
    generator_config: GeneratorConfig,
    strategy: Strategy,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    games: int,
    seed: int,
) -> SimulationSummary:
    """Run ``games`` seeded rounds and aggregate end reasons, rates, and net statistics.

    Raises:
        ValueError: If ``games`` is less than one or the bet is invalid.
    """
    if games < 1:
        raise ValueError("games must be at least 1")

    rng = random.Random(seed)
    results: list[RoundResult] = [
        simulate_round(generator_config, strategy, reward_config, bet, rng) for _ in range(games)
    ]

    nets = [result.net for result in results]
    payouts = [result.payout for result in results]
    mean_net = _decimal_mean(nets)
    stderr = _standard_error(nets, mean_net)
    ci_low, ci_high = _bootstrap_ci(nets, mean_net, seed)

    counts: dict[EndReason, int] = dict.fromkeys(EndReason, 0)
    for result in results:
        counts[result.end_reason] += 1

    return SimulationSummary(
        games=games,
        seed=seed,
        generator_config=generator_config,
        reward_config=reward_config,
        bet=bet,
        strategy_name=strategy.name,
        mean_net=mean_net,
        median_net=_decimal_median(nets),
        stderr=stderr,
        ci_low=ci_low,
        ci_high=ci_high,
        mean_payout=_decimal_mean(payouts),
        mean_opened=sum(result.opened_cells for result in results) / games,
        bomb_rate=counts[EndReason.BOMB] / games,
        cash_out_rate=counts[EndReason.CASH_OUT] / games,
        perfect_clear_rate=counts[EndReason.PERFECT_CLEAR] / games,
        mean_clicks=sum(result.clicks for result in results) / games,
        end_reason_counts=counts,
    )
