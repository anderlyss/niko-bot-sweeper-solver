"""Full-information oracle upper bound for the H6 generator."""

from __future__ import annotations

from decimal import Decimal

from niko_sweeper.simulator.montecarlo import run_monte_carlo
from niko_sweeper.simulator.strategy import (
    CornerFirst,
    FullInfoSafe,
    NeverCashOut,
    Strategy,
)
from niko_sweeper.simulator.types import (
    GeneratorConfig,
    RewardPayoutConfig,
    SimulationSummary,
)

ORACLE_STRATEGY_NAME = "oracle_full_information"


def oracle_summary(
    generator_config: GeneratorConfig,
    reward_config: RewardPayoutConfig,
    bet: Decimal,
    games: int,
    seed: int,
) -> SimulationSummary:
    """Return the perfect-information perfect-clear upper bound.

    The oracle sees the true mine set, opens every safe hidden cell, and never cashes out, so
    every round ends in a perfect clear with zero bombs. This is an absolute upper bound under
    the configured generator and reward model, not an achievable policy.

    Raises:
        ValueError: If ``games`` is less than one or the bet is invalid.
    """
    strategy = Strategy(
        first_click=CornerFirst(),
        continuation=FullInfoSafe(),
        cash_out=NeverCashOut(),
        mine_prior=generator_config.mine_prior,
    )
    summary = run_monte_carlo(
        generator_config,
        strategy,
        reward_config,
        bet,
        games,
        seed,
    )
    return summary.model_copy(update={"strategy_name": ORACLE_STRATEGY_NAME})


__all__ = ["ORACLE_STRATEGY_NAME", "oracle_summary"]
