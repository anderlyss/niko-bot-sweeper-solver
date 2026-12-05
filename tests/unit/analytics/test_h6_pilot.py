from __future__ import annotations

from decimal import Decimal

from niko_sweeper.analytics.h6_pilot import (
    H6PilotConfig,
    result_to_dict,
    result_to_markdown,
    run_h6_pilot,
)
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis, RewardPayoutConfig


def _generator() -> GeneratorConfig:
    return GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=(0.5, 0.5))


def _rewards() -> RewardPayoutConfig:
    return RewardPayoutConfig(
        bag_fixed=Decimal("10"),
        bag_bet_fraction=Decimal("0.02"),
        diamond_probability=0.1,
    )


def test_h6_pilot_supports_old_baseline_variant() -> None:
    config = H6PilotConfig(
        boards=1,
        variants=("old_h6_2", "h6_v2_2"),
        seed=9,
        workers=1,
        mcmc_burn_in=2,
        thinning=1,
        chains=1,
        bootstrap_resamples=10,
    )

    result = run_h6_pilot(_generator(), _rewards(), Decimal("100"), config)

    assert [policy.policy for policy in result.policies] == ["old_h6_2", "h6_v2_2"]
    assert len(result.rounds) == 2


def test_h6_pilot_replays_variants_on_the_same_boards() -> None:
    config = H6PilotConfig(
        boards=1,
        variants=("h6_v2_2", "ev_2"),
        seed=3,
        workers=1,
        mcmc_burn_in=2,
        thinning=1,
        chains=1,
        bootstrap_resamples=10,
    )

    result = run_h6_pilot(_generator(), _rewards(), Decimal("100"), config)

    assert [policy.policy for policy in result.policies] == ["h6_v2_2", "ev_2"]
    assert len(result.rounds) == 2
    assert {round_.board_index for round_ in result.rounds} == {0}
    assert result_to_dict(result)["config"]["boards"] == 1  # type: ignore[index]
    assert "H6 sampler pilot" in result_to_markdown(result)
