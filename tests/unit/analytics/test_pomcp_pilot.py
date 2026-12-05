from __future__ import annotations

from decimal import Decimal

from niko_sweeper.analytics.pomcp_pilot import (
    PomcpPilotConfig,
    result_to_dict,
    result_to_markdown,
    run_paired_pilot,
)
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis, RewardPayoutConfig


def _config() -> GeneratorConfig:
    return GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=(0.5, 0.5))


def _rewards() -> RewardPayoutConfig:
    return RewardPayoutConfig(
        bag_fixed=Decimal("10"),
        bag_bet_fraction=Decimal("0.02"),
        diamond_probability=0.1,
    )


def test_paired_pilot_replays_the_same_boards_for_each_policy() -> None:
    config = PomcpPilotConfig(
        boards=2,
        budgets=(2,),
        seed=3,
        workers=2,
        mcmc_samples=20,
        mcmc_burn_in=5,
        pomcp_worlds=2,
        pomcp_max_depth=3,
        pomcp_max_rollout_steps=3,
        bootstrap_resamples=50,
    )

    result = run_paired_pilot(_config(), _rewards(), Decimal("100"), config)

    assert len(result.policies) == 2
    assert result.policies[0].policy == "h6_aware"
    assert result.policies[1].policy == "pomcp_2"
    assert result.policies[0].paired_mean_difference == Decimal(0)
    assert {round_.board_index for round_ in result.rounds} == {0, 1}
    assert all(policy.games == 2 for policy in result.policies)
    assert result_to_dict(result)["config"]["boards"] == 2  # type: ignore[index]
    assert "POMCP paired pilot" in result_to_markdown(result)


def test_paired_pilot_supports_h6_aware_rollout() -> None:
    config = PomcpPilotConfig(
        boards=1,
        budgets=(2,),
        seed=7,
        workers=1,
        mcmc_samples=20,
        mcmc_burn_in=5,
        pomcp_worlds=2,
        pomcp_max_depth=3,
        pomcp_max_rollout_steps=3,
        pomcp_max_actions=1,
        rollout="h6_aware",
        rollout_h6_samples=2,
        rollout_h6_burn_in=1,
        bootstrap_resamples=10,
    )

    result = run_paired_pilot(_config(), _rewards(), Decimal("100"), config)

    assert [policy.policy for policy in result.policies] == ["h6_aware", "pomcp_2"]
    assert len(result.rounds) == 2


def test_paired_pilot_is_deterministic_for_a_fixed_seed() -> None:
    config = PomcpPilotConfig(
        boards=1,
        budgets=(2,),
        seed=5,
        workers=1,
        mcmc_samples=20,
        mcmc_burn_in=5,
        pomcp_worlds=2,
        pomcp_max_depth=3,
        pomcp_max_rollout_steps=3,
        bootstrap_resamples=10,
    )
    first = run_paired_pilot(_config(), _rewards(), Decimal("100"), config)
    second = run_paired_pilot(_config(), _rewards(), Decimal("100"), config)

    assert [round_.net for round_ in first.rounds] == [round_.net for round_ in second.rounds]
    assert [round_.policy for round_ in first.rounds] == [round_.policy for round_ in second.rounds]
