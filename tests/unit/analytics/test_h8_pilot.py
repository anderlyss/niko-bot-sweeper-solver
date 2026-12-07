from __future__ import annotations

from decimal import Decimal

import pytest

from niko_sweeper.analytics.h8_pilot import (
    H8PilotConfig,
    result_to_dict,
    result_to_markdown,
    run_h8_pilot,
)
from niko_sweeper.analytics.new_era import NEW_ERA_ALL8_REWARD_CONFIG
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis


def _generator() -> GeneratorConfig:
    return GeneratorConfig(
        hypothesis=GeneratorHypothesis.H8,
        mine_prior=(1.0, 0.0),
        soft_mine_edge_lambda=0.48,
    )


def test_h8_pilot_replays_variants_on_the_same_boards() -> None:
    config = H8PilotConfig(
        boards=2,
        variants=("h8_aware_2", "h8_ev_2"),
        seed=3,
        workers=1,
        mcmc_burn_in=2,
        thinning=1,
        chains=1,
        bootstrap_resamples=10,
    )

    result = run_h8_pilot(
        _generator(),
        NEW_ERA_ALL8_REWARD_CONFIG,
        Decimal("100"),
        config,
    )

    assert [policy.policy for policy in result.policies] == ["h8_aware_2", "h8_ev_2"]
    assert [policy.particles for policy in result.policies] == [2, 2]
    assert len(result.rounds) == 4
    assert {round_.board_index for round_ in result.rounds} == {0, 1}
    assert result.elapsed_s >= 0.0

    payload = result_to_dict(result)
    assert payload["generator_hypothesis"] == "H8"  # type: ignore[index]
    assert payload["config"]["boards"] == 2  # type: ignore[index]
    assert payload["config"]["soft_mine_edge_lambda"] == 0.48  # type: ignore[index]
    assert payload["policies"][0]["particles"] == 2  # type: ignore[index]
    assert "H8-aware strategy benchmark" in result_to_markdown(result)


def test_h8_pilot_rejects_a_non_h8_generator() -> None:
    config = H8PilotConfig(
        boards=1,
        variants=("h8_aware_1",),
        workers=1,
        mcmc_burn_in=1,
        thinning=1,
        chains=1,
        bootstrap_resamples=5,
    )
    generator = GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=(1.0, 0.0))

    with pytest.raises(ValueError, match="H8"):
        run_h8_pilot(generator, NEW_ERA_ALL8_REWARD_CONFIG, Decimal("100"), config)


def test_h8_pilot_rejects_mismatched_edge_lambda() -> None:
    config = H8PilotConfig(
        boards=1,
        variants=("h8_aware_1",),
        workers=1,
        mcmc_burn_in=1,
        thinning=1,
        chains=1,
        bootstrap_resamples=5,
        soft_mine_edge_lambda=0.2,
    )

    with pytest.raises(ValueError, match="lambda"):
        run_h8_pilot(_generator(), NEW_ERA_ALL8_REWARD_CONFIG, Decimal("100"), config)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"boards": 0}, "boards"),
        ({"variants": ()}, "variants"),
        ({"variants": ("nope",)}, "unsupported variant"),
        ({"variants": ("h8_aware_2", "h8_aware_2")}, "unique"),
        ({"workers": 0}, "workers"),
        ({"mcmc_burn_in": -1}, "sampler"),
        ({"thinning": 0}, "sampler"),
        ({"chains": 0}, "sampler"),
        ({"games_per_hour": 0}, "games_per_hour"),
        ({"bootstrap_resamples": 0}, "bootstrap_resamples"),
        ({"soft_mine_edge_lambda": -0.1}, "soft_mine_edge_lambda"),
    ],
)
def test_invalid_h8_pilot_configuration_is_rejected(
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        H8PilotConfig(**kwargs)  # type: ignore[arg-type]
