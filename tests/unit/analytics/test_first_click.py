from __future__ import annotations

from decimal import Decimal

from niko_sweeper.analytics.first_click import (
    FirstClickTournamentConfig,
    first_click_orbits,
    result_to_dict,
    result_to_markdown,
    run_first_click_tournament,
)
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis, RewardPayoutConfig


def _generator() -> GeneratorConfig:
    return GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=(0.5, 0.5))


def _rewards() -> RewardPayoutConfig:
    return RewardPayoutConfig(
        bag_fixed=Decimal("10"),
        bag_bet_fraction=Decimal("0.02"),
        diamond_multiplier=Decimal("1.18"),
        diamond_probability=0.1,
    )


def test_first_click_orbits_partition_the_board_by_symmetry() -> None:
    orbits = first_click_orbits()

    assert len(orbits) == 8
    assert sum(len(orbit.cells) for orbit in orbits) == 28
    assert len({cell for orbit in orbits for cell in orbit.cells}) == 28
    assert all(orbit.representative in orbit.cells for orbit in orbits)
    assert {
        kind: sum(len(orbit.cells) for orbit in orbits if orbit.kind == kind)
        for kind in (
            "corner",
            "edge",
            "interior",
        )
    } == {"corner": 4, "edge": 14, "interior": 10}


def test_first_click_orbits_are_stable_and_row_major() -> None:
    first = first_click_orbits()
    second = first_click_orbits()

    assert first == second
    assert [orbit.representative.index for orbit in first] == sorted(
        orbit.representative.index for orbit in first
    )
    assert first[0].name == "(0,0)"
    assert first[0].kind == "corner"


def test_tournament_runs_with_parallel_shards_and_serializes() -> None:
    config = FirstClickTournamentConfig(
        games_per_orbit=1,
        seed=7,
        workers=2,
        shards=2,
        bootstrap_resamples=10,
    )

    result = run_first_click_tournament(
        _generator(),
        _rewards(),
        Decimal("100"),
        config,
    )

    assert len(result.orbits) == 8
    assert sum(orbit.games for orbit in result.orbits) == 8
    assert {result_class.kind for result_class in result.classes} == {
        "corner",
        "edge",
        "interior",
    }
    assert {comparison.kind for comparison in result.comparisons} == {"edge", "interior"}
    payload = result_to_dict(result)
    assert payload["bet"] == "100"
    assert len(payload["orbits"]) == 8  # type: ignore[arg-type]
    assert "First-click tournament" in result_to_markdown(result)
