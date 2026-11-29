import random
from decimal import Decimal
from itertools import pairwise
from time import perf_counter

import pytest

from niko_sweeper.domain.board import CellCoord
from niko_sweeper.simulator import (
    BayesianGreedy,
    CashOutAt,
    CornerFirst,
    EndReason,
    FirstClickMode,
    FixedFirstClick,
    GeneratorConfig,
    NeverCashOut,
    RewardPayoutConfig,
    Strategy,
    evaluate_first_clicks,
    run_monte_carlo,
    simulate_round,
)

BET = Decimal("100")
GENERATOR = GeneratorConfig()
REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("5"),
    bag_bet_fraction=Decimal("0.05"),
    diamond_multiplier=Decimal("1.18"),
    diamond_probability=0.1,
    perfect_clear_bonus_fixed=Decimal("10"),
    perfect_clear_bonus_bet_fraction=Decimal("0.5"),
)


def _strategy() -> Strategy:
    return Strategy(
        first_click=CornerFirst(),
        continuation=BayesianGreedy(),
        cash_out=NeverCashOut(),
    )


def test_same_seed_gives_identical_summary() -> None:
    first = run_monte_carlo(GENERATOR, _strategy(), REWARDS, BET, games=20, seed=123)
    second = run_monte_carlo(GENERATOR, _strategy(), REWARDS, BET, games=20, seed=123)

    assert first == second
    assert first.seed == 123
    assert first.games == 20
    assert sum(first.end_reason_counts.values()) == 20
    assert set(first.end_reason_counts) == set(EndReason)


def test_different_seed_gives_valid_summary() -> None:
    first = run_monte_carlo(GENERATOR, _strategy(), REWARDS, BET, games=40, seed=1)
    second = run_monte_carlo(GENERATOR, _strategy(), REWARDS, BET, games=40, seed=2)

    for summary in (first, second):
        assert summary.games == 40
        assert 0.0 <= summary.bomb_rate <= 1.0
        assert 0.0 <= summary.cash_out_rate <= 1.0
        assert 0.0 <= summary.perfect_clear_rate <= 1.0
        assert 0.0 <= summary.mean_opened <= 28.0
        assert summary.mean_clicks >= 1.0
        assert sum(summary.end_reason_counts.values()) == summary.games
        assert summary.ci_low <= summary.mean_net <= summary.ci_high
        assert summary.strategy_name == _strategy().name


def test_games_must_be_positive() -> None:
    with pytest.raises(ValueError):
        run_monte_carlo(GENERATOR, _strategy(), REWARDS, BET, games=0, seed=0)


def test_simulate_round_honours_first_click_mode_without_flood() -> None:
    assert GENERATOR.first_click_mode is FirstClickMode.CLEAR_SET
    strategy = Strategy(
        first_click=FixedFirstClick(CellCoord(col=0, row=0)),
        continuation=BayesianGreedy(),
        cash_out=CashOutAt(1),
    )
    single_config = GENERATOR.model_copy(update={"first_click_mode": FirstClickMode.SINGLE})

    single = simulate_round(single_config, strategy, REWARDS, BET, random.Random(2026))
    clear_set = simulate_round(GENERATOR, strategy, REWARDS, BET, random.Random(2026))

    assert single.end_reason is EndReason.CASH_OUT
    assert clear_set.end_reason is EndReason.CASH_OUT
    assert single.opened_cells == 1
    assert clear_set.opened_cells == 3


def test_cash_out_policy_is_reachable() -> None:
    strategy = Strategy(
        first_click=CornerFirst(),
        continuation=BayesianGreedy(),
        cash_out=CashOutAt(1),
    )
    summary = run_monte_carlo(GENERATOR, strategy, REWARDS, BET, games=30, seed=5)

    assert summary.end_reason_counts[EndReason.CASH_OUT] > 0
    assert summary.strategy_name.endswith("cash_out_at_1")
    assert sum(summary.end_reason_counts.values()) == 30


@pytest.mark.slow
def test_evaluate_first_clicks_returns_all_coordinates() -> None:
    evaluations = evaluate_first_clicks(
        GENERATOR,
        BayesianGreedy(),
        NeverCashOut(),
        REWARDS,
        BET,
        games_per_click=2,
        seed=99,
    )

    assert len(evaluations) == 28
    assert len({coord for coord, _, _ in evaluations}) == 28
    assert all(coord.col in range(4) and coord.row in range(7) for coord, _, _ in evaluations)
    assert all(mean_net.is_finite() for _, mean_net, _ in evaluations)
    assert all(0.0 <= win_rate <= 1.0 for _, _, win_rate in evaluations)
    for current, following in pairwise(evaluations):
        assert current[1] >= following[1]


@pytest.mark.slow
def test_500_game_performance_smoke() -> None:
    started = perf_counter()
    summary = run_monte_carlo(GENERATOR, _strategy(), REWARDS, BET, games=500, seed=2026)
    elapsed = perf_counter() - started

    assert summary.games == 500
    assert sum(summary.end_reason_counts.values()) == 500
    assert elapsed < 30.0
    assert summary.mean_opened >= 3.0
    assert summary.ci_low <= summary.mean_net <= summary.ci_high
    assert summary.median_net.is_finite()
    assert summary.stderr >= 0
