import random
from decimal import Decimal

from niko_sweeper.domain.board import CellCoord
from niko_sweeper.simulator import (
    BayesianGreedy,
    CornerFirst,
    EndReason,
    EVGreedyCashOut,
    FirstClickMode,
    FullInfoSafe,
    GeneratorConfig,
    GeneratorHypothesis,
    RewardPayoutConfig,
    RoundState,
    Strategy,
    generate_round,
    oracle_summary,
    run_monte_carlo,
)

BET = Decimal("100")
REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("10"),
    bag_bet_fraction=Decimal("0.02"),
    diamond_multiplier=Decimal("1.18"),
    diamond_probability=0.1,
    perfect_clear_bonus_bet_fraction=Decimal("0.5"),
)


def _config() -> GeneratorConfig:
    return GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=(0.5, 0.5))


def test_oracle_always_perfectly_clears_without_bombs() -> None:
    summary = oracle_summary(_config(), REWARDS, BET, games=25, seed=3)

    assert summary.strategy_name == "oracle_full_information"
    assert summary.games == 25
    assert summary.perfect_clear_rate == 1.0
    assert summary.bomb_rate == 0.0
    assert summary.cash_out_rate == 0.0
    assert summary.end_reason_counts[EndReason.PERFECT_CLEAR] == 25
    assert summary.end_reason_counts[EndReason.BOMB] == 0
    assert summary.mean_opened > 0.0
    assert summary.mean_net > Decimal(0)


def test_full_info_oracle_upper_bounds_blind_greedy() -> None:
    config = _config()
    oracle = oracle_summary(config, REWARDS, BET, games=20, seed=5)
    baseline = run_monte_carlo(
        config,
        Strategy(
            first_click=CornerFirst(),
            continuation=BayesianGreedy(),
            cash_out=EVGreedyCashOut(),
            mine_prior=config.mine_prior,
        ),
        REWARDS,
        BET,
        games=20,
        seed=5,
    )

    assert oracle.mean_net >= baseline.mean_net


def test_full_info_safe_only_picks_safe_hidden_cells() -> None:
    generated = generate_round(
        _config(),
        CellCoord(col=0, row=0),
        random.Random(1),
        diamond_probability=0.0,
    )
    state = RoundState(generated, REWARDS, BET, FirstClickMode.CLEAR_SET)
    policy = FullInfoSafe()

    while not state.is_over:
        target = policy.choose(state, _config().mine_prior, random.Random(0))
        assert target in state.hidden_cells
        assert target not in generated.mines
        state.reveal(target)

    assert state.perfect_clear
    assert state.end_reason is EndReason.PERFECT_CLEAR
