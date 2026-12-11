import random
from decimal import Decimal
from uuid import uuid4

import pytest

from niko_sweeper.analytics.features import FeatureDataset, GameEndReason, GameFeatures
from niko_sweeper.analytics.profitability import (
    ProfitabilityConfig,
    RewardFeatureMode,
    compute_observed_profitability,
    fit_reward_config,
    kelly_bet,
    simulate_profitability,
)
from niko_sweeper.domain.board import CELL_COUNT
from niko_sweeper.domain.enums import GameOutcome
from niko_sweeper.domain.game import MAX_BET, MIN_BET
from niko_sweeper.simulator import (
    CornerFirst,
    GeneratorConfig,
    NeverCashOut,
    RandomSafe,
    RewardPayoutConfig,
    Strategy,
    run_monte_carlo,
)

KNOWN_REWARDS = RewardPayoutConfig(
    base_fixed=Decimal("0"),
    base_bet_fraction=Decimal("-0.2"),
    bag_fixed=Decimal("0"),
    bag_bet_fraction=Decimal("0.1"),
    diamond_multiplier=Decimal("1.18"),
    diamond_probability=0.1,
    perfect_clear_bonus_fixed=Decimal("0"),
    perfect_clear_bonus_bet_fraction=Decimal("0.3"),
    mine_count_9_bonus_fixed=Decimal("0"),
    mine_count_9_bonus_bet_fraction=Decimal("0.35"),
)

ALL8_REWARDS = RewardPayoutConfig(
    era="new",
    base_fixed=Decimal("0"),
    base_bet_fraction=Decimal("-0.08"),
    bag_fixed=Decimal("0"),
    bag_bet_fraction=Decimal("0.11"),
    diamond_multiplier=Decimal("2.5"),
    diamond_probability=0.2,
    perfect_clear_bonus_fixed=Decimal("0"),
    perfect_clear_bonus_bet_fraction=Decimal("0.4"),
    mine_count_9_bonus_fixed=Decimal("0"),
    mine_count_9_bonus_bet_fraction=Decimal("0"),
)


def make_win_features(  # noqa: PLR0913
    *,
    bet: Decimal,
    payout: Decimal,
    mine_count: int = 8,
    perfect_clear: bool = False,
    opened_safe: int,
    diamonds: int,
) -> GameFeatures:
    total_safe = CELL_COUNT - mine_count
    if perfect_clear:
        assert opened_safe == total_safe
    else:
        assert opened_safe < total_safe
    assert 0 <= diamonds <= opened_safe
    bags = opened_safe - diamonds
    return GameFeatures(
        game_id=uuid4(),
        bet=bet,
        payout=payout,
        net=payout - bet,
        outcome=GameOutcome.WIN,
        end_reason=(GameEndReason.PERFECT_CLEAR if perfect_clear else GameEndReason.CASH_OUT),
        perfect_clear=perfect_clear,
        mine_count=mine_count,
        opened_safe=opened_safe,
        post_loss_safe=0,
        bombs=0,
        bags=bags,
        diamonds=diamonds,
        payout_known=True,
    )


def make_bomb_features(*, payout: Decimal | None, payout_known: bool) -> GameFeatures:
    bet = Decimal("100")
    net = None if payout is None else payout - bet
    return GameFeatures(
        game_id=uuid4(),
        bet=bet,
        payout=payout,
        net=net,
        outcome=GameOutcome.LOSS,
        end_reason=GameEndReason.BOMB,
        perfect_clear=False,
        mine_count=8,
        opened_safe=4,
        post_loss_safe=0,
        bombs=8,
        bags=3,
        diamonds=1,
        payout_known=payout_known,
    )


def expected_payout(  # noqa: PLR0913 - test helper mirrors the reward config fields
    config: RewardPayoutConfig,
    *,
    bet: Decimal,
    mine_count: int,
    perfect_clear: bool,
    opened_safe: int,
    diamonds: int,
) -> Decimal:
    bags = opened_safe - diamonds
    payout = (
        config.base_value(bet)
        + config.mine_count_bonus(bet, mine_count)
        + bags * config.bag_value(bet)
        + diamonds * config.diamond_value(bet)
    )
    if perfect_clear:
        payout += config.perfect_clear_bonus(bet)
    return max(Decimal(0), payout)


def config_rows(count: int, config: RewardPayoutConfig, seed: int = 42) -> list[GameFeatures]:
    rng = random.Random(seed)
    rows: list[GameFeatures] = []
    for index in range(count):
        bet = Decimal(str(round(rng.uniform(100.0, 5000.0), 2)))
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(4, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        payout = expected_payout(
            config,
            bet=bet,
            mine_count=mine_count,
            perfect_clear=perfect_clear,
            opened_safe=opened_safe,
            diamonds=diamonds,
        )
        rows.append(
            make_win_features(
                bet=bet,
                payout=payout,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )
    return rows


def all8_rows(
    count: int,
    config: RewardPayoutConfig = ALL8_REWARDS,
    seed: int = 7,
) -> list[GameFeatures]:
    rng = random.Random(seed)
    rows: list[GameFeatures] = []
    total_safe = CELL_COUNT - 8
    for index in range(count):
        bet = Decimal(str(round(rng.uniform(100.0, 5000.0), 2)))
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(4, total_safe - 1)
        diamonds = sum(rng.random() < config.diamond_probability for _ in range(opened_safe))
        payout = expected_payout(
            config,
            bet=bet,
            mine_count=8,
            perfect_clear=perfect_clear,
            opened_safe=opened_safe,
            diamonds=diamonds,
        )
        rows.append(
            make_win_features(
                bet=bet,
                payout=payout,
                mine_count=8,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )
    return rows


def test_fit_reward_config_recovers_known_parameters() -> None:
    rows = config_rows(120, KNOWN_REWARDS)
    result = fit_reward_config(FeatureDataset(games=tuple(rows)))

    assert result.config is not None
    assert result.n_obs == len(rows)
    assert result.config.base_fixed == Decimal("0")
    assert float(result.config.base_bet_fraction) == pytest.approx(-0.2, abs=1e-9)
    assert result.config.bag_fixed == Decimal("0")
    assert float(result.config.bag_bet_fraction) == pytest.approx(0.1, abs=1e-9)
    assert result.config.diamond_multiplier == Decimal("1.18")
    assert result.config.perfect_clear_bonus_fixed == Decimal("0")
    assert float(result.config.perfect_clear_bonus_bet_fraction) == pytest.approx(0.3, abs=1e-9)
    assert result.config.mine_count_9_bonus_fixed == Decimal("0")
    assert float(result.config.mine_count_9_bonus_bet_fraction) == pytest.approx(0.35, abs=1e-9)
    assert result.feature_mode is RewardFeatureMode.LEGACY
    assert result.diamond_comparison is not None
    assert result.diamond_comparison.preferred == "constrained"
    assert result.r_squared is not None
    assert result.r_squared > 0.999
    assert result.rmse is not None
    assert result.rmse < 1e-6


def test_all8_dataset_is_singular_in_legacy_mode_but_fits_in_all8_mode() -> None:
    rows = all8_rows(80)

    legacy = fit_reward_config(FeatureDataset(games=tuple(rows)))
    assert legacy.config is None
    assert any("degenerate" in warning for warning in legacy.warnings)

    all8 = fit_reward_config(
        FeatureDataset(games=tuple(rows)),
        feature_mode=RewardFeatureMode.ALL8,
    )
    assert all8.config is not None
    assert all8.feature_mode is RewardFeatureMode.ALL8
    assert not any("degenerate" in warning for warning in all8.warnings)


def test_all8_fit_recovers_known_coefficients_and_constrained_diagnostic() -> None:
    rows = all8_rows(160)
    result = fit_reward_config(
        FeatureDataset(games=tuple(rows)),
        feature_mode=RewardFeatureMode.ALL8,
    )

    assert result.config is not None
    assert result.config.era == "new"
    assert float(result.config.base_bet_fraction) == pytest.approx(-0.08, abs=1e-9)
    assert float(result.config.bag_bet_fraction) == pytest.approx(0.11, abs=1e-9)
    assert float(result.config.diamond_multiplier) == pytest.approx(2.5, abs=1e-9)
    assert float(result.config.perfect_clear_bonus_bet_fraction) == pytest.approx(0.4, abs=1e-9)
    assert result.config.mine_count_9_bonus_fixed == Decimal("0")
    assert result.config.mine_count_9_bonus_bet_fraction == Decimal("0")
    assert result.r_squared is not None and result.r_squared > 0.999
    assert result.rmse is not None and result.rmse < 1e-6

    comparison = result.diamond_comparison
    assert comparison is not None
    assert comparison.constrained_multiplier == pytest.approx(1.18)
    assert comparison.unconstrained_multiplier == pytest.approx(2.5, abs=1e-9)
    assert comparison.preferred == "unconstrained"
    assert comparison.unconstrained_ratio_ci_low is not None
    assert comparison.unconstrained_ratio_ci_high is not None
    assert (
        comparison.unconstrained_ratio_ci_low
        <= comparison.unconstrained_multiplier
        <= comparison.unconstrained_ratio_ci_high
    )


def test_all8_config_preserves_decimal_money_and_zero_mine9_bonus() -> None:
    result = fit_reward_config(
        FeatureDataset(games=tuple(all8_rows(60))),
        feature_mode=RewardFeatureMode.ALL8,
    )

    assert result.config is not None
    config = result.config
    assert isinstance(config.base_bet_fraction, Decimal)
    assert isinstance(config.bag_bet_fraction, Decimal)
    assert isinstance(config.diamond_multiplier, Decimal)
    assert isinstance(config.perfect_clear_bonus_bet_fraction, Decimal)
    assert config.mine_count_bonus(Decimal("1000"), 8) == Decimal("0")
    assert config.mine_count_bonus(Decimal("1000"), 9) == Decimal("0")


def test_all8_fit_uses_supplied_unconditional_diamond_probability() -> None:
    result = fit_reward_config(
        FeatureDataset(games=tuple(all8_rows(60))),
        feature_mode=RewardFeatureMode.ALL8,
        diamond_probability=0.75,
    )

    assert result.config is not None
    assert result.config.diamond_probability == pytest.approx(0.75)
    assert result.diamond_probability_opened is not None
    assert result.diamond_probability_opened != pytest.approx(0.75)
    assert not any("opened-cell rate, which is biased" in warning for warning in result.warnings)


def test_all8_fit_without_override_warns_the_opened_rate_is_biased() -> None:
    result = fit_reward_config(
        FeatureDataset(games=tuple(all8_rows(60))),
        feature_mode=RewardFeatureMode.ALL8,
    )

    assert result.config is not None
    assert any("opened-cell rate, which is biased" in warning for warning in result.warnings)


def test_fit_reward_config_rejects_invalid_diamond_probability() -> None:
    with pytest.raises(ValueError, match="diamond_probability"):
        fit_reward_config(
            FeatureDataset(games=tuple(all8_rows(60))),
            feature_mode=RewardFeatureMode.ALL8,
            diamond_probability=1.1,
        )


def test_all8_fit_warns_when_diamond_multiplier_conflicts_with_legacy_prior() -> None:
    result = fit_reward_config(
        FeatureDataset(games=tuple(all8_rows(120))),
        feature_mode=RewardFeatureMode.ALL8,
    )

    assert result.config is not None
    assert float(result.config.diamond_multiplier) > 1.20
    assert any(
        "outside the legacy" in warning and "16.7%-20%" in warning for warning in result.warnings
    )


def test_mixed_fit_recovers_the_nine_mine_coefficient() -> None:
    rows = config_rows(200, KNOWN_REWARDS)
    result = fit_reward_config(
        FeatureDataset(games=tuple(rows)),
        feature_mode=RewardFeatureMode.MIXED,
    )

    assert result.config is not None
    assert result.feature_mode is RewardFeatureMode.MIXED
    assert result.config.era == "new"
    assert float(result.config.base_bet_fraction) == pytest.approx(-0.2, abs=1e-9)
    assert float(result.config.bag_bet_fraction) == pytest.approx(0.1, abs=1e-9)
    assert float(result.config.diamond_multiplier) == pytest.approx(1.18, abs=1e-9)
    assert float(result.config.perfect_clear_bonus_bet_fraction) == pytest.approx(0.3, abs=1e-9)
    assert float(result.config.mine_count_9_bonus_bet_fraction) == pytest.approx(0.35, abs=1e-9)
    assert result.mine_nine is not None
    assert result.mine_nine.supported is True
    assert result.mine_nine.ci_low is not None
    assert result.mine_nine.ci_high is not None
    assert result.mine_nine.ci_low <= result.mine_nine.coefficient <= result.mine_nine.ci_high
    assert result.mine_nine.ci_low > 0.0
    assert result.r_squared is not None and result.r_squared > 0.999


def test_mixed_fit_does_not_force_an_unsupported_nine_mine_bonus() -> None:
    no_mine9 = KNOWN_REWARDS.model_copy(update={"mine_count_9_bonus_bet_fraction": Decimal("0")})
    result = fit_reward_config(
        FeatureDataset(games=tuple(config_rows(200, no_mine9))),
        feature_mode=RewardFeatureMode.MIXED,
    )

    assert result.config is not None
    assert result.config.mine_count_9_bonus_fixed == Decimal("0")
    assert result.config.mine_count_9_bonus_bet_fraction == Decimal("0")
    assert result.mine_nine is not None
    assert result.mine_nine.supported is False
    assert abs(result.mine_nine.coefficient) < 1e-6
    assert any("not supported" in warning for warning in result.warnings)
    assert any("omits the nine-mine bonus" in warning for warning in result.warnings)


def test_mixed_fit_omits_an_unidentifiable_nine_mine_term() -> None:
    result = fit_reward_config(
        FeatureDataset(games=tuple(all8_rows(80))),
        feature_mode=RewardFeatureMode.MIXED,
    )

    assert result.config is not None
    assert result.config.mine_count_9_bonus_bet_fraction == Decimal("0")
    assert result.mine_nine is not None
    assert result.mine_nine.supported is False
    assert any("could not identify the nine-mine term" in warning for warning in result.warnings)


def test_mixed_fit_warns_when_the_diamond_multiplier_conflicts() -> None:
    result = fit_reward_config(
        FeatureDataset(games=tuple(all8_rows(120))),
        feature_mode=RewardFeatureMode.MIXED,
    )

    assert result.config is not None
    assert float(result.config.diamond_multiplier) > 1.20
    assert any(
        "outside the legacy" in warning and "mixed 8/9 data" in warning
        for warning in result.warnings
    )


def test_mixed_fit_preserves_decimal_money_and_diamond_diagnostic() -> None:
    result = fit_reward_config(
        FeatureDataset(games=tuple(config_rows(120, KNOWN_REWARDS))),
        feature_mode=RewardFeatureMode.MIXED,
    )

    assert result.config is not None
    config = result.config
    assert isinstance(config.base_bet_fraction, Decimal)
    assert isinstance(config.bag_bet_fraction, Decimal)
    assert isinstance(config.diamond_multiplier, Decimal)
    assert isinstance(config.perfect_clear_bonus_bet_fraction, Decimal)
    assert isinstance(config.mine_count_9_bonus_bet_fraction, Decimal)
    assert result.diamond_comparison is not None
    assert result.diamond_comparison.preferred == "unconstrained"


def test_fit_reward_config_estimates_diamond_probability() -> None:
    rng = random.Random(123)
    rows: list[GameFeatures] = []
    for index in range(220):
        bet = Decimal(str(round(rng.uniform(100.0, 5000.0), 2)))
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 4 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(6, total_safe - 1)
        diamonds = sum(rng.random() < 0.25 for _ in range(opened_safe))
        payout = expected_payout(
            KNOWN_REWARDS,
            bet=bet,
            mine_count=mine_count,
            perfect_clear=perfect_clear,
            opened_safe=opened_safe,
            diamonds=diamonds,
        )
        rows.append(
            make_win_features(
                bet=bet,
                payout=payout,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )

    result = fit_reward_config(FeatureDataset(games=tuple(rows)))
    observed_rate = sum(row.diamonds for row in rows) / sum(row.opened_safe for row in rows)

    assert result.config is not None
    assert float(result.config.diamond_probability) == pytest.approx(observed_rate, abs=1e-12)
    assert observed_rate == pytest.approx(0.25, abs=0.03)


def test_no_opened_safe_cells_warns_and_returns_no_config() -> None:
    rows = [
        make_win_features(
            bet=Decimal("100"),
            payout=Decimal("0"),
            opened_safe=0,
            diamonds=0,
        )
        for _ in range(6)
    ]
    result = fit_reward_config(FeatureDataset(games=tuple(rows)))

    assert result.config is None
    assert any("no opened safe cells" in warning for warning in result.warnings)
    assert any("degenerate" in warning for warning in result.warnings)


def test_insufficient_rows_returns_no_config() -> None:
    rows = config_rows(4, KNOWN_REWARDS)
    result = fit_reward_config(FeatureDataset(games=tuple(rows)))

    assert result.config is None
    assert result.n_obs == 4
    assert any("at least 5" in warning for warning in result.warnings)


def test_bomb_rows_are_excluded_and_counted_in_warnings() -> None:
    good = config_rows(12, KNOWN_REWARDS)
    bombs = [
        make_bomb_features(payout=Decimal("0"), payout_known=True),
        make_bomb_features(payout=None, payout_known=False),
    ]
    result = fit_reward_config(FeatureDataset(games=tuple(good + bombs)))

    assert result.config is not None
    assert result.n_obs == len(good)
    assert any("2 bomb" in warning for warning in result.warnings)
    assert any("1 row with unknown payout" in warning for warning in result.warnings)


def test_observed_profitability_from_known_values() -> None:
    rows = [
        make_win_features(bet=Decimal("100"), payout=Decimal("110"), opened_safe=3, diamonds=1),
        make_win_features(bet=Decimal("100"), payout=Decimal("120"), opened_safe=4, diamonds=2),
        make_win_features(bet=Decimal("100"), payout=Decimal("130"), opened_safe=5, diamonds=3),
    ]
    result = compute_observed_profitability(
        FeatureDataset(games=tuple(rows)),
        games_per_hour=20,
    )

    assert result.games == 3
    assert result.mean_net == Decimal("20")
    assert result.median_net == Decimal("20")
    assert result.mean_payout == Decimal("120")
    assert result.net_per_hour == Decimal("400")
    assert result.end_reason_counts[GameEndReason.CASH_OUT] == 3
    assert float(result.stderr) == pytest.approx(5.7735, abs=1e-3)
    assert result.ci_low <= result.mean_net <= result.ci_high


def test_observed_profitability_requires_known_payouts() -> None:
    with pytest.raises(ValueError, match="no games with a known payout"):
        compute_observed_profitability(FeatureDataset())

    with pytest.raises(ValueError, match="games_per_hour"):
        compute_observed_profitability(
            FeatureDataset(
                games=(
                    make_win_features(
                        bet=Decimal("100"),
                        payout=Decimal("110"),
                        opened_safe=3,
                        diamonds=1,
                    ),
                )
            ),
            games_per_hour=0,
        )


def test_simulated_profitability_matches_direct_monte_carlo() -> None:
    generator = GeneratorConfig()
    strategy = Strategy(
        first_click=CornerFirst(),
        continuation=RandomSafe(),
        cash_out=NeverCashOut(),
    )
    config = ProfitabilityConfig(
        bet=Decimal("100"),
        games_per_hour=15,
        simulations=20,
        seed=123,
    )

    result = simulate_profitability(generator, strategy, KNOWN_REWARDS, config)
    expected = run_monte_carlo(
        generator,
        strategy,
        KNOWN_REWARDS,
        config.bet,
        config.simulations,
        config.seed,
    )

    assert result.summary == expected
    assert result.bet == config.bet
    assert result.games_per_hour == 15
    assert result.net_per_hour == expected.mean_net * Decimal(15)
    assert any(strategy.name in assumption for assumption in result.assumptions)
    assert any("15 games per hour" in assumption for assumption in result.assumptions)


def test_kelly_bet_known_numbers_and_clipping() -> None:
    assert kelly_bet(
        Decimal("10"),
        Decimal("10"),
        Decimal("1000"),
        Decimal("0.5"),
    ) == Decimal("500")
    assert (
        kelly_bet(
            Decimal("10"),
            Decimal("100"),
            Decimal("1000"),
            Decimal("0.5"),
        )
        == MIN_BET
    )
    assert (
        kelly_bet(
            Decimal("100"),
            Decimal("1"),
            Decimal("100000"),
            Decimal("1"),
        )
        == MAX_BET
    )
    assert (
        kelly_bet(
            Decimal("10"),
            Decimal("0"),
            Decimal("1000"),
        )
        == MIN_BET
    )
    assert (
        kelly_bet(
            Decimal("-5"),
            Decimal("10"),
            Decimal("1000"),
        )
        == MIN_BET
    )


def test_kelly_bet_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="variance"):
        kelly_bet(Decimal("1"), Decimal("-1"), Decimal("1000"))
    with pytest.raises(ValueError, match="bankroll"):
        kelly_bet(Decimal("1"), Decimal("1"), Decimal("-1000"))
    with pytest.raises(ValueError, match="kelly_fraction"):
        kelly_bet(Decimal("1"), Decimal("1"), Decimal("1000"), Decimal("1.5"))


def test_observed_profitability_seed_controls_bootstrap_ci() -> None:
    rows = [
        make_win_features(
            bet=Decimal("100"),
            payout=Decimal("100") + Decimal(str(10 + 3 * index)),
            opened_safe=3 + index % 7,
            diamonds=index % 3,
        )
        for index in range(20)
    ]
    dataset = FeatureDataset(games=tuple(rows))

    first = compute_observed_profitability(dataset, games_per_hour=20, seed=7)
    repeat = compute_observed_profitability(dataset, games_per_hour=20, seed=7)
    other = compute_observed_profitability(dataset, games_per_hour=20, seed=8)

    assert (first.ci_low, first.ci_high) == (repeat.ci_low, repeat.ci_high)
    assert other.ci_low <= other.mean_net <= other.ci_high
    assert other.games == first.games
    assert other.net_per_hour == first.net_per_hour
