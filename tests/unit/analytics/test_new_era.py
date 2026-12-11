from decimal import Decimal

from niko_sweeper.analytics.new_era import (
    NEW_ERA_ALL8_REWARD_CONFIG,
    NEW_ERA_MIXED_REWARD_CONFIG,
    NEW_ERA_REWARD_CONFIG,
)


def test_new_era_config_is_explicit_and_unconstrained() -> None:
    config = NEW_ERA_REWARD_CONFIG

    assert config.era == "new"
    assert config.diamond_multiplier == Decimal("4.0")
    assert config.diamond_multiplier > Decimal("1.20")
    assert config.diamond_value(Decimal("1000")) > config.bag_value(Decimal("1000"))


def test_legacy_new_era_all9_config_is_unchanged() -> None:
    config = NEW_ERA_REWARD_CONFIG

    assert config.era == "new"
    assert config.base_bet_fraction == Decimal("-0.61803945")
    assert config.bag_bet_fraction == Decimal("0.10807575")
    assert config.diamond_multiplier == Decimal("4.0")
    assert config.diamond_probability == 0.016865302451090622
    assert config.perfect_clear_bonus_bet_fraction == Decimal("0.44260503")
    assert config.mine_count_9_bonus_fixed == Decimal("0")
    assert config.mine_count_9_bonus_bet_fraction == Decimal("0.3221731019048565")


def test_all8_config_has_no_mine9_bonus_and_decimal_money() -> None:
    config = NEW_ERA_ALL8_REWARD_CONFIG

    assert config.era == "new"
    assert config.mine_count_9_bonus_fixed == Decimal("0")
    assert config.mine_count_9_bonus_bet_fraction == Decimal("0")
    assert config.mine_count_bonus(Decimal("1000"), 8) == Decimal("0")
    assert config.mine_count_bonus(Decimal("1000"), 9) == Decimal("0")
    assert isinstance(config.base_bet_fraction, Decimal)
    assert isinstance(config.bag_bet_fraction, Decimal)
    assert isinstance(config.diamond_multiplier, Decimal)
    assert isinstance(config.perfect_clear_bonus_bet_fraction, Decimal)
    assert config.diamond_probability == 36 / 2060
    assert config.diamond_probability > 16 / 1192


def test_all8_config_is_separate_from_the_all9_model() -> None:
    all8 = NEW_ERA_ALL8_REWARD_CONFIG
    all9 = NEW_ERA_REWARD_CONFIG

    assert all8 != all9
    assert all8.diamond_multiplier != all9.diamond_multiplier
    assert all8.mine_count_9_bonus_bet_fraction == Decimal("0")
    assert all9.mine_count_9_bonus_bet_fraction != Decimal("0")
    assert all8.diamond_multiplier > Decimal("1.20")
    assert all8.diamond_value(Decimal("1000")) > all8.bag_value(Decimal("1000"))


def test_mixed_config_has_no_forced_mine9_bonus_and_decimal_money() -> None:
    config = NEW_ERA_MIXED_REWARD_CONFIG

    assert config.era == "new"
    assert config.mine_count_9_bonus_fixed == Decimal("0")
    assert config.mine_count_9_bonus_bet_fraction == Decimal("0")
    assert config.mine_count_bonus(Decimal("1000"), 8) == Decimal("0")
    assert config.mine_count_bonus(Decimal("1000"), 9) == Decimal("0")
    assert isinstance(config.base_bet_fraction, Decimal)
    assert isinstance(config.bag_bet_fraction, Decimal)
    assert isinstance(config.diamond_multiplier, Decimal)
    assert isinstance(config.perfect_clear_bonus_bet_fraction, Decimal)


def test_mixed_config_uses_the_81_game_all_safe_diamond_rate() -> None:
    config = NEW_ERA_MIXED_REWARD_CONFIG

    assert config.diamond_probability == 29 / 1587
    assert config.diamond_probability < 15 / 735
    assert config.diamond_multiplier > Decimal("1.20")
    assert config.diamond_value(Decimal("1000")) > config.bag_value(Decimal("1000"))


def test_mixed_config_is_separate_from_all8_and_all9() -> None:
    mixed = NEW_ERA_MIXED_REWARD_CONFIG

    assert mixed != NEW_ERA_ALL8_REWARD_CONFIG
    assert mixed != NEW_ERA_REWARD_CONFIG
    assert mixed.base_bet_fraction != NEW_ERA_ALL8_REWARD_CONFIG.base_bet_fraction
    assert mixed.diamond_multiplier != NEW_ERA_ALL8_REWARD_CONFIG.diamond_multiplier
