from decimal import Decimal

from niko_sweeper.analytics.new_era import NEW_ERA_REWARD_CONFIG


def test_new_era_config_is_explicit_and_unconstrained() -> None:
    config = NEW_ERA_REWARD_CONFIG

    assert config.era == "new"
    assert config.diamond_multiplier == Decimal("4.0")
    assert config.diamond_multiplier > Decimal("1.20")
    assert config.diamond_value(Decimal("1000")) > config.bag_value(Decimal("1000"))
