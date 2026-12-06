from decimal import Decimal

import pytest
from pydantic import ValidationError

from niko_sweeper.simulator import RewardPayoutConfig

BET = Decimal("100")
PER_BET_FIELDS = (
    "base_fixed",
    "base_bet_fraction",
    "mine_count_9_bonus_fixed",
    "mine_count_9_bonus_bet_fraction",
)


def test_default_per_bet_fields_are_zero() -> None:
    config = RewardPayoutConfig()

    assert config.base_value(BET) == Decimal(0)
    assert config.mine_count_bonus(BET, 9) == Decimal(0)


def test_per_bet_fields_accept_negative_values() -> None:
    config = RewardPayoutConfig(
        base_fixed=Decimal("-5"),
        base_bet_fraction=Decimal("-0.25"),
        mine_count_9_bonus_fixed=Decimal("-1"),
        mine_count_9_bonus_bet_fraction=Decimal("-0.1"),
    )

    assert config.base_value(BET) == Decimal("-30")
    assert config.mine_count_bonus(BET, 9) == Decimal("-11")
    assert config.mine_count_bonus(BET, 8) == Decimal(0)


@pytest.mark.parametrize("field", PER_BET_FIELDS)
def test_per_bet_fields_reject_float_money(field: str) -> None:
    with pytest.raises(ValidationError, match="never a float"):
        RewardPayoutConfig(**{field: 1.0})  # type: ignore[arg-type]


@pytest.mark.parametrize("field", PER_BET_FIELDS)
@pytest.mark.parametrize("value", [Decimal("NaN"), Decimal("Infinity")])
def test_per_bet_fields_must_be_finite(field: str, value: Decimal) -> None:
    with pytest.raises(ValidationError, match="finite"):
        RewardPayoutConfig(**{field: value})  # type: ignore[arg-type]


def test_new_era_allows_unconstrained_diamond_multiplier() -> None:
    config = RewardPayoutConfig(era="new", diamond_multiplier=Decimal("4.0"))

    assert config.diamond_multiplier == Decimal("4.0")


def test_legacy_still_rejects_diamond_multiplier_four() -> None:
    with pytest.raises(ValidationError, match="legacy diamond_multiplier"):
        RewardPayoutConfig(diamond_multiplier=Decimal("4.0"))


@pytest.mark.parametrize("value", [Decimal("1.16"), Decimal("1.21")])
def test_diamond_multiplier_band_is_still_enforced(value: Decimal) -> None:
    with pytest.raises(ValidationError, match="diamond_multiplier"):
        RewardPayoutConfig(diamond_multiplier=value)
