"""Separate payout model for the 2026-12-05 new-era sample."""

from decimal import Decimal

from niko_sweeper.simulator.types import RewardPayoutConfig

NEW_ERA_REWARD_CONFIG = RewardPayoutConfig(
    era="new",
    base_bet_fraction=Decimal("-0.61803945"),
    bag_bet_fraction=Decimal("0.10807575"),
    diamond_multiplier=Decimal("4.0"),
    diamond_probability=0.016865302451090622,
    perfect_clear_bonus_bet_fraction=Decimal("0.44260503"),
    mine_count_9_bonus_bet_fraction=Decimal("0.3221731019048565"),
)

__all__ = ["NEW_ERA_REWARD_CONFIG"]
