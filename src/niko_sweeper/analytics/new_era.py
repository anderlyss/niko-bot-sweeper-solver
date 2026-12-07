"""Version-specific payout models for the 2026-12 new era.

Both configs are explicit constants rather than live defaults. The all-9 model was fitted on
the 486-game sample; the all-8 model is fitted on the 103-game 2026-12-07 sample. The all-8
version always has eight mines, so its nine-mine bonus is zero. Neither config silently
replaces the legacy hardened-era fit produced by ``fit_reward_config`` in default mode.
"""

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

# Fitted with ``fit_reward_config(..., feature_mode=RewardFeatureMode.ALL8)`` on the 103-game
# 2026-12-07 sample: 53 non-bomb wins (39 cash-outs, 14 perfect clears) and 50 bombs excluded.
# The unconstrained diamond/bag ratio is 3.9229 (seeded bootstrap 95% CI 3.769 to 4.154), which
# conflicts with the legacy 1.18 premium but agrees with the all-9 new-era estimate near 4.0.
# The constrained 1.18 alternative has R-squared 0.9915 and RMSE 2261 versus 0.9998 and 321
# here, so the data prefer the unconstrained multiplier. Only 13 diamonds appear in the 53
# winning rows, so this is a small-sample estimate, not a confirmed production rule. The stored
# diamond probability is the unconditional final-board safe-cell rate: 36 diamonds in 2060
# revealed+post-loss safe cells (1.7476%), because the simulator samples every safe cell. The
# opened-cell rate, 16/1192 (1.3422%), is biased by the player's opening choices and is kept
# only as a secondary audit diagnostic.
NEW_ERA_ALL8_REWARD_CONFIG = RewardPayoutConfig(
    era="new",
    base_bet_fraction=Decimal("-0.05030675"),
    bag_bet_fraction=Decimal("0.09356727"),
    diamond_multiplier=Decimal("3.92293272"),
    diamond_probability=0.017475728155339806,
    perfect_clear_bonus_bet_fraction=Decimal("0.13167075"),
    mine_count_9_bonus_fixed=Decimal("0"),
    mine_count_9_bonus_bet_fraction=Decimal("0"),
)

__all__ = ["NEW_ERA_ALL8_REWARD_CONFIG", "NEW_ERA_REWARD_CONFIG"]
