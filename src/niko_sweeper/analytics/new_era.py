"""Version-specific payout models for the 2026-12 new era.

The configs are explicit constants rather than implicit live defaults. The all-9 model was
fitted on the 486-game sample; the all-8 model is fitted on the 103-game 2026-12-07 sample; the
mixed model is fitted on the 81-game 2026-12-11 sample (48 eight-mine and 33 nine-mine boards).
The all-8 version always has eight mines, so its nine-mine bonus is zero. The mixed version
keeps the estimable nine-mine term but sets it to zero because the 44-win sample does not
support a non-zero bonus (see the constant's comment). None of the configs silently replaces
the legacy hardened-era fit produced by ``fit_reward_config`` in default mode.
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

# Fitted with ``fit_reward_config(..., feature_mode=RewardFeatureMode.MIXED)`` on the 81-game
# 2026-12-11 mixed 8/9 sample: 31 eight-mine and 13 nine-mine non-bomb wins, 37 bombs excluded.
# The full model estimates a nine-mine bet fraction of 0.06041 (robust 95% CI -0.00013 to
# 0.12094) and payout-space RMSE 349.84, versus 345.26 for the nested model without the term.
# Because the interval includes zero and the term worsens the payout-space fit, the fit does not
# support a non-zero bonus and the config stores 0 (the diagnostic is kept in the fit result and
# the report). The unconstrained diamond/bag ratio is 4.9096 (seeded bootstrap 95% CI 4.301 to
# 5.572), which conflicts with the legacy 1.18 premium but is close to the earlier all-8 and
# all-9 new-era estimates near 4-5. The stored diamond probability is the unconditional
# final-board safe-cell rate: 29 diamonds in 1587 revealed+post-loss safe cells (1.8273%),
# because the simulator samples every safe cell. The opened-cell rate, 17/1015 (1.6749%), is
# biased by the player's opening choices and is kept only as a secondary audit diagnostic.
# Only 15 diamonds occur in the winning rows, so the multiplier is a small-sample estimate.
NEW_ERA_MIXED_REWARD_CONFIG = RewardPayoutConfig(
    era="new",
    base_bet_fraction=Decimal("-0.0855689253050414"),
    bag_bet_fraction=Decimal("0.09249660781853561"),
    diamond_multiplier=Decimal("4.909622418531771"),
    diamond_probability=0.018273471959672338,
    perfect_clear_bonus_bet_fraction=Decimal("0.10923001239499229"),
    mine_count_9_bonus_fixed=Decimal("0"),
    mine_count_9_bonus_bet_fraction=Decimal("0"),
)

__all__ = [
    "NEW_ERA_ALL8_REWARD_CONFIG",
    "NEW_ERA_MIXED_REWARD_CONFIG",
    "NEW_ERA_REWARD_CONFIG",
]
