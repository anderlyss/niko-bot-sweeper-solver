"""Profitability estimation from observed payouts and seeded simulation.

Observed non-bomb wins are fitted to the simulator's per-bet reward model so that the same model
can drive Monte Carlo profitability estimates. Money stays :class:`~decimal.Decimal` outside the
regression; floats appear only inside the least-squares calculation and the bootstrap CI.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

from niko_sweeper.analytics.features import FeatureDataset, GameEndReason
from niko_sweeper.analytics.stats import bootstrap_ci
from niko_sweeper.domain.game import MAX_BET, MIN_BET
from niko_sweeper.simulator.montecarlo import run_monte_carlo
from niko_sweeper.simulator.strategy import Strategy
from niko_sweeper.simulator.types import (
    GeneratorConfig,
    RewardPayoutConfig,
    SimulationSummary,
)

_MIN_FIT_ROWS = 5
_MIN_SPREAD_SAMPLES = 2
_RESIDUAL_WARNING_SHARE = 0.10
_SMALL_SAMPLE_PARAMETER_FACTOR = 10
_NEAR_ZERO_COEFFICIENT = 1e-9
_PER_BET_PARAMETER_COUNT = 4
_MINE_COUNT_WITH_BONUS = 9
_DIAMOND_MULTIPLIER = Decimal("1.18")
_DIAMOND_DIAGNOSTIC_MIN = 1.167
_DIAMOND_DIAGNOSTIC_MAX = 1.20
_DIAMOND_BOOTSTRAP_RESAMPLES = 2000
_DIAMOND_BOOTSTRAP_SEED = 0
_PERCENTILE_LOW = 2.5
_PERCENTILE_HIGH = 97.5
FloatArray = NDArray[np.float64]


class RewardFeatureMode(StrEnum):
    """Which per-bet reward feature set a fit uses.

    ``LEGACY`` reproduces the historical fit: it keeps the nine-mine indicator and constrains
    the diamond multiplier to the documented 1.18 premium so old datasets keep their result.
    ``ALL8`` is for the 2026-12-07 live version, which always has eight mines: it drops the
    nine-mine term (otherwise the all-zero column makes the design singular) and estimates the
    diamond multiplier from the data rather than assuming the legacy premium.
    """

    LEGACY = "legacy"
    ALL8 = "all8"


class DiamondComparison(BaseModel):
    """Constrained-versus-unconstrained diamond diagnostics for one reward fit.

    The constrained model fixes the diamond multiplier at 1.18. The unconstrained model
    estimates separate bag and diamond coefficients and reports their ratio. The preferred
    model follows the selected feature mode; the other is shown so the conflict between the
    data and the documented premium stays visible.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    constrained_multiplier: float
    constrained_rmse: float | None = None
    constrained_r_squared: float | None = None
    unconstrained_multiplier: float | None = None
    unconstrained_rmse: float | None = None
    unconstrained_r_squared: float | None = None
    unconstrained_ratio_ci_low: float | None = None
    unconstrained_ratio_ci_high: float | None = None
    preferred: Literal["constrained", "unconstrained"] = "constrained"


class RewardConfigFit(BaseModel):
    """Result of fitting the simulator's per-bet reward model to observed payouts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: RewardPayoutConfig | None = None
    n_obs: int = Field(ge=0)
    feature_mode: RewardFeatureMode = RewardFeatureMode.LEGACY
    rmse: float | None = None
    mae: float | None = None
    r_squared: float | None = None
    diamond_probability_opened: float | None = None
    diamond_comparison: DiamondComparison | None = None
    warnings: list[str] = Field(default_factory=list)


def _reject_float_money(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a Decimal or a decimal string, never a float")
    return value


def _diamond_premium_valid(multiplier: float) -> bool:
    return _DIAMOND_DIAGNOSTIC_MIN <= multiplier <= _DIAMOND_DIAGNOSTIC_MAX


def _decimal_mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal(0)) / Decimal(len(values))


def _decimal_median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / Decimal(2)


def _decimal_stderr(values: Sequence[Decimal], mean: Decimal) -> Decimal:
    count = len(values)
    if count < _MIN_SPREAD_SAMPLES:
        return Decimal(0)
    variance = sum((value - mean) ** 2 for value in values) / Decimal(count - 1)
    return (variance / Decimal(count)).sqrt()


def _least_squares(design: FloatArray, target: FloatArray) -> FloatArray | None:
    """Return OLS coefficients, or ``None`` for a singular or underdetermined design."""
    if design.shape[0] <= design.shape[1]:
        return None
    if not np.isfinite(design).all() or not np.isfinite(target).all():
        return None
    if int(np.linalg.matrix_rank(design)) < design.shape[1]:
        return None
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    result = np.asarray(coefficients, dtype=np.float64)
    return result if bool(np.isfinite(result).all()) else None


def _payout_fit_statistics(
    bet: FloatArray,
    ratio: FloatArray,
    payouts: FloatArray,
) -> tuple[float, float, float | None, float]:
    """Return RMSE, MAE, R-squared, and mean payout in payout space."""
    predicted = np.maximum(0.0, bet * ratio)
    residuals = predicted - payouts
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    mean_payout = float(np.mean(payouts))
    total_variance = float(np.sum((payouts - mean_payout) ** 2))
    r_squared = (
        None if total_variance <= 0.0 else 1.0 - float(np.sum(residuals**2)) / total_variance
    )
    return rmse, mae, r_squared, mean_payout


def _diamond_ratio_bootstrap_ci(
    bags: FloatArray,
    diamonds: FloatArray,
    perfect: FloatArray,
    target: FloatArray,
) -> tuple[float, float] | None:
    """Return a seeded bootstrap interval for the unconstrained diamond/bag ratio.

    The interval is descriptive: the 13-diamond all-8 sample is small, so it communicates how
    much the premium could move under resampling rather than a confirmatory test.
    """
    count = len(bags)
    if count < _MIN_FIT_ROWS:
        return None
    design = np.column_stack([np.ones_like(bags), bags, diamonds, perfect])
    rng = np.random.default_rng(_DIAMOND_BOOTSTRAP_SEED)
    ratios: list[float] = []
    for _ in range(_DIAMOND_BOOTSTRAP_RESAMPLES):
        index = rng.integers(0, count, count)
        coefficients = _least_squares(design[index], target[index])
        if coefficients is None:
            continue
        bag_coefficient = float(coefficients[1])
        diamond_coefficient = float(coefficients[2])
        if bag_coefficient > 0.0 and math.isfinite(diamond_coefficient):
            ratios.append(diamond_coefficient / bag_coefficient)
    if len(ratios) < _MIN_FIT_ROWS:
        return None
    low, high = np.percentile(np.asarray(ratios), [_PERCENTILE_LOW, _PERCENTILE_HIGH])
    return float(low), float(high)


def _fit_ratio_design(
    design: FloatArray,
    ratios: FloatArray,
    bets: FloatArray,
    payouts: FloatArray,
) -> tuple[FloatArray, float, float | None] | None:
    """Fit one per-bet design and return its coefficients, RMSE, and R-squared."""
    coefficients = _least_squares(design, ratios)
    if coefficients is None:
        return None
    rmse, _mae, r_squared, _mean = _payout_fit_statistics(bets, design @ coefficients, payouts)
    return coefficients, rmse, r_squared


def _diamond_comparison(  # noqa: PLR0913 - diagnostics need the fitted arrays and result
    *,
    feature_mode: RewardFeatureMode,
    bags: FloatArray,
    diamonds: FloatArray,
    perfect: FloatArray,
    mine_nine: FloatArray,
    legacy_bag_equivalent: FloatArray,
    ratios: FloatArray,
    bets: FloatArray,
    payouts: FloatArray,
    fitted_diamond_multiplier: float,
    fitted_rmse: float,
    fitted_r_squared: float | None,
    warnings: list[str],
) -> DiamondComparison:
    """Fit the constrained and unconstrained diamond models and record the conflict.

    The selected feature mode decides which model is preferred; the other is kept as a
    diagnostic so a report never hides the disagreement between the data and the documented
    legacy premium.
    """
    ones = np.ones_like(bags)
    if feature_mode is RewardFeatureMode.LEGACY:
        unconstrained = _fit_ratio_design(
            np.column_stack([ones, bags, diamonds, perfect, mine_nine]),
            ratios,
            bets,
            payouts,
        )
        ratio: float | None = None
        unconstrained_rmse: float | None = None
        unconstrained_r_squared: float | None = None
        if unconstrained is not None:
            coefficients, unconstrained_rmse, unconstrained_r_squared = unconstrained
            bag_coefficient = float(coefficients[1])
            diamond_coefficient = float(coefficients[2])
            if bag_coefficient > 0.0 and math.isfinite(diamond_coefficient):
                ratio = diamond_coefficient / bag_coefficient
        if ratio is not None and not _diamond_premium_valid(ratio):
            warnings.append(
                f"unconstrained per-bet diamond/bag coefficient ratio {ratio:.4f} is outside "
                f"[{_DIAMOND_DIAGNOSTIC_MIN}, {_DIAMOND_DIAGNOSTIC_MAX}]; the constrained "
                "1.18 diamond multiplier is an approximation"
            )
        return DiamondComparison(
            constrained_multiplier=float(_DIAMOND_MULTIPLIER),
            constrained_rmse=fitted_rmse,
            constrained_r_squared=fitted_r_squared,
            unconstrained_multiplier=ratio,
            unconstrained_rmse=unconstrained_rmse,
            unconstrained_r_squared=unconstrained_r_squared,
            preferred="constrained",
        )

    constrained = _fit_ratio_design(
        np.column_stack([ones, legacy_bag_equivalent, perfect]),
        ratios,
        bets,
        payouts,
    )
    constrained_rmse: float | None = None
    constrained_r_squared: float | None = None
    if constrained is not None:
        _coefficients, constrained_rmse, constrained_r_squared = constrained
    interval = _diamond_ratio_bootstrap_ci(bags, diamonds, perfect, ratios)
    interval_low = None if interval is None else interval[0]
    interval_high = None if interval is None else interval[1]
    if not _diamond_premium_valid(fitted_diamond_multiplier):
        if interval is None:
            interval_text = "bootstrap interval unavailable"
        else:
            interval_text = f"bootstrap 95% CI {interval_low:.3f} to {interval_high:.3f}"
        alternative_text = (
            ""
            if constrained_rmse is None or constrained_r_squared is None
            else f"; the constrained 1.18 model has R-squared {constrained_r_squared:.4f} "
            f"and RMSE {constrained_rmse:.2f}"
        )
        warnings.append(
            f"fitted diamond multiplier {fitted_diamond_multiplier:.4f} is outside the legacy "
            f"[{_DIAMOND_DIAGNOSTIC_MIN}, {_DIAMOND_DIAGNOSTIC_MAX}] premium band and conflicts "
            f"with the developer's 16.7%-20% statement; the all-8 data support about "
            f"{fitted_diamond_multiplier:.2f}x ({interval_text}){alternative_text}"
        )
    return DiamondComparison(
        constrained_multiplier=float(_DIAMOND_MULTIPLIER),
        constrained_rmse=constrained_rmse,
        constrained_r_squared=constrained_r_squared,
        unconstrained_multiplier=fitted_diamond_multiplier,
        unconstrained_rmse=fitted_rmse,
        unconstrained_r_squared=fitted_r_squared,
        unconstrained_ratio_ci_low=interval_low,
        unconstrained_ratio_ci_high=interval_high,
        preferred="unconstrained",
    )


def _estimate_diamond_probability(
    dataset: FeatureDataset,
    default_probability: float,
) -> tuple[float, list[str]]:
    opened_cells = sum(game.opened_safe for game in dataset.games)
    diamond_count = sum(game.diamonds for game in dataset.games)
    if opened_cells <= 0:
        return default_probability, [
            "no opened safe cells are available; keeping the default "
            f"diamond_probability={default_probability}"
        ]
    return min(1.0, max(0.0, diamond_count / opened_cells)), []


def fit_reward_config(  # noqa: PLR0911, PLR0912, PLR0915 - one fit with diagnostics
    dataset: FeatureDataset,
    *,
    feature_mode: RewardFeatureMode = RewardFeatureMode.LEGACY,
    diamond_probability: float | None = None,
) -> RewardConfigFit:
    """Fit the per-bet cash-out reward model to observed non-bomb wins.

    In ``LEGACY`` mode the regression is
    ``payout / bet ~ base + bag_fraction * (bags + 1.18 * diamonds)
    + perfect_bonus * perfect_clear + mine9_bonus * [mine_count == 9]``. This mode keeps the
    historical nine-mine term and constrained diamond premium, so old datasets reproduce their
    previous fit exactly.

    In ``ALL8`` mode the nine-mine term is omitted because the 2026-12-07 live version always
    has eight mines; an all-zero indicator would make the design singular. The diamond
    multiplier is estimated as the ratio of the unconstrained diamond and bag coefficients,
    because the all-8 and all-9 new-era samples both reject the legacy 1.18 premium. The
    constrained 1.18 alternative is still fitted and reported in ``diamond_comparison``.

    Bomb rows are excluded because a bomb pays zero by rule and carries no cell-value
    information. Rows with unknown payout semantics are excluded as well. Fewer than five
    usable rows, a non-positive bag coefficient, or a singular design returns ``config=None``
    with warnings instead of raising.

    The fixed/fraction split is resolved directly in per-bet terms, so the returned config has
    zero fixed components and a possibly negative base bet fraction. Money is converted to
    ``float`` only for the least-squares call and converted back to ``Decimal`` in the config.

    The simulator assigns a reward to every safe cell, so the config's ``diamond_probability``
    should be the unconditional final-board safe-cell rate. Callers can pass that rate with
    ``diamond_probability``; otherwise the opened-cell rate is used, and all-8 mode warns that
    it is biased by the player's opening choices.

    Args:
        dataset: Features derived from the observed games.
        feature_mode: Feature set to fit; defaults to the legacy nine-mine model.
        diamond_probability: Optional unconditional safe-cell diamond rate in ``[0, 1]``. When
            omitted, the opened-reward rate is estimated from ``dataset``.

    Returns:
        The fitted reward config plus fit statistics, diamond diagnostics, and warnings. A fit
        that cannot be identified returns ``config=None`` and the reasons in ``warnings``.

    Raises:
        ValueError: If ``diamond_probability`` is outside ``[0, 1]``.
    """
    usable = [
        game
        for game in dataset.games
        if game.payout_known and game.end_reason is not GameEndReason.BOMB
    ]
    bomb_rows = sum(game.end_reason is GameEndReason.BOMB for game in dataset.games)
    missing_rows = sum(not game.payout_known for game in dataset.games)

    warnings: list[str] = []
    if bomb_rows:
        warnings.append(
            f"excluded {bomb_rows} bomb rows: a bomb pays zero by rule and carries no "
            "cell-value information"
        )
    if missing_rows:
        noun = "row" if missing_rows == 1 else "rows"
        warnings.append(f"excluded {missing_rows} {noun} with unknown payout")

    defaults = RewardPayoutConfig()
    opened_probability, probability_warnings = _estimate_diamond_probability(
        dataset,
        defaults.diamond_probability,
    )
    if diamond_probability is None:
        diamond_probability = opened_probability
        warnings.extend(probability_warnings)
        if feature_mode is RewardFeatureMode.ALL8:
            warnings.append(
                "all8 mode was not given an unconditional final-board diamond rate; using the "
                "opened-cell rate, which is biased by the player's opening choices"
            )
    elif not 0.0 <= diamond_probability <= 1.0:
        raise ValueError("diamond_probability must be in [0, 1]")

    if len(usable) < _MIN_FIT_ROWS:
        warnings.append(
            f"only {len(usable)} usable rows; need at least {_MIN_FIT_ROWS} to fit rewards"
        )
        return RewardConfigFit(
            config=None,
            n_obs=len(usable),
            feature_mode=feature_mode,
            warnings=warnings,
        )

    unknown_mine_rows = sum(game.mine_count is None for game in usable)
    if unknown_mine_rows:
        noun = "row" if unknown_mine_rows == 1 else "rows"
        warnings.append(
            f"{unknown_mine_rows} usable {noun} have an unknown mine count; treating them as "
            "non-nine-mine rows"
        )

    bets = np.asarray([float(game.bet) for game in usable], dtype=np.float64)
    bags = np.asarray([float(game.bags) for game in usable], dtype=np.float64)
    diamonds = np.asarray([float(game.diamonds) for game in usable], dtype=np.float64)
    perfect = np.asarray([float(game.perfect_clear) for game in usable], dtype=np.float64)
    mine_nine = np.asarray(
        [float(game.mine_count == _MINE_COUNT_WITH_BONUS) for game in usable],
        dtype=np.float64,
    )
    payout_values: list[float] = []
    for game in usable:
        if game.payout is None:
            raise ValueError("usable rows must have a known payout")
        payout_values.append(float(game.payout))
    payouts = np.asarray(payout_values, dtype=np.float64)
    ratios = payouts / bets
    ones = np.ones_like(bags)
    legacy_bag_equivalent = bags + float(_DIAMOND_MULTIPLIER) * diamonds

    if feature_mode is RewardFeatureMode.ALL8 and np.any(mine_nine):
        nine_rows = int(mine_nine.sum())
        noun = "row" if nine_rows == 1 else "rows"
        warnings.append(
            f"all8 mode has no nine-mine term; {nine_rows} usable {noun} are nine-mine and are "
            "treated like eight-mine rows"
        )

    if feature_mode is RewardFeatureMode.LEGACY:
        design = np.column_stack([ones, legacy_bag_equivalent, perfect, mine_nine])
        coefficients = _least_squares(design, ratios)
        if coefficients is None:
            warnings.append(
                "reward fit is degenerate: the per-bet design matrix is singular, "
                "underdetermined, or produced non-finite coefficients"
            )
            return RewardConfigFit(
                config=None,
                n_obs=len(usable),
                feature_mode=feature_mode,
                warnings=warnings,
            )
        base_coefficient = float(coefficients[0])
        bag_coefficient = float(coefficients[1])
        perfect_coefficient = float(coefficients[2])
        mine_nine_coefficient = float(coefficients[3])
        diamond_multiplier = float(_DIAMOND_MULTIPLIER)
        predicted_ratios = design @ coefficients
    else:
        # ALL8: bags and diamonds enter as separate coefficients so their ratio is estimable
        # without assuming the legacy premium.
        unconstrained_design = np.column_stack([ones, bags, diamonds, perfect])
        unconstrained_coefficients = _least_squares(unconstrained_design, ratios)
        if unconstrained_coefficients is None:
            warnings.append(
                "all8 reward fit is degenerate: the unconstrained per-bet design matrix is "
                "singular, underdetermined, or produced non-finite coefficients"
            )
            return RewardConfigFit(
                config=None,
                n_obs=len(usable),
                feature_mode=feature_mode,
                warnings=warnings,
            )
        base_coefficient = float(unconstrained_coefficients[0])
        bag_coefficient = float(unconstrained_coefficients[1])
        diamond_coefficient = float(unconstrained_coefficients[2])
        perfect_coefficient = float(unconstrained_coefficients[3])
        if bag_coefficient <= 0.0 or not math.isfinite(diamond_coefficient):
            warnings.append(
                f"fitted bag bet fraction is {bag_coefficient:.6g}; the unconstrained "
                "diamond/bag ratio cannot be formed"
            )
            return RewardConfigFit(
                config=None,
                n_obs=len(usable),
                feature_mode=feature_mode,
                warnings=warnings,
            )
        diamond_multiplier = diamond_coefficient / bag_coefficient
        if not math.isfinite(diamond_multiplier) or diamond_multiplier <= 0.0:
            warnings.append(
                f"fitted diamond multiplier is {diamond_multiplier:.6g}; it must be positive"
            )
            return RewardConfigFit(
                config=None,
                n_obs=len(usable),
                feature_mode=feature_mode,
                warnings=warnings,
            )
        mine_nine_coefficient = 0.0
        design = np.column_stack([ones, bags + diamond_multiplier * diamonds, perfect])
        predicted_ratios = design @ np.asarray(
            [base_coefficient, bag_coefficient, perfect_coefficient]
        )

    if not math.isfinite(bag_coefficient) or bag_coefficient <= 0.0:
        warnings.append(
            f"fitted bag bet fraction is {bag_coefficient:.6g}; a non-positive value cannot "
            "describe observed payouts"
        )
        return RewardConfigFit(
            config=None,
            n_obs=len(usable),
            feature_mode=feature_mode,
            warnings=warnings,
        )

    rmse, mae, r_squared, mean_payout = _payout_fit_statistics(
        bets,
        predicted_ratios,
        payouts,
    )

    if len(usable) < _SMALL_SAMPLE_PARAMETER_FACTOR * _PER_BET_PARAMETER_COUNT:
        warnings.append(
            f"small sample: {len(usable)} usable rows for {_PER_BET_PARAMETER_COUNT} estimated "
            "coefficients; estimates may be unstable"
        )
    if r_squared is None:
        warnings.append("payout variance is zero; R-squared is undefined")
    if mean_payout != 0.0 and rmse > _RESIDUAL_WARNING_SHARE * abs(mean_payout):
        warnings.append(
            f"residual RMSE ({rmse:.2f}) is large relative to mean payout ({mean_payout:.2f})"
        )
    if bag_coefficient < _NEAR_ZERO_COEFFICIENT:
        warnings.append(
            f"fitted bag bet fraction is near zero ({bag_coefficient:.6g}); reward estimates are "
            "unstable"
        )
    if perfect_coefficient < 0.0:
        warnings.append(
            "fitted perfect-clear bet fraction is negative "
            f"({perfect_coefficient:.6g}); it was clipped to zero in the config"
        )
    elif abs(perfect_coefficient) < _NEAR_ZERO_COEFFICIENT:
        warnings.append(
            f"fitted perfect-clear bet fraction is near zero ({perfect_coefficient:.6g})"
        )

    if feature_mode is RewardFeatureMode.LEGACY:
        if mine_nine_coefficient < 0.0:
            warnings.append(
                f"fitted nine-mine bet fraction is negative ({mine_nine_coefficient:.6g})"
            )
        elif abs(mine_nine_coefficient) < _NEAR_ZERO_COEFFICIENT:
            warnings.append(
                f"fitted nine-mine bet fraction is near zero ({mine_nine_coefficient:.6g})"
            )

    diamond_comparison = _diamond_comparison(
        feature_mode=feature_mode,
        bags=bags,
        diamonds=diamonds,
        perfect=perfect,
        mine_nine=mine_nine,
        legacy_bag_equivalent=legacy_bag_equivalent,
        ratios=ratios,
        bets=bets,
        payouts=payouts,
        fitted_diamond_multiplier=diamond_multiplier,
        fitted_rmse=rmse,
        fitted_r_squared=r_squared,
        warnings=warnings,
    )

    config = RewardPayoutConfig(
        era="new" if feature_mode is RewardFeatureMode.ALL8 else "legacy",
        base_fixed=Decimal("0"),
        base_bet_fraction=Decimal(str(base_coefficient)),
        bag_fixed=Decimal("0"),
        bag_bet_fraction=Decimal(str(bag_coefficient)),
        diamond_multiplier=Decimal(str(diamond_multiplier)),
        diamond_probability=diamond_probability,
        perfect_clear_bonus_fixed=Decimal("0"),
        perfect_clear_bonus_bet_fraction=Decimal(str(max(0.0, perfect_coefficient))),
        mine_count_9_bonus_fixed=Decimal("0"),
        mine_count_9_bonus_bet_fraction=Decimal(str(mine_nine_coefficient)),
    )
    return RewardConfigFit(
        config=config,
        n_obs=len(usable),
        feature_mode=feature_mode,
        rmse=rmse,
        mae=mae,
        r_squared=r_squared,
        diamond_probability_opened=opened_probability,
        diamond_comparison=diamond_comparison,
        warnings=warnings,
    )


class ProfitabilityConfig(BaseModel):
    """Fixed-bet Monte Carlo profitability scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bet: Decimal = Decimal("100")
    games_per_hour: int = Field(default=20, ge=1)
    simulations: int = Field(default=1000, ge=1)
    seed: int = 0

    @field_validator("bet", mode="before")
    @classmethod
    def _validate_bet_type(cls, value: object) -> object:
        return _reject_float_money(value)

    @field_validator("bet")
    @classmethod
    def _validate_bet_range(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value < MIN_BET or value > MAX_BET:
            raise ValueError(f"bet must be between {MIN_BET} and {MAX_BET}")
        return value


class ObservedProfitability(BaseModel):
    """Profitability of a set of payout-known observed games."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    games: int = Field(ge=1)
    mean_net: Decimal
    median_net: Decimal
    stderr: Decimal
    ci_low: Decimal
    ci_high: Decimal
    mean_payout: Decimal
    net_per_hour: Decimal
    end_reason_counts: dict[GameEndReason, int]

    @field_validator(
        "mean_net",
        "median_net",
        "stderr",
        "ci_low",
        "ci_high",
        "mean_payout",
        "net_per_hour",
        mode="before",
    )
    @classmethod
    def _validate_money_type(cls, value: object) -> object:
        return _reject_float_money(value)


def compute_observed_profitability(
    dataset: FeatureDataset,
    games_per_hour: int = 20,
    seed: int = 0,
) -> ObservedProfitability:
    """Summarize observed profitability from payout-known games.

    The bootstrap confidence interval is seeded so repeated runs on the same data are
    reproducible.

    Raises:
        ValueError: If there are no payout-known games or ``games_per_hour`` is not positive.
    """
    if games_per_hour < 1:
        raise ValueError("games_per_hour must be at least 1")
    games = [game for game in dataset.games if game.payout_known]
    if not games:
        raise ValueError("no games with a known payout are available")

    nets = [game.net for game in games if game.net is not None]
    payouts = [game.payout for game in games if game.payout is not None]
    if len(nets) != len(games) or len(payouts) != len(games):
        raise ValueError("payout_known games must carry both payout and net")

    mean_net = _decimal_mean(nets)
    median_net = _decimal_median(nets)
    stderr = _decimal_stderr(nets, mean_net)
    ci_low_float, ci_high_float = bootstrap_ci(nets, statistic="mean", seed=seed)
    ci_low = min(Decimal(str(ci_low_float)), mean_net)
    ci_high = max(Decimal(str(ci_high_float)), mean_net)

    counts = dict.fromkeys(GameEndReason, 0)
    for game in games:
        counts[game.end_reason] += 1

    return ObservedProfitability(
        games=len(games),
        mean_net=mean_net,
        median_net=median_net,
        stderr=stderr,
        ci_low=ci_low,
        ci_high=ci_high,
        mean_payout=_decimal_mean(payouts),
        net_per_hour=mean_net * Decimal(games_per_hour),
        end_reason_counts=counts,
    )


class SimulatedProfitability(BaseModel):
    """Seeded Monte Carlo profitability with the assumptions used to produce it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: SimulationSummary
    bet: Decimal
    games_per_hour: int = Field(ge=1)
    net_per_hour: Decimal
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("bet", "net_per_hour", mode="before")
    @classmethod
    def _validate_money_type(cls, value: object) -> object:
        return _reject_float_money(value)


def simulate_profitability(
    generator_config: GeneratorConfig,
    strategy: Strategy,
    reward_config: RewardPayoutConfig,
    config: ProfitabilityConfig,
) -> SimulatedProfitability:
    """Run a seeded fixed-bet simulation and annualize net to an hourly rate."""
    summary = run_monte_carlo(
        generator_config,
        strategy,
        reward_config,
        config.bet,
        config.simulations,
        config.seed,
    )
    assumptions = [
        f"fixed bet {config.bet}",
        f"strategy {strategy.name}",
        f"{config.games_per_hour} games per hour",
        f"generator hypothesis {generator_config.hypothesis.value}",
        (
            "reward config: "
            f"base_fixed={reward_config.base_fixed}, "
            f"base_bet_fraction={reward_config.base_bet_fraction}, "
            f"bag_fixed={reward_config.bag_fixed}, "
            f"bag_bet_fraction={reward_config.bag_bet_fraction}, "
            f"diamond_multiplier={reward_config.diamond_multiplier}, "
            f"diamond_probability={reward_config.diamond_probability}, "
            f"perfect_clear_bonus_fixed={reward_config.perfect_clear_bonus_fixed}, "
            f"perfect_clear_bonus_bet_fraction={reward_config.perfect_clear_bonus_bet_fraction}, "
            f"mine_count_9_bonus_fixed={reward_config.mine_count_9_bonus_fixed}, "
            f"mine_count_9_bonus_bet_fraction="
            f"{reward_config.mine_count_9_bonus_bet_fraction}"
        ),
        f"{config.simulations} seeded simulations with seed {config.seed}",
    ]
    return SimulatedProfitability(
        summary=summary,
        bet=config.bet,
        games_per_hour=config.games_per_hour,
        net_per_hour=summary.mean_net * Decimal(config.games_per_hour),
        assumptions=assumptions,
    )


def kelly_bet(
    mean_net: Decimal,
    variance: Decimal,
    bankroll: Decimal,
    kelly_fraction: Decimal = Decimal("0.5"),
) -> Decimal:
    """Return a clipped continuous-Kelly stake.

    The approximation uses ``f = mean_net / variance`` and ``bet = bankroll * f *
    kelly_fraction``, then clips to the game's ``[100, 30000]`` bounds. A non-positive variance
    makes the edge estimate undefined, so the minimum bet is returned; a non-positive mean also
    clips to the minimum. This is a heuristic, not an exact Kelly solution for the game's
    discrete cash-out distribution.

    Raises:
        ValueError: For a negative variance or bankroll, or a ``kelly_fraction`` outside
            ``[0, 1]``.
    """
    if variance < 0:
        raise ValueError("variance must be non-negative")
    if bankroll < 0:
        raise ValueError("bankroll must be non-negative")
    if not Decimal(0) <= kelly_fraction <= Decimal(1):
        raise ValueError("kelly_fraction must be in [0, 1]")
    if variance == 0:
        return MIN_BET
    fraction = mean_net / variance
    raw = bankroll * fraction * kelly_fraction
    return min(MAX_BET, max(MIN_BET, raw))


__all__ = [
    "DiamondComparison",
    "ObservedProfitability",
    "ProfitabilityConfig",
    "RewardConfigFit",
    "RewardFeatureMode",
    "SimulatedProfitability",
    "compute_observed_profitability",
    "fit_reward_config",
    "kelly_bet",
    "simulate_profitability",
]
