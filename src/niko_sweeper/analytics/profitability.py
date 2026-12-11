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
_Z_95 = 1.959963984540054
FloatArray = NDArray[np.float64]


class RewardFeatureMode(StrEnum):
    """Which per-bet reward feature set a fit uses.

    ``LEGACY`` reproduces the historical fit: it keeps the nine-mine indicator and constrains
    the diamond multiplier to the documented 1.18 premium so old datasets keep their result.
    ``ALL8`` is for the 2026-12-07 live version, which always has eight mines: it drops the
    nine-mine term (otherwise the all-zero column makes the design singular) and estimates the
    diamond multiplier from the data rather than assuming the legacy premium.
    ``MIXED`` is for the 2026-12-10 era that again generates both eight- and nine-mine boards.
    It keeps the estimable nine-mine column and estimates the diamond multiplier from the data,
    so the historical ``ALL8`` and ``LEGACY`` fits are unaffected.
    """

    LEGACY = "legacy"
    ALL8 = "all8"
    MIXED = "mixed"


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


class MineNineComparison(BaseModel):
    """Nine-mine coefficient diagnostic for a mixed 8/9 fit.

    ``coefficient`` is the unconstrained nine-mine bet fraction from the full model and the
    interval is a robust (HC1) 95% interval. ``supported`` is true only when the coefficient is
    positive, its interval excludes zero, and the term does not worsen the payout-space RMSE
    relative to the nested model without it. When it is false the selected config zeroes the
    bonus rather than forcing a small-sample effect into the live model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    coefficient: float
    ci_low: float | None = None
    ci_high: float | None = None
    supported: bool = False
    full_rmse: float | None = None
    nested_rmse: float | None = None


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
    mine_nine: MineNineComparison | None = None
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


def _robust_standard_errors(
    design: FloatArray,
    target: FloatArray,
    coefficients: FloatArray,
) -> FloatArray | None:
    """Return HC1 heteroskedasticity-robust standard errors, or ``None`` if undefined."""
    count, parameters = design.shape
    if count <= parameters:
        return None
    residuals = target - design @ coefficients
    try:
        xtx_inverse = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    scaled = design * residuals[:, None]
    covariance = xtx_inverse @ (scaled.T @ scaled) @ xtx_inverse * (count / (count - parameters))
    errors = np.sqrt(np.diag(covariance))
    return errors if bool(np.isfinite(errors).all()) else None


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
    mine_nine: FloatArray | None = None,
) -> tuple[float, float] | None:
    """Return a seeded bootstrap interval for the unconstrained diamond/bag ratio.

    The interval is descriptive: the all-8 and mixed samples have few diamonds, so it
    communicates how much the premium could move under resampling rather than a confirmatory
    test. ``mine_nine`` adds the nine-mine indicator to the resampled design when the selected
    model keeps it.
    """
    count = len(bags)
    if count < _MIN_FIT_ROWS:
        return None
    columns = [np.ones_like(bags), bags, diamonds, perfect]
    if mine_nine is not None:
        columns.append(mine_nine)
    design = np.column_stack(columns)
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
    include_mine_nine: bool = False,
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

    constrained_columns = [ones, legacy_bag_equivalent, perfect]
    if include_mine_nine:
        constrained_columns.append(mine_nine)
    constrained = _fit_ratio_design(
        np.column_stack(constrained_columns),
        ratios,
        bets,
        payouts,
    )
    constrained_rmse: float | None = None
    constrained_r_squared: float | None = None
    if constrained is not None:
        _coefficients, constrained_rmse, constrained_r_squared = constrained
    interval = _diamond_ratio_bootstrap_ci(
        bags,
        diamonds,
        perfect,
        ratios,
        mine_nine=mine_nine if include_mine_nine else None,
    )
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
        sample_label = "mixed 8/9" if feature_mode is RewardFeatureMode.MIXED else "all-8"
        warnings.append(
            f"fitted diamond multiplier {fitted_diamond_multiplier:.4f} is outside the legacy "
            f"[{_DIAMOND_DIAGNOSTIC_MIN}, {_DIAMOND_DIAGNOSTIC_MAX}] premium band and conflicts "
            f"with the developer's 16.7%-20% statement; the {sample_label} data support about "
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

    In ``MIXED`` mode (the 2026-12-10 mixed 8/9-mine era) the regression includes the nine-mine
    indicator and the unconstrained diamond multiplier. The nine-mine term is kept only when it
    is supported by the data: a positive coefficient, a robust 95% interval excluding zero, and
    no worsening of the payout-space RMSE versus the nested model without it. Otherwise the
    selected config zeroes the bonus and the diagnostic in ``mine_nine`` still reports the raw
    coefficient so a small-sample effect is never silently forced into the live model.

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
        if feature_mode in (RewardFeatureMode.ALL8, RewardFeatureMode.MIXED):
            warnings.append(
                f"{feature_mode.value} mode was not given an unconditional final-board diamond "
                "rate; using the opened-cell rate, which is biased by the player's opening "
                "choices"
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

    mine_nine_diagnostic: MineNineComparison | None = None
    include_mine_nine = False
    parameter_count = _PER_BET_PARAMETER_COUNT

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
    elif feature_mode is RewardFeatureMode.ALL8:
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
        predicted_ratios = unconstrained_design @ unconstrained_coefficients
    else:
        # MIXED: estimate the nine-mine coefficient directly. Keep it only when it is positive,
        # robustly separated from zero, and does not worsen the reported payout-space RMSE.
        full_design = np.column_stack([ones, bags, diamonds, perfect, mine_nine])
        nested_design = np.column_stack([ones, bags, diamonds, perfect])
        nested_coefficients = _least_squares(nested_design, ratios)
        full_coefficients = _least_squares(full_design, ratios)
        if nested_coefficients is None:
            warnings.append(
                "mixed reward fit is degenerate: the per-bet design matrix is singular, "
                "underdetermined, or produced non-finite coefficients"
            )
            return RewardConfigFit(
                config=None,
                n_obs=len(usable),
                feature_mode=feature_mode,
                warnings=warnings,
            )
        if full_coefficients is None:
            # The nine-mine column is constant (all eight- or all nine-mine boards) or the
            # design is otherwise singular, so the term cannot be identified on this sample.
            warnings.append(
                "mixed mode could not identify the nine-mine term because its column is "
                "constant or the design is singular; the config omits it"
            )
            nested_rmse, _nested_mae, _nested_r2, _nested_mean = _payout_fit_statistics(
                bets, nested_design @ nested_coefficients, payouts
            )
            mine_nine_diagnostic = MineNineComparison(
                coefficient=0.0,
                supported=False,
                full_rmse=nested_rmse,
                nested_rmse=nested_rmse,
            )
            selected_design = nested_design
            selected_coefficients = nested_coefficients
            mine_nine_coefficient = 0.0
        else:
            raw_mine_nine = float(full_coefficients[4])
            robust_errors = _robust_standard_errors(full_design, ratios, full_coefficients)
            if robust_errors is None:
                mine_nine_ci_low = None
                mine_nine_ci_high = None
            else:
                mine_nine_ci_low = raw_mine_nine - _Z_95 * float(robust_errors[4])
                mine_nine_ci_high = raw_mine_nine + _Z_95 * float(robust_errors[4])
            full_rmse, _full_mae, _full_r2, _full_mean = _payout_fit_statistics(
                bets, full_design @ full_coefficients, payouts
            )
            nested_rmse, _nested_mae, _nested_r2, _nested_mean = _payout_fit_statistics(
                bets, nested_design @ nested_coefficients, payouts
            )
            mine_nine_supported = (
                math.isfinite(raw_mine_nine)
                and raw_mine_nine > 0.0
                and mine_nine_ci_low is not None
                and mine_nine_ci_low > 0.0
                and full_rmse <= nested_rmse
            )
            mine_nine_diagnostic = MineNineComparison(
                coefficient=raw_mine_nine,
                ci_low=mine_nine_ci_low,
                ci_high=mine_nine_ci_high,
                supported=mine_nine_supported,
                full_rmse=full_rmse,
                nested_rmse=nested_rmse,
            )
            selected_design = full_design if mine_nine_supported else nested_design
            selected_coefficients = (
                full_coefficients if mine_nine_supported else nested_coefficients
            )
            include_mine_nine = mine_nine_supported
            mine_nine_coefficient = raw_mine_nine if mine_nine_supported else 0.0
        base_coefficient = float(selected_coefficients[0])
        bag_coefficient = float(selected_coefficients[1])
        diamond_coefficient = float(selected_coefficients[2])
        perfect_coefficient = float(selected_coefficients[3])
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
        parameter_count = int(selected_design.shape[1])
        predicted_ratios = selected_design @ selected_coefficients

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

    if len(usable) < _SMALL_SAMPLE_PARAMETER_FACTOR * parameter_count:
        warnings.append(
            f"small sample: {len(usable)} usable rows for {parameter_count} estimated "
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

    if mine_nine_diagnostic is not None and not mine_nine_diagnostic.supported:
        interval_values = (mine_nine_diagnostic.ci_low, mine_nine_diagnostic.ci_high)
        interval_text = (
            "robust 95% CI unavailable"
            if None in interval_values
            else f"robust 95% CI {mine_nine_diagnostic.ci_low:.4f} to "
            f"{mine_nine_diagnostic.ci_high:.4f}"
        )
        full_rmse_text = (
            "n/a"
            if mine_nine_diagnostic.full_rmse is None
            else f"{mine_nine_diagnostic.full_rmse:.2f}"
        )
        nested_rmse_text = (
            "n/a"
            if mine_nine_diagnostic.nested_rmse is None
            else f"{mine_nine_diagnostic.nested_rmse:.2f}"
        )
        warnings.append(
            f"nine-mine bet fraction {mine_nine_diagnostic.coefficient:.6g} is not supported "
            f"({interval_text}; payout-space RMSE {full_rmse_text} with the term versus "
            f"{nested_rmse_text} without); the mixed config omits the nine-mine bonus rather "
            "than forcing a small-sample effect"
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
        include_mine_nine=include_mine_nine,
    )

    config = RewardPayoutConfig(
        era=("legacy" if feature_mode is RewardFeatureMode.LEGACY else "new"),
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
        mine_nine=mine_nine_diagnostic,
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
    "MineNineComparison",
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
