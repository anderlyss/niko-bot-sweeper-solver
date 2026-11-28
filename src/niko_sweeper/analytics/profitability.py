"""Profitability estimation from observed payouts and seeded simulation.

Observed rows are fitted to the simulator's per-cell reward model so that the same model can
drive Monte Carlo profitability estimates. Money stays :class:`~decimal.Decimal` outside the
optimizer; floats appear only inside the least-squares calculation and the bootstrap CI.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import optimize as scipy_optimize  # type: ignore[import-untyped]

from niko_sweeper.analytics.features import FeatureDataset, GameEndReason
from niko_sweeper.analytics.payout import fit_payout_models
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
_BASELINE_WARNING_SHARE = 0.25
FloatArray = NDArray[np.float64]

_PARAMETER_NAMES = (
    "bag_fixed",
    "bag_bet_fraction",
    "diamond_multiplier",
    "perfect_clear_bonus_fixed",
    "perfect_clear_bonus_bet_fraction",
)


def _reject_float_money(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a Decimal or a decimal string, never a float")
    return value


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


def _predict(
    params: FloatArray,
    bet: FloatArray,
    bags: FloatArray,
    diamonds: FloatArray,
    perfect_clear: FloatArray,
) -> FloatArray:
    bag_fixed, bag_fraction, multiplier, bonus_fixed, bonus_fraction = params
    bag_value = bag_fixed + bag_fraction * bet
    return np.asarray(
        bags * bag_value
        + diamonds * bag_value * multiplier
        + perfect_clear * (bonus_fixed + bonus_fraction * bet),
        dtype=np.float64,
    )


class RewardConfigFit(BaseModel):
    """Result of fitting the simulator's per-cell reward model to observed payouts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: RewardPayoutConfig | None = None
    n_obs: int = Field(ge=0)
    rmse: float | None = None
    mae: float | None = None
    r_squared: float | None = None
    warnings: list[str] = Field(default_factory=list)


def _bound_hits(fitted: FloatArray, lower: FloatArray, upper: FloatArray) -> list[str]:
    hits: list[str] = []
    for index, name in enumerate(_PARAMETER_NAMES):
        low_hit = math.isclose(fitted[index], lower[index], abs_tol=1e-6)
        high_hit = bool(np.isfinite(upper[index])) and math.isclose(
            fitted[index], upper[index], abs_tol=1e-6
        )
        if low_hit or high_hit:
            hits.append(name)
    return hits


def _payout_baseline_warning(
    dataset: FeatureDataset,
    mean_payout: float,
) -> str | None:
    known = dataset.with_known_payout()
    if len(known.games) < _MIN_FIT_ROWS or mean_payout <= 0.0:
        return None
    report = fit_payout_models(known)
    if report.best_model is None:
        return None
    best = next(candidate for candidate in report.candidates if candidate.name == report.best_model)
    mean_bet = sum(float(game.bet) for game in known.games) / len(known.games)
    bet_baseline = abs(best.coefficients.get("bet", 0.0)) * mean_bet
    baseline = max(abs(best.intercept), bet_baseline)
    if baseline <= _BASELINE_WARNING_SHARE * mean_payout:
        return None
    return (
        f"stage 4A best payout model ({best.name}) has a large intercept/bet baseline "
        f"({baseline:.2f}) relative to mean payout ({mean_payout:.2f}); the per-cell reward "
        "config has no round-level base term"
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


def fit_reward_config(dataset: FeatureDataset) -> RewardConfigFit:
    """Fit bag, diamond, and perfect-clear reward parameters to observed payouts.

    Bomb rows are excluded because a bomb payout is defined as zero and carries no cell-value
    information. Rows with unknown payout semantics are excluded as well. Fewer than five
    usable rows returns ``config=None`` with a warning instead of raising.

    The optimizer bounds keep every fixed/fraction/bonus term non-negative and restrict the
    diamond multiplier to the observed ``[1.167, 1.20]`` band. Money is converted to ``float``
    only for the least-squares call and converted back to ``Decimal`` in the returned config.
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
    diamond_probability, probability_warnings = _estimate_diamond_probability(
        dataset,
        defaults.diamond_probability,
    )
    warnings.extend(probability_warnings)

    if len(usable) < _MIN_FIT_ROWS:
        warnings.append(
            f"only {len(usable)} usable rows; need at least {_MIN_FIT_ROWS} to fit rewards"
        )
        return RewardConfigFit(config=None, n_obs=len(usable), warnings=warnings)

    bets = np.asarray([float(game.bet) for game in usable], dtype=np.float64)
    bags = np.asarray([float(game.bags) for game in usable], dtype=np.float64)
    diamonds = np.asarray([float(game.diamonds) for game in usable], dtype=np.float64)
    perfect = np.asarray([float(game.perfect_clear) for game in usable], dtype=np.float64)
    payout_values: list[float] = []
    for game in usable:
        if game.payout is None:
            raise ValueError("usable rows must have a known payout")
        payout_values.append(float(game.payout))
    payouts = np.asarray(payout_values, dtype=np.float64)

    start = np.asarray(
        [
            float(defaults.bag_fixed),
            float(defaults.bag_bet_fraction),
            float(defaults.diamond_multiplier),
            float(defaults.perfect_clear_bonus_fixed),
            float(defaults.perfect_clear_bonus_bet_fraction),
        ],
        dtype=np.float64,
    )
    lower = np.asarray([0.0, 0.0, 1.167, 0.0, 0.0], dtype=np.float64)
    upper = np.asarray([np.inf, np.inf, 1.20, np.inf, np.inf], dtype=np.float64)

    result = scipy_optimize.least_squares(
        lambda params: _predict(params, bets, bags, diamonds, perfect) - payouts,
        start,
        bounds=(lower, upper),
    )
    fitted = cast(FloatArray, np.clip(np.asarray(result.x, dtype=np.float64), lower, upper))

    predicted = _predict(fitted, bets, bags, diamonds, perfect)
    residuals = predicted - payouts
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    mean_payout = float(np.mean(payouts))
    total_variance = float(np.sum((payouts - mean_payout) ** 2))
    r_squared = (
        None if total_variance <= 0.0 else 1.0 - float(np.sum(residuals**2)) / total_variance
    )

    if not bool(result.success):
        warnings.append("least-squares optimizer reported failure; treat the fit as unreliable")
    hits = _bound_hits(fitted, lower, upper)
    if hits:
        warnings.append("fit reached parameter bounds: " + ", ".join(hits))
    if r_squared is None:
        warnings.append("payout variance is zero; R-squared is undefined")
    if mean_payout != 0.0 and rmse > _RESIDUAL_WARNING_SHARE * abs(mean_payout):
        warnings.append(
            f"residual RMSE ({rmse:.2f}) is large relative to mean payout ({mean_payout:.2f})"
        )
    baseline_warning = _payout_baseline_warning(dataset, mean_payout)
    if baseline_warning is not None:
        warnings.append(baseline_warning)

    config = RewardPayoutConfig(
        bag_fixed=Decimal(str(float(fitted[0]))),
        bag_bet_fraction=Decimal(str(float(fitted[1]))),
        diamond_multiplier=Decimal(str(float(fitted[2]))),
        diamond_probability=diamond_probability,
        perfect_clear_bonus_fixed=Decimal(str(float(fitted[3]))),
        perfect_clear_bonus_bet_fraction=Decimal(str(float(fitted[4]))),
    )
    return RewardConfigFit(
        config=config,
        n_obs=len(usable),
        rmse=rmse,
        mae=mae,
        r_squared=r_squared,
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
            f"bag_fixed={reward_config.bag_fixed}, "
            f"bag_bet_fraction={reward_config.bag_bet_fraction}, "
            f"diamond_multiplier={reward_config.diamond_multiplier}, "
            f"perfect_clear_bonus_fixed={reward_config.perfect_clear_bonus_fixed}, "
            f"perfect_clear_bonus_bet_fraction={reward_config.perfect_clear_bonus_bet_fraction}"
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
    "ObservedProfitability",
    "ProfitabilityConfig",
    "RewardConfigFit",
    "SimulatedProfitability",
    "compute_observed_profitability",
    "fit_reward_config",
    "kelly_bet",
    "simulate_profitability",
]
