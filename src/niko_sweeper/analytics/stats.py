"""Reusable descriptive and inferential statistics for analytics reports.

These helpers accept ``Decimal`` or ``float`` inputs and return ``float`` results. They are
for reporting and hypothesis tests; monetary records themselves remain ``Decimal`` elsewhere.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats  # type: ignore[import-untyped]

Statistic = Literal["mean", "median"]
_VALID_STATISTICS: frozenset[str] = frozenset({"mean", "median"})


def _as_float_array(values: Sequence[Decimal | float]) -> np.ndarray:
    if not values:
        raise ValueError("values must not be empty")
    array = np.asarray([float(value) for value in values], dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("values must be finite")
    return array


def describe(values: Sequence[Decimal | float]) -> dict[str, float]:
    """Return mean, median, sample standard deviation, range, and quartiles.

    The standard deviation uses Bessel's correction (``ddof=1``) and is reported as 0.0 for a
    single value. Quartiles use NumPy's linear interpolation.

    Raises:
        ValueError: If ``values`` is empty or contains non-finite numbers.
    """
    array = _as_float_array(values)
    q25, q75 = np.percentile(array, [25.0, 75.0])
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "stdev": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "q25": float(q25),
        "q75": float(q75),
    }


def bootstrap_ci(
    values: Sequence[Decimal | float],
    statistic: Statistic = "mean",
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Return a seeded percentile-bootstrap confidence interval for a location statistic.

    Raises:
        ValueError: If inputs are empty, non-finite, have an invalid statistic name, a
            non-positive resample count, or a confidence outside ``(0, 1)``.
    """
    if statistic not in _VALID_STATISTICS:
        raise ValueError(f"statistic must be one of {sorted(_VALID_STATISTICS)}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    array = _as_float_array(values)
    rng = np.random.default_rng(seed % (2**64))
    indices = rng.integers(0, len(array), size=(n_resamples, len(array)))
    samples = array[indices]
    resampled = samples.mean(axis=1) if statistic == "mean" else np.median(samples, axis=1)

    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(resampled, [alpha * 100.0, (1.0 - alpha) * 100.0])
    return float(low), float(high)


def proportion_ci(
    successes: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return the Wilson score confidence interval for a binomial proportion.

    Raises:
        ValueError: If ``n`` is not positive, ``successes`` is outside ``0..n``, or
            ``confidence`` is outside ``(0, 1)``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    z = float(scipy_stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    proportion = successes / n
    denominator = 1.0 + z * z / n
    center = (proportion + z * z / (2.0 * n)) / denominator
    margin = (
        z * math.sqrt(proportion * (1.0 - proportion) / n + z * z / (4.0 * n * n)) / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


class ChiSquareResult(BaseModel):
    """Result of a chi-square goodness-of-fit test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statistic: float = Field(ge=0.0)
    p_value: float = Field(ge=0.0, le=1.0)
    dof: int = Field(ge=0)


def chi_square_goodness_of_fit(
    observed: Sequence[float],
    expected: Sequence[float],
) -> ChiSquareResult:
    """Wrap SciPy's chi-square goodness-of-fit test with explicit input validation.

    Raises:
        ValueError: If the samples are empty, have different lengths, contain negatives or
            non-positive expected counts, or do not sum to the same total.
    """
    observed_values = [float(value) for value in observed]
    expected_values = [float(value) for value in expected]
    if not observed_values or not expected_values:
        raise ValueError("observed and expected must not be empty")
    if len(observed_values) != len(expected_values):
        raise ValueError("observed and expected must have the same length")
    if any(value < 0.0 for value in observed_values):
        raise ValueError("observed counts must be non-negative")
    if any(value <= 0.0 for value in expected_values):
        raise ValueError("expected counts must be positive")
    if not math.isclose(
        sum(observed_values),
        sum(expected_values),
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError("observed and expected must sum to the same total")

    result = scipy_stats.chisquare(observed_values, expected_values)
    return ChiSquareResult(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        dof=len(observed_values) - 1,
    )


__all__ = [
    "ChiSquareResult",
    "bootstrap_ci",
    "chi_square_goodness_of_fit",
    "describe",
    "proportion_ci",
]
