import math
from decimal import Decimal

import pytest

from niko_sweeper.analytics.stats import (
    bootstrap_ci,
    chi_square_goodness_of_fit,
    describe,
    proportion_ci,
)


def test_describe_known_small_dataset() -> None:
    summary = describe([1, 2, 3, 4])

    assert summary["mean"] == pytest.approx(2.5)
    assert summary["median"] == pytest.approx(2.5)
    assert summary["stdev"] == pytest.approx(math.sqrt(5 / 3))
    assert summary["min"] == 1.0
    assert summary["max"] == 4.0
    assert summary["q25"] == pytest.approx(1.75)
    assert summary["q75"] == pytest.approx(3.25)


def test_describe_accepts_decimal_and_single_value() -> None:
    summary = describe([Decimal("1.5")])

    assert summary["mean"] == 1.5
    assert summary["median"] == 1.5
    assert summary["stdev"] == 0.0
    assert summary["q25"] == 1.5


def test_describe_rejects_empty_and_non_finite() -> None:
    with pytest.raises(ValueError, match="empty"):
        describe([])
    with pytest.raises(ValueError, match="finite"):
        describe([1.0, float("nan")])


def test_bootstrap_ci_is_deterministic_and_brackets_mean() -> None:
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    first = bootstrap_ci(values, n_resamples=500, seed=123)
    second = bootstrap_ci(values, n_resamples=500, seed=123)

    assert first == second
    assert first[0] <= 8.0 <= first[1]


def test_bootstrap_ci_supports_median_and_validates_arguments() -> None:
    values = [1, 2, 3, 4, 5]
    low, high = bootstrap_ci(values, statistic="median", n_resamples=200, seed=1)

    assert low <= 3.0 <= high
    with pytest.raises(ValueError, match="statistic"):
        bootstrap_ci(values, statistic="mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_ci(values, n_resamples=0)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_ci(values, confidence=1.0)


def test_proportion_ci_matches_wilson_interval() -> None:
    low, high = proportion_ci(5, 10)

    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)


def test_proportion_ci_edges_and_validation() -> None:
    assert proportion_ci(0, 10)[0] == 0.0
    assert proportion_ci(10, 10)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="n must be positive"):
        proportion_ci(0, 0)
    with pytest.raises(ValueError, match="between 0 and n"):
        proportion_ci(11, 10)


def test_chi_square_goodness_of_fit_matches_expected_data() -> None:
    result = chi_square_goodness_of_fit([10, 10, 10], [10, 10, 10])

    assert result.statistic == 0.0
    assert result.p_value == pytest.approx(1.0)
    assert result.dof == 2


def test_chi_square_validates_shapes_and_totals() -> None:
    with pytest.raises(ValueError, match="same length"):
        chi_square_goodness_of_fit([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="same total"):
        chi_square_goodness_of_fit([1, 2], [1, 3])
    with pytest.raises(ValueError, match="positive"):
        chi_square_goodness_of_fit([1, 0], [1, 0])
