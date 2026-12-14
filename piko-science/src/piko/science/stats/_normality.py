"""Tests based on the standardized third and fourth sample moments."""

import math
from collections import namedtuple

from piko.science._axis import Reduction, real_array
from piko.science._center import scaled_centered
from piko.science.stats._correlation import _alternative
from piko.science.stats._descriptive import _shape_moments
from piko.science.stats._rank_tests import _normal
from piko.science.stats._sample import _check_policy, _sample

_Skew = namedtuple("SkewtestResult", "statistic pvalue")
_Kurtosis = namedtuple("KurtosistestResult", "statistic pvalue")
_Normal = namedtuple("NormaltestResult", "statistic pvalue")
_JarqueBera = namedtuple("SignificanceResult", "statistic pvalue")


def _skew_z(value, n):
    # D'Agostino's transformation of the sample skewness.
    y = value * math.sqrt((n + 1) * (n + 3) / (6 * (n - 2)))
    beta = (
        3
        * (n * n + 27 * n - 70)
        * (n + 1)
        * (n + 3)
        / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
    )
    w2 = math.sqrt(2 * (beta - 1)) - 1
    alpha = math.sqrt(2 / (w2 - 1))
    # SciPy substitutes one at exactly zero before the logarithmic transform.
    return math.asinh((y or 1.0) / alpha) / math.sqrt(0.5 * math.log(w2))


def _kurtosis_z(excess, n):
    # Anscombe and Glynn's signed cube root transform of Pearson kurtosis.
    variance = 24 * n * (n - 2) * (n - 3) / ((n + 1) ** 2 * (n + 3) * (n + 5))
    x = (excess + 3 - 3 * (n - 1) / (n + 1)) / math.sqrt(variance)
    r = (
        6
        * (n * n - 5 * n + 2)
        / ((n + 7) * (n + 9))
        * math.sqrt(6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)))
    )
    a = 6 + 8 / r * (2 / r + math.hypot(1.0, 2 / r))
    divisor = 1 + x * math.sqrt(2 / (a - 4))
    if not divisor:
        return math.nan
    return (1 - 2 / (9 * a) - math.cbrt((1 - 2 / a) / divisor)) / math.sqrt(
        2 / (9 * a)
    )


def _test(a, axis, policy, keepdims, result, minimum, alternative="two-sided"):
    _check_policy(policy)
    _alternative(alternative)
    a = real_array(a)
    reductions = Reduction(a if a.ndim else a.reshape(1), axis)
    statistics, probabilities = [], []
    degree = 3 if result is _Skew else 4 if result is _Kurtosis else None
    for row in reductions:
        sample = _sample(row, policy)
        n = len(sample)
        if n < minimum:
            statistic = probability = math.nan
        else:
            mean, delta, _ = scaled_centered(sample)
            skew, excess = _shape_moments(mean, delta, True, degree)
            if result is _Skew:
                statistic = _skew_z(skew, n)
                probability = _normal(statistic, alternative)
            elif result is _Kurtosis:
                statistic = _kurtosis_z(excess, n)
                probability = _normal(statistic, alternative)
            else:
                if result is _Normal:
                    statistic = (
                        _skew_z(skew, n) ** 2 + _kurtosis_z(excess, n) ** 2
                    )
                else:
                    statistic = n * (skew**2 + excess**2 / 4) / 6
                # Both omnibus statistics use a chi-square(2) survival tail.
                probability = math.exp(-statistic / 2)
        statistics.append(statistic)
        probabilities.append(probability)
    return result(
        reductions.reduced(statistics, keepdims),
        reductions.reduced(probabilities, keepdims),
    )


def skewtest(
    a,
    axis=0,
    nan_policy="propagate",
    alternative="two-sided",
    *,
    keepdims=False,
):
    """Test normal-population skewness with at least eight observations."""
    return _test(a, axis, nan_policy, keepdims, _Skew, 8, alternative)


def kurtosistest(
    a,
    axis=0,
    nan_policy="propagate",
    alternative="two-sided",
    *,
    keepdims=False,
):
    """Test normal-population kurtosis with at least five observations."""
    return _test(a, axis, nan_policy, keepdims, _Kurtosis, 5, alternative)


def normaltest(a, axis=0, nan_policy="propagate", *, keepdims=False):
    """Combine the skewness and kurtosis tests in the D'Agostino-Pearson statistic."""
    return _test(a, axis, nan_policy, keepdims, _Normal, 8)


def jarque_bera(x, *, axis=None, nan_policy="propagate", keepdims=False):
    """Return the Jarque-Bera statistic and asymptotic chi-square p-value."""
    return _test(x, axis, nan_policy, keepdims, _JarqueBera, 2)
