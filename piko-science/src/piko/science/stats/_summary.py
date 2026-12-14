"""Sample summaries, univariate cumulants and frequency counts."""

import math
import operator
from collections import Counter, namedtuple

from piko.np._array import _result
from piko.science._axis import Reduction, Vectors, real_array
from piko.science._center import (
    deviation_scale,
    restore_scale,
    scaled_centered,
)
from piko.science.stats._descriptive import _shape_moments
from piko.science.stats._sample import _check_policy, _sample

_Describe = namedtuple(
    "DescribeResult", "nobs minmax mean variance skewness kurtosis"
)
_Mode = namedtuple("ModeResult", "mode count")


def describe(a, axis=0, ddof=1, bias=True, nan_policy="propagate"):
    """Summarize sample count, range, mean, variance, skewness and excess kurtosis."""
    _check_policy(nan_policy)
    a = real_array(a)
    if not a.size:
        raise ValueError("The input must not be empty")
    vectors = Vectors(a if a.ndim else a.reshape(1), axis)
    counts, lows, highs, means, variances, skews, excesses = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    omit = nan_policy == "omit" and any(map(math.isnan, a._flat()))
    for row in vectors:
        sample = _sample(row, nan_policy)
        n = len(sample)
        counts.append(n)
        if not n:
            low = high = mean = variance = asymmetry = excess = math.nan
        else:
            low, high = min(sample), max(sample)
            mean, delta, exponent = scaled_centered(sample)
            std = deviation_scale(delta, ddof)
            variance = restore_scale(std * std, 2 * exponent)
            asymmetry, excess = _shape_moments(mean, delta, bias)
            mean = restore_scale(mean, exponent)
            if omit and low == high:
                asymmetry, excess = 0.0, -3.0
        lows.append(low)
        highs.append(high)
        means.append(mean)
        variances.append(variance)
        skews.append(asymmetry)
        excesses.append(excess)
    shape = vectors.outer
    nobs = _result(counts, shape, "int64") if omit else vectors.length
    minmax = (_result(lows, shape, a.dtype), _result(highs, shape, a.dtype))
    return _Describe(
        nobs,
        minmax,
        *(vectors.reduced(v) for v in (means, variances, skews, excesses)),
    )


def mode(a, axis=0, nan_policy="propagate", keepdims=False):
    """Return the smallest most-frequent value and its frequency."""
    _check_policy(nan_policy)
    a = real_array(a)
    reduction = Reduction(a if a.ndim else a.reshape(1), axis)
    modes, counts = [], []
    for row in reduction:
        missing = 0
        if a.dtype.kind == "f":
            missing = sum(map(math.isnan, row))
        if missing:
            if nan_policy == "raise":
                raise ValueError("The input contains nan values")
            row = [v for v in row if not math.isnan(v)]
        frequencies = Counter(row)
        count = max(frequencies.values(), default=0)
        if nan_policy == "propagate" and missing > count:
            modes.append(math.nan)
            counts.append(missing)
        else:
            modes.append(
                min(
                    (v for v, n in frequencies.items() if n == count),
                    default=math.nan,
                )
            )
            counts.append(count)
    shape = reduction.keepdims if keepdims else reduction.outer
    dtype = a.dtype if reduction.length else "float64"
    return _Mode(
        _result(modes, shape, dtype),
        _result(counts, shape, "int64" if reduction.length else "float64"),
    )


def _cumulant(row, order, variance):
    n = len(row)
    if n < (2 * order if variance else order):
        return math.nan
    mean, delta, exponent = scaled_centered(row)
    if order == 1 and not variance:
        return restore_scale(mean, exponent)
    value = _centered_cumulant(delta, order, variance)
    return restore_scale(value, exponent * order * (2 if variance else 1))


def _centered_cumulant(delta, order, variance):
    n = len(delta)
    squares = [v * v for v in delta]
    s2 = sum(squares)
    k2 = s2 / (n - 1)
    if variance and order == 1:
        return k2 / n
    if order == 2 and not variance:
        return k2
    if order == 3:
        return n * math.sumprod(delta, squares) / ((n - 1) * (n - 2))
    s4 = math.sumprod(squares, squares)
    k4 = (n * (n + 1) * s4 - 3 * (n - 1) * s2 * s2) / (
        (n - 1) * (n - 2) * (n - 3)
    )
    if variance:
        return (2 * n * k2 * k2 + (n - 1) * k4) / (n * (n + 1))
    return k4


def _kstat(data, n, axis, nan_policy, keepdims, variance):
    _check_policy(nan_policy)
    n = operator.index(n)
    if not 1 <= n <= (2 if variance else 4):
        raise ValueError("Unsupported cumulant order")
    a = real_array(data)
    reductions = Reduction(a if a.ndim else a.reshape(1), axis)
    values = [
        float(_cumulant(_sample(row, nan_policy), n, variance))
        for row in reductions
    ]
    return reductions.reduced(values, keepdims)


def kstat(data, n=2, *, axis=None, nan_policy="propagate", keepdims=False):
    """Estimate a cumulant of order one through four without bias."""
    return _kstat(data, n, axis, nan_policy, keepdims, False)


def kstatvar(data, n=2, *, axis=None, nan_policy="propagate", keepdims=False):
    """Estimate the variance of the first or second k-statistic."""
    return _kstat(data, n, axis, nan_policy, keepdims, True)
