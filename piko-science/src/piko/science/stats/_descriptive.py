"""Distribution shape, dispersion and order statistics."""

import math
import operator
import sys
from bisect import bisect_left, bisect_right
from statistics import median

from piko.science._axis import Vectors, floats, real_array
from piko.science._center import (
    deviation_scale,
    restore_scale,
    scale_exponent,
    scaled_centered,
)
from piko.science.stats._sample import (
    _check_policy,
    _deviations,
    _mean_error,
    _mean_std,
    _sample,
    reduce_samples,
)

from piko import np


def variation(a, axis=0, nan_policy="propagate", ddof=0, *, keepdims=False):
    """Return standard deviation divided by the signed sample mean."""

    def coefficient(row):
        if ddof > len(row):
            return math.nan
        mean, std, _, _ = _deviations(row, ddof)
        if mean:
            return std / mean
        return math.inf if std > 0 else math.nan

    return reduce_samples(a, axis, nan_policy, keepdims, coefficient)


def moment(
    a, order=1, axis=0, nan_policy="propagate", *, center=None, keepdims=False
):
    """Return a single sample moment about the mean or a scalar center."""
    order = operator.index(order)
    if order < 0:
        raise ValueError("order must be nonnegative")
    if center is not None and not isinstance(center, (int, float)):
        raise NotImplementedError("Expected a scalar center")

    def calculate(row):
        if order == 0:
            return 1.0
        if order == 1 and center is None:
            return 0.0
        if center is None:
            _, delta, exponent = scaled_centered(row)
        else:
            origin = float(center)
            exponent = scale_exponent(max(abs(origin), max(map(abs, row))))
            if exponent:
                origin = math.ldexp(origin, -exponent)
                delta = [math.ldexp(v, -exponent) - origin for v in row]
            else:
                delta = [v - origin for v in row]
        if order == 2:
            value = math.sumprod(delta, delta) / len(row)
        elif order <= 4:
            value = sum(d**order for d in delta) / len(row)
        else:
            return _higher_moment(delta, order, exponent)
        return restore_scale(value, exponent * order)

    return reduce_samples(a, axis, nan_policy, keepdims, calculate)


def _higher_moment(delta, order, exponent):
    # For high powers even ordinary input can overflow before opposite
    # signs cancel. Factor out the largest magnitude before exponentiation.
    largest = max(map(abs, delta))
    if not largest or not math.isfinite(largest):
        return sum(d**order for d in delta) / len(delta)
    if order <= 512:
        # Exact binary scaling puts the largest magnitude in [1, 2).
        shift = math.frexp(largest)[1] - 1
        value = sum(math.ldexp(d, -shift) ** order for d in delta) / len(delta)
        return restore_scale(value, (exponent + shift) * order)
    # For larger orders bound each powered term by one.
    ratio = sum((d / largest) ** order for d in delta) / len(delta)
    if not ratio:
        return ratio
    log_value = math.log(abs(ratio)) + order * (
        math.log(largest) + exponent * math.log(2)
    )
    if log_value > math.log(sys.float_info.max):
        return math.copysign(math.inf, ratio)
    return math.copysign(math.exp(log_value), ratio)


def _shape_moments(mean, delta, bias, degree=None):
    """Reuse the standardized sample for skewness and excess kurtosis."""
    n = len(delta)
    std = deviation_scale(delta, 0)
    if std <= abs(mean) * sys.float_info.epsilon or not math.isfinite(std):
        return math.nan, math.nan
    # Standardize first so the fourth moment of a large finite sample
    # need not fit into a double before cancellation in the ratio.
    standardized = [d / std for d in delta]
    squares = [v * v for v in standardized]
    asymmetry = excess = math.nan
    if degree != 4:
        asymmetry = math.sumprod(standardized, squares) / n
        if not bias and n > 2:
            asymmetry *= math.sqrt(n * (n - 1)) / (n - 2)
    if degree != 3:
        excess = math.sumprod(squares, squares) / n - 3
        if not bias and n > 3:
            excess = (n - 1) * ((n + 1) * excess + 6) / ((n - 2) * (n - 3))
    return asymmetry, excess


def _standardized(row, degree, bias):
    mean, delta, _ = scaled_centered(row)
    return _shape_moments(mean, delta, bias, degree)[degree - 3]


def skew(a, axis=0, bias=True, nan_policy="propagate", *, keepdims=False):
    """Calculate the Fisher-Pearson coefficient of skewness."""
    return reduce_samples(
        a, axis, nan_policy, keepdims, lambda row: _standardized(row, 3, bias)
    )


def kurtosis(
    a,
    axis=0,
    fisher=True,
    bias=True,
    nan_policy="propagate",
    *,
    keepdims=False,
):
    """Calculate excess kurtosis or the unshifted Pearson coefficient."""
    offset = 0 if fisher else 3
    return reduce_samples(
        a,
        axis,
        nan_policy,
        keepdims,
        lambda row: _standardized(row, 4, bias) + offset,
    )


def _percentile(ordered, percentage, method):
    index = (len(ordered) - 1) * (percentage / 100)
    low = math.floor(index)
    high = math.ceil(index)
    if method == "lower" or low == high:
        return ordered[low]
    if method == "higher":
        return ordered[high]
    if method == "nearest":
        return ordered[round(index)]
    fraction = 0.5 if method == "midpoint" else index - low
    return (1 - fraction) * ordered[low] + fraction * ordered[high]


def iqr(
    x,
    axis=None,
    rng=(25, 75),
    scale=1.0,
    nan_policy="propagate",
    interpolation="linear",
    keepdims=False,
):
    """Return the scaled difference between two sample percentiles."""
    low, high = sorted(rng)
    if not 0 <= low <= high <= 100:
        raise ValueError("Percentiles must be between 0 and 100")
    if interpolation not in (
        "lower",
        "higher",
        "nearest",
        "midpoint",
        "linear",
    ):
        raise ValueError("Unsupported interpolation method")
    if scale == "normal":
        scale = 1.3489795003921634
    if not isinstance(scale, (int, float)):
        raise TypeError("Expected a numeric scale or 'normal'")

    def spread(row):
        ordered = sorted(row)
        difference = _percentile(ordered, high, interpolation) - _percentile(
            ordered, low, interpolation
        )
        if not scale:
            return math.copysign(math.inf, scale) if difference else math.nan
        return difference / scale

    return reduce_samples(x, axis, nan_policy, keepdims, spread)


def trim_mean(
    a, proportiontocut, axis=0, *, nan_policy="propagate", keepdims=False
):
    """Average after discarding the specified fraction from each tail."""
    if not 0 <= proportiontocut <= 1:
        raise ValueError("Invalid trim proportion")

    def trimmed(row):
        n = len(row)
        count = int(n * proportiontocut)
        if 2 * count > n:
            raise ValueError("Proportion too big")
        if 2 * count == n:
            return math.nan
        if count:
            row = sorted(row)[count : n - count]
        return sum(row) / len(row)

    return reduce_samples(a, axis, nan_policy, keepdims, trimmed)


def percentileofscore(a, score, kind="rank", nan_policy="propagate"):
    """Find percentile ranks of one or more scores in a reference vector."""
    _check_policy(nan_policy)
    if kind not in ("rank", "weak", "strict", "mean"):
        raise ValueError("kind must be 'rank', 'weak', 'strict' or 'mean'")
    a = real_array(a)
    if a.ndim != 1:
        raise ValueError("Expected a reference vector")
    scores = real_array(score)
    sample = _sample(tuple(a._flat()), nan_policy)
    n = len(sample)
    if scores.size > 1:
        sample = sorted(sample)
    values = []
    for value in scores._flat():
        if math.isnan(value):
            if nan_policy == "raise":
                raise ValueError("The input contains nan values")
            values.append(math.nan)
            continue
        if not n:
            values.append(math.nan)
            continue
        if scores.size == 1:
            left = sum(v < value for v in sample)
            right = left + sample.count(value)
        else:
            left = bisect_left(sample, value)
            right = bisect_right(sample, value)
        if kind == "strict":
            percentile = 100 * left / n
        elif kind == "weak":
            percentile = 100 * right / n
        else:
            percentile = (
                50 * (left + right + (kind == "rank" and left < right)) / n
            )
        values.append(percentile)
    result = floats(values, scores.shape)
    return result if scores.shape else result[()]


def zscore(a, axis=0, ddof=0, nan_policy="propagate"):
    """Standardize each sample using its own mean and standard deviation."""
    _check_policy(nan_policy)

    a = real_array(a)
    epsilon = 2**-23 if a.dtype == "float32" else 2**-52

    def standardize(row):
        sample = _sample(row, nan_policy)
        mean, std, delta, _ = _deviations(sample, ddof)
        if (
            len(sample) <= ddof
            or not std
            or math.isnan(std)
            or std <= abs(mean) * epsilon
        ):
            return [math.nan] * len(row)
        if len(sample) == len(row):
            return [d / std for d in delta]
        valid = iter(delta)
        return [math.nan if math.isnan(v) else next(valid) / std for v in row]

    return Vectors(a, axis).transform(standardize)


def sem(a, axis=0, ddof=1, nan_policy="propagate", *, keepdims=False):
    """Estimate the standard error of the sample mean."""
    _check_policy(nan_policy)
    a = real_array(a)
    vectors = Vectors(a if a.ndim else a.reshape(1), axis)
    values = []
    for row in vectors:
        sample = _sample(row, nan_policy)
        n = len(sample)
        values.append(_mean_error(sample, ddof)[1] if n > 1 else math.nan)
    return vectors.reduced(values, keepdims)


def median_abs_deviation(
    x,
    axis=0,
    center=None,
    scale=1.0,
    nan_policy="propagate",
    *,
    keepdims=False,
):
    """Return the median absolute deviation from the sample median."""
    _check_policy(nan_policy)
    if center is not None:
        raise NotImplementedError(
            "Only the default median center is supported"
        )
    if scale == "normal":
        scale = 0.6744897501960817
    if not isinstance(scale, (int, float)):
        raise TypeError("Expected a numeric scale or 'normal'")
    x = real_array(x)
    vectors = Vectors(x if x.ndim else x.reshape(1), axis)
    values = []
    for row in vectors:
        sample = _sample(row, nan_policy)
        if not sample:
            values.append(math.nan)
            continue
        mid = median(sample)
        mad = median([abs(v - mid) for v in sample])
        values.append(
            mad / scale
            if scale
            else math.copysign(math.inf, scale)
            if mad
            else math.nan
        )
    return vectors.reduced(values, keepdims)


def gzscore(a, *, axis=0, ddof=0, nan_policy="propagate"):
    """Standardize observations after taking their natural logarithms."""
    return zscore(
        np.log(real_array(a)), axis=axis, ddof=ddof, nan_policy=nan_policy
    )


def zmap(scores, compare, axis=0, ddof=0, nan_policy="propagate"):
    """Standardize scores against a separate reference sample."""
    _check_policy(nan_policy)
    if scores is compare:
        return zscore(scores, axis=axis, ddof=ddof, nan_policy=nan_policy)
    scores = real_array(scores)
    rows = Vectors(real_array(compare), axis)
    means, scales = [], []
    for row in rows:
        sample = _sample(row, nan_policy)
        mean, std = _mean_std(sample, ddof)
        means.append(mean)
        scales.append(std if len(sample) > ddof else math.nan)
    return (scores - rows.reduced(means, True)) / rows.reduced(scales, True)
