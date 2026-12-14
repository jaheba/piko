"""Paired statistics with two-sided and directional tests."""

import math
from collections import namedtuple
from statistics import NormalDist

from piko.science._axis import floats, paired_sample, paired_vectors
from piko.science._center import restore_scale, scaled_centered
from piko.science._probability import correlation_pvalue

_ConfidenceInterval = namedtuple("ConfidenceInterval", "low high")


class PearsonRResult(namedtuple("PearsonRResult", "statistic pvalue")):
    """Pearson correlation and the probability under the null hypothesis."""

    def confidence_interval(self, confidence_level=0.95, method=None):
        """Estimate a Fisher-transformed interval for each correlation."""
        if method is not None:
            raise NotImplementedError("Resampling methods are not supported")
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between zero and one")
        alpha = 1 - confidence_level
        if self._alternative == "two-sided":
            alpha /= 2
        if self._n > 3:
            delta = -NormalDist().inv_cdf(alpha) / math.sqrt(self._n - 3)

        def interval(r):
            if self._n <= 3:
                return -1.0, 1.0
            z = math.atanh(r) if abs(r) != 1 else math.copysign(math.inf, r)
            low = -1.0 if self._alternative == "less" else math.tanh(z - delta)
            high = (
                1.0 if self._alternative == "greater" else math.tanh(z + delta)
            )
            return low, high

        if not self._outer:
            return _ConfidenceInterval(*interval(self.statistic))
        lows, highs = [], []
        for r in self.statistic._flat():
            low, high = interval(r)
            lows.append(low)
            highs.append(high)
        return _ConfidenceInterval(
            floats(lows, self._outer), floats(highs, self._outer)
        )


class LinregressResult(
    namedtuple("LinregressResult", "slope intercept rvalue pvalue stderr")
):
    """Regression estimates with intercept_stderr in addition to five tuple fields."""


def _alternative(value):
    if value not in ("two-sided", "less", "greater"):
        raise ValueError(
            "alternative must be 'two-sided', 'less' or 'greater'"
        )


def _center(row):
    mean, deviations, exponent = scaled_centered(row)
    return mean, deviations, math.sumprod(deviations, deviations), exponent


def _coefficient(xx, yy, xy):
    # scaled_centered keeps each sum of squares in range. For a very
    # small spread the product can still underflow, so root separately.
    product = xx * yy
    norm = (
        math.sqrt(product)
        if product >= 1e-300 and math.isfinite(product)
        else math.sqrt(xx) * math.sqrt(yy)
    )
    return max(-1.0, min(1.0, xy / norm))


def _pearson(x, y):
    mx, dx, xx, _ = _center(x)
    my, dy, yy, _ = _center(y)
    if not xx or not yy or not math.isfinite(mx) or not math.isfinite(my):
        return math.nan
    return _coefficient(xx, yy, math.sumprod(dx, dy))


def pearsonr(x, y, *, alternative="two-sided", method=None, axis=0):
    """Compute the Pearson coefficient and its exact null probability."""
    _alternative(alternative)
    if method is not None:
        raise NotImplementedError("Resampling methods are not supported")
    xs, ys = paired_vectors(x, y, axis)
    n = xs.length
    if n < 2:
        raise ValueError("Samples must contain at least two observations")
    coefficients, probabilities = [], []
    for left, right in zip(xs, ys, strict=True):
        r = _pearson(left, right)
        if n == 2 and math.isfinite(r):
            r, p = float(round(r)), 1.0
        else:
            p = correlation_pvalue(r, n, alternative)
        coefficients.append(r)
        probabilities.append(p)
    result = PearsonRResult(
        xs.reduced(coefficients), xs.reduced(probabilities)
    )
    result._alternative = alternative
    result._n, result._outer = n, xs.outer
    return result


def _regress(x, y, alternative):
    n = len(x)
    if n < 2:
        return (math.nan,) * 6
    mx, dx, xx, ex = _center(x)
    my, dy, yy, ey = _center(y)
    if not xx or not math.isfinite(mx) or not math.isfinite(my):
        return (math.nan,) * 6
    if not yy:
        return (0.0, restore_scale(my, ey)) + (math.nan,) * 4
    xy = math.sumprod(dx, dy)
    slope = xy / xx
    r = _coefficient(xx, yy, xy)
    nx, ny = math.sqrt(xx), math.sqrt(yy)
    intercept = math.fma(-slope, mx, my)
    pvalue = correlation_pvalue(r, n, alternative, regression=True)
    stderr = math.sqrt((1 - r * r) / (n - 2)) * ny / nx if n > 2 else math.nan
    return (
        restore_scale(slope, ey - ex),
        restore_scale(intercept, ey),
        r,
        pvalue,
        restore_scale(stderr, ey - ex),
        restore_scale(stderr * math.hypot(mx, nx / math.sqrt(n)), ey),
    )


def linregress(
    x,
    y,
    alternative="two-sided",
    *,
    axis=0,
    nan_policy="propagate",
    keepdims=False,
):
    """Fit a least-squares line and test the slope against zero."""
    _alternative(alternative)
    if nan_policy not in ("omit", "raise", "propagate"):
        raise ValueError("Invalid nan_policy")
    xs, ys = paired_vectors(x, y, axis)
    columns = [[] for _ in range(6)]
    for left, right in zip(xs, ys, strict=True):
        left, right = paired_sample(left, right, nan_policy)
        for col, value in zip(
            columns, _regress(left, right, alternative), strict=True
        ):
            col.append(value)
    *fields, error = [xs.reduced(c, keepdims) for c in columns]
    result = LinregressResult(*fields)
    result.intercept_stderr = error
    return result
