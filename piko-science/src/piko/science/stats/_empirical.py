"""Empirical distributions and integrals between step functions."""

import math
import sys
import warnings
from bisect import bisect_right
from collections import namedtuple
from itertools import groupby

from piko.science._axis import floats, real_array
from piko.science._special import _ndtri
from piko.science.stats._correlation import _ConfidenceInterval

_ECDFResult = namedtuple("ECDFResult", "cdf sf")


class EmpiricalDistributionFunction:
    """A right-continuous distribution or survival function."""

    def __init__(self, x, p, n, survival):
        self.quantiles = floats(x, (len(x),))
        self.probabilities = floats(p, (len(p),))
        self._n = n
        self._survival = survival

    def evaluate(self, x):
        """Evaluate the step function, including at a jump."""
        x = real_array(x)
        points = self.quantiles._data
        values = self.probabilities._data
        before = float(self._survival)

        def value(t):
            if t == math.inf or math.isnan(t):
                return 1.0 - before
            i = bisect_right(points, t)
            return values[i - 1] if i else before

        return floats(list(map(value, x._flat())), x.shape)

    def confidence_interval(self, confidence_level=0.95, *, method="linear"):
        """Compute pointwise Greenwood bounds with an optional log-log transform."""
        if not 0 <= confidence_level <= 1:
            raise ValueError("Expected a confidence level between 0 and 1")
        if method not in ("linear", "log-log"):
            raise ValueError("Expected 'linear' or 'log-log'")
        z = -_ndtri((1.0 - confidence_level) / 2)
        low, high = [], []
        for p in self.probabilities._flat():
            s = p if self._survival else 1.0 - p
            if not 0 < s < 1:
                lower = upper = math.nan
            elif method == "linear":
                # With no censoring Greenwood's variance reduces to s(1-s)/n.
                delta = z * math.sqrt(s * (1 - s) / self._n)
                lower, upper = max(0.0, s - delta), min(1.0, s + delta)
            else:
                log_s = math.log(s)
                delta = -z * math.sqrt((1 - s) / (self._n * s)) / log_s
                lower = (
                    math.exp(log_s * math.exp(delta))
                    if delta < math.log(sys.float_info.max)
                    else 0.0
                )
                upper = math.exp(log_s * math.exp(-delta))
            low.append(lower if self._survival else 1.0 - upper)
            high.append(upper if self._survival else 1.0 - lower)
        if low and math.isnan(low[-1]):
            warnings.warn(
                "Greenwood bounds are undefined at the last observation",
                RuntimeWarning,
                stacklevel=2,
            )

        def bound(values):
            return EmpiricalDistributionFunction(
                self.quantiles._data, values, self._n, self._survival
            )

        return _ConfidenceInterval(bound(low), bound(high))


def ecdf(sample):
    """Estimate the empirical CDF and survival function of an uncensored sample."""
    a = real_array(sample)
    if a.ndim != 1 or not all(map(math.isfinite, a._flat())):
        raise ValueError("Expected a finite one-dimensional sample")
    n = a.size
    points, cdf, sf = [], [], []
    count = 0
    for v, group in groupby(sorted(map(float, a._flat()))):
        count += sum(1 for _ in group)
        points.append(v)
        cdf.append(count / n)
        sf.append((n - count) / n)
    return _ECDFResult(
        EmpiricalDistributionFunction(points, cdf, n, False),
        EmpiricalDistributionFunction(points, sf, n, True),
    )


def _distribution(values, weights):
    a = real_array(values)
    if a.ndim != 1 or not a.size:
        raise ValueError("Expected a nonempty one-dimensional distribution")
    if weights is None:
        return sorted(a._flat()), None, a.size
    w = real_array(weights)
    if w.shape != a.shape or any(
        v < 0 or not math.isfinite(v) for v in w._flat()
    ):
        raise ValueError("Expected matching, finite, nonnegative weights")
    # Binary floating-point weights have a common power-of-two denominator.
    # Integer masses preserve tiny distances when cumulative sums nearly cancel.
    ordered = sorted(zip(a._flat(), w._flat()))
    den = max(v.as_integer_ratio()[1] for _, v in ordered)
    masses = []
    for _, v in ordered:
        num, d = v.as_integer_ratio()
        masses.append(num * (den // d))
    total = sum(masses)
    if not total or total > den * int(sys.float_info.max):
        raise ValueError("The sum of weights must be positive and finite")
    return [x for x, _ in ordered], masses, total


def _distance(u_values, v_values, u_weights, v_weights, energy):
    u, a, n = _distribution(u_values, u_weights)
    v, b, m = _distribution(v_values, v_weights)
    if not all(map(math.isfinite, u)) or not all(map(math.isfinite, v)):
        if any(map(math.isnan, u)) or any(map(math.isnan, v)):
            return math.nan
        if any(u.count(x) + v.count(x) > 1 for x in (-math.inf, math.inf)):
            return math.nan
    if not energy and a is b is None and n == m:
        # Equal masses couple in sorted order.
        return sum(abs(x - y) for x, y in zip(u, v)) / n

    def integrals():
        # Merge sorted supports, integrating the constant difference
        # on each interval. Equal observations contribute zero width.
        i = j = gap = 0
        total = n * m
        previous = min(u[0], v[0])
        while i < len(u) or j < len(v):
            left = j == len(v) or (i < len(u) and u[i] <= v[j])
            x = u[i] if left else v[j]
            if x != previous:
                p = abs(gap) / total
                yield (x - previous) * p * (p if energy else 1.0)
                previous = x
            if left:
                gap += m if a is None else a[i] * m
                i += 1
            else:
                gap -= n if b is None else b[j] * n
                j += 1

    value = sum(integrals())
    return math.sqrt(2) * math.sqrt(value) if energy else value


def wasserstein_distance(u_values, v_values, u_weights=None, v_weights=None):
    """Compute the 1-Wasserstein distance between two real distributions."""
    return _distance(u_values, v_values, u_weights, v_weights, False)


def energy_distance(u_values, v_values, u_weights=None, v_weights=None):
    """Compute the energy distance between two real distributions."""
    return _distance(u_values, v_values, u_weights, v_weights, True)
