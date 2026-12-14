"""Scalar kernels for the beta distribution."""

import math

from piko.science._beta import beta_inverse
from piko.science._tails import beta_log_factor, beta_log_tail, beta_tail
from piko.science.stats import _entropy


def entropy(a, b, loc, scale):
    if not (a > 0 and b > 0 and scale > 0) or math.isnan(loc):
        return math.nan
    return _entropy.beta(a, b) + math.log(scale)


def density(x, a, b, loc, scale, *, log):
    if not (a > 0 and b > 0 and scale > 0):
        return math.nan
    z = (x - loc) / scale
    if math.isnan(z):
        return math.nan
    if z < 0 or z > 1:
        return -math.inf if log else 0.0
    if z == 0 or z == 1:
        shape, other = (a, b) if z == 0 else (b, a)
        if shape == 1:
            return math.log(other) - math.log(scale) if log else other / scale
        if shape < 1:
            return math.inf
        return -math.inf if log else 0.0
    value = (
        beta_log_factor(a, b, z)
        - math.log(z)
        - math.log1p(-z)
        - math.log(scale)
    )
    if log:
        return value
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def probability(x, a, b, loc, scale, *, log, upper):
    if not (a > 0 and b > 0 and scale > 0):
        return math.nan
    z = min(max((x - loc) / scale, 0.0), 1.0)
    tail = beta_log_tail if log else beta_tail
    return tail(a, b, z, upper)


def quantile(p, a, b, loc, scale, *, upper):
    if not scale > 0:
        return math.nan
    return loc + scale * beta_inverse(a, b, p, upper)


def moment(a, b, loc, scale, kind):
    if not (a > 0 and b > 0 and scale > 0):
        return math.nan
    n = a + b
    if kind == "m":
        return loc + scale * (a / n)
    if kind == "v":
        return (a / n) * (b / n) / (n + 1) * scale * scale
    if kind == "s":
        return 2 * (b - a) * math.sqrt((n + 1) / (a * b)) / (n + 2)
    return (
        6
        * ((a - b) * (a - b) * (n + 1) / (a * b) - n - 2)
        / ((n + 2) * (n + 3))
    )
