"""Scalar gamma-family kernels, including chi-square and exponential laws."""

import math

from piko.science._tails import (
    gamma_inverse,
    gamma_log_factor,
    gamma_log_tail,
    gamma_tail,
)
from piko.science.stats import _entropy


def entropy(a, loc, scale):
    if not (a > 0 and scale > 0) or math.isnan(loc):
        return math.nan
    return _entropy.gamma(a) + math.log(scale)


def density(x, a, loc, scale, *, log):
    if not (a > 0 and scale > 0):
        return math.nan
    z = (x - loc) / scale
    if math.isnan(z):
        return math.nan
    if z < 0 or z == math.inf:
        return -math.inf if log else 0.0
    if a == 1:
        value = -z
    elif z == 0:
        value = math.inf if a < 1 else -math.inf
    else:
        value = gamma_log_factor(a, z) - math.log(z)
    value -= math.log(scale)
    if log:
        return value
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def probability(x, a, loc, scale, *, log, upper):
    if not (a > 0 and scale > 0):
        return math.nan
    z = max((x - loc) / scale, 0.0)
    if log:
        return gamma_log_tail(a, z, upper)
    return gamma_tail(a, z, upper)


def quantile(p, a, loc, scale, *, upper):
    if not (a > 0 and scale > 0):
        return math.nan
    return loc + scale * gamma_inverse(a, p, upper)


def moment(a, loc, scale, kind):
    if not (a > 0 and scale > 0):
        return math.nan
    if kind == "m":
        return loc + a * scale
    if kind == "v":
        return a * scale * scale
    if kind == "s":
        return 2 / math.sqrt(a)
    return 6 / a
