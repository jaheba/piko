"""Scalar F distribution using the beta transform on the smaller side."""

import math

from piko.science._beta import beta_quantiles
from piko.science._tails import (
    beta_log_factor,
    beta_log_tail,
    beta_tail,
    log_beta,
)
from piko.science.stats import _entropy


def entropy(dfn, dfd, loc, scale):
    if not (dfn > 0 and dfd > 0 and scale > 0) or math.isnan(loc):
        return math.nan
    return _entropy.fisher(dfn / 2, dfd / 2) + math.log(scale)


def density(x, dfn, dfd, loc, scale, *, log):
    if not (dfn > 0 and dfd > 0 and scale > 0):
        return math.nan
    z = (x - loc) / scale
    if math.isnan(z):
        return math.nan
    if z < 0 or z == math.inf:
        return -math.inf if log else 0.0
    if z == 0:
        if dfn < 2:
            return math.inf
        if dfn == 2:
            return -math.log(scale) if log else 1 / scale
        return -math.inf if log else 0.0
    ratio = z * (dfn / dfd)
    if ratio == 0 or math.isinf(ratio):
        # z is finite but multiplying by the degrees-of-freedom ratio
        # can overflow or underflow before taking logarithms.
        log_ratio = math.log(z) + math.log(dfn) - math.log(dfd)
        exponent = dfn / 2 if ratio == 0 else -dfd / 2
        factor = exponent * log_ratio - log_beta(dfn / 2, dfd / 2)
    elif ratio < 1:
        factor = beta_log_factor(dfn / 2, dfd / 2, ratio / (1 + ratio))
    else:
        factor = beta_log_factor(dfd / 2, dfn / 2, 1 / (1 + ratio))
    value = factor - math.log(z) - math.log(scale)
    if log:
        return value
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def probability(x, dfn, dfd, loc, scale, *, log, upper):
    if not (dfn > 0 and dfd > 0 and scale > 0):
        return math.nan
    z = max((x - loc) / scale, 0.0)
    ratio = z * (dfn / dfd)
    tail = beta_log_tail if log else beta_tail
    if ratio < 1:
        return tail(dfn / 2, dfd / 2, ratio / (1 + ratio), upper)
    return tail(dfd / 2, dfn / 2, 1 / (1 + ratio), not upper)


def quantile(p, dfn, dfd, loc, scale, *, upper):
    if not (dfn > 0 and dfd > 0 and scale > 0):
        return math.nan
    y, complement = beta_quantiles(dfn / 2, dfd / 2, p, upper)
    if not complement:
        return math.inf
    return loc + scale * (dfd / dfn) * (y / complement)


def moment(n, d, loc, scale, kind):
    if not (n > 0 and d > 0 and scale > 0):
        return math.nan
    if kind == "m":
        return loc + scale * (d / (d - 2)) if d > 2 else math.inf
    if kind == "v":
        if d <= 4:
            return math.inf
        return (
            2
            * (d / (d - 2)) ** 2
            * (n + d - 2)
            / (n * (d - 4))
            * scale
            * scale
        )
    if kind == "s":
        if d <= 6:
            return math.nan
        return (
            (2 * n + d - 2)
            * math.sqrt(8 * (d - 4) / (n * (n + d - 2)))
            / (d - 6)
        )
    if d <= 8:
        return math.nan
    extra = (d - 4) * (d - 2) ** 2 / (n * (n + d - 2))
    return 12 * (5 * d - 22 + extra) / ((d - 6) * (d - 8))
