"""Scalar F distribution using the beta transform on the smaller side."""

import math
import sys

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


def _log_normalizer(a, b):
    # a * B(a, 1) is exactly one, even for very small a.
    return 0.0 if b == 1 else math.log(a) + log_beta(a, b)


def probability(x, dfn, dfd, loc, scale, *, log, upper):
    if not (dfn > 0 and dfd > 0 and scale > 0):
        return math.nan
    tail = beta_log_tail if log else beta_tail
    delta = max(x - loc, 0.0)
    ratio = (delta / scale) * (dfn / dfd)
    if (
        ratio < sys.float_info.min or math.isinf(ratio)
    ) and 0 < delta < math.inf:
        # The beta coordinate may be unrepresentable even when its
        # probability is well within range. Work on the smaller side.
        exponent = (
            math.log(delta) - math.log(scale) + math.log(dfn) - math.log(dfd)
        )
        a, b = dfn / 2, dfd / 2
        if exponent > 0:
            a, b, upper, exponent = b, a, not upper, -exponent
        if exponent < math.log(sys.float_info.min):
            # I_x(a,b) ~ x**a / (a B(a,b)) as x tends to zero.
            value = min(a * exponent - _log_normalizer(a, b), 0.0)
            if not upper:
                return value if log else math.exp(value)
            if value == 0:
                return -math.inf if log else 0.0
            complement = -math.expm1(value)
            if log:
                return (
                    math.log1p(-math.exp(value))
                    if value < -0.5
                    else math.log(complement)
                )
            return complement
        ratio = math.exp(exponent)
        return tail(a, b, ratio / (1 + ratio), upper)
    if ratio < 1:
        return tail(dfn / 2, dfd / 2, ratio / (1 + ratio), upper)
    return tail(dfd / 2, dfn / 2, 1 / (1 + ratio), not upper)


def quantile(p, dfn, dfd, loc, scale, *, upper):
    if not (dfn > 0 and dfd > 0 and scale > 0):
        return math.nan
    y, complement = beta_quantiles(dfn / 2, dfd / 2, p, upper)
    if 0 < p < 1 and min(y, complement) < sys.float_info.min:
        # Invert the small beta tail before applying the scale. The
        # unscaled quantile may itself lie outside the float range.
        a, b = dfn / 2, dfd / 2
        if y > complement:
            a, b, upper = b, a, not upper
        target = math.log1p(-p) if upper else math.log(p)
        exponent = (target + _log_normalizer(a, b)) / a
        if y > complement:
            exponent = -exponent
    else:
        if not complement:
            return math.inf
        value = scale * (dfd / dfn) * (y / complement)
        if not y or 0 < value < math.inf:
            return loc + value
        exponent = math.log(y) - math.log(complement)
    try:
        return loc + math.exp(
            math.log(scale) + math.log(dfd) - math.log(dfn) + exponent
        )
    except OverflowError:
        return math.inf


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
