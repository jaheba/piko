"""Scalar kernels for Student's t and its normal limit."""

import math

from piko.science._probability import (
    _log_normalizer,
    student_isf,
    student_pvalue,
)
from piko.science._special import _log_ndtr, _ndtr, _ndtri
from piko.science.stats import _entropy


def entropy(df, loc, scale):
    if not (df > 0 and scale > 0) or math.isnan(loc):
        return math.nan
    return _entropy.student(df) + math.log(scale)


def density(x, df, loc, scale, *, log):
    if not (df > 0 and scale > 0):
        return math.nan
    z = (x - loc) / scale
    if df == math.inf:
        logpdf = -0.5 * z * z - 0.5 * math.log(2 * math.pi)
    else:
        normalizer = _log_normalizer(df / 2) - 0.5 * math.log(df)
        scaled = abs(z) / math.sqrt(df)
        term = (
            math.log1p(scaled * scaled)
            if scaled < 1e150
            else 2 * math.log(scaled)
        )
        logpdf = normalizer - (df + 1) / 2 * term
    return logpdf - math.log(scale) if log else math.exp(logpdf) / scale


def probability(x, df, loc, scale, *, log, upper):
    if not (df > 0 and scale > 0):
        return math.nan
    z = (loc - x if upper else x - loc) / scale
    if df == math.inf:
        return _log_ndtr(z) if log else _ndtr(z)
    if not log:
        return student_pvalue(z, df, "less")
    if z > 0:
        return math.log1p(-student_pvalue(z, df, "greater"))
    tail = student_pvalue(z, df, "less")
    return math.log(tail) if tail else -math.inf


def quantile(p, df, loc, scale, *, upper):
    if not (df > 0 and scale > 0 and 0 <= p <= 1):
        return math.nan
    value = _ndtri(p) if df == math.inf else -student_isf(p, df)
    return loc + (-value if upper else value) * scale


def moment(df, loc, scale, kind):
    if not (df > 0 and scale > 0):
        return math.nan
    if kind == "m":
        return float(loc) if df > 1 else math.inf
    if kind == "v":
        if df <= 1:
            return math.nan
        if df <= 2:
            return math.inf
        return float(scale) ** 2 * (1.0 if df == math.inf else df / (df - 2))
    if kind == "s":
        return 0.0 if df > 3 else math.nan
    if df <= 2:
        return math.nan
    return 6 / (df - 4) if df > 4 else math.inf
