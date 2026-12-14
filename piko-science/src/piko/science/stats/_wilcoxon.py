"""Signed-rank tests with exact subset counts and tie-aware normal tails."""

import math
from collections import namedtuple
from functools import lru_cache

from piko.science._axis import Vectors, paired_vectors, real_array
from piko.science.stats._correlation import _alternative
from piko.science.stats._rank import _ranks
from piko.science.stats._rank_tests import _normal
from piko.science.stats._sample import _check_policy, _sample


class WilcoxonResult(namedtuple("WilcoxonResult", "statistic pvalue")):
    """Signed rank and probability, with a z-statistic for the normal method."""


def _subset_tail(weights, n, k):
    if k < 0:
        return 0.0
    if n == 0:
        return 1.0
    # Coefficients of product(1 + q**rank) count subsets. Pack them in
    # n+1 bit fields so no carries are possible (at most 2**n outcomes).
    # Reducing modulo base-1 sums the retained coefficients exactly.
    bits = n + 1
    mask = (1 << (bits * (k + 1))) - 1
    counts = 1
    for rank in weights:
        if rank <= k:
            counts = (counts + (counts << (bits * rank))) & mask
    return (counts % ((1 << bits) - 1)) / (1 << n)


@lru_cache(maxsize=256)
def _exact(n, k):
    total = n * (n + 1) // 2
    if k >= total:
        return 1.0
    if 2 * k > total:
        return 1.0 - _exact(n, total - k - 1)
    return _subset_tail(range(1, min(n, k) + 1), n, k)


def _signed(row, zero_method, correction, alternative, method):
    if not row:
        return math.nan, math.nan, math.nan
    length = len(row)
    zeros = row.count(0)
    if zeros and zero_method == "wilcox":
        row = [v for v in row if v]
    magnitudes = list(map(abs, row))
    ranks = _ranks(magnitudes, "average", "propagate")
    plus = sum(r for v, r in zip(row, ranks) if v > 0)
    minus = sum(r for v, r in zip(row, ranks) if v < 0)
    if method == "auto":
        if zeros or len(set(magnitudes)) != length:
            method = "permutation" if length <= 13 else "asymptotic"
        else:
            method = "exact" if length <= 50 else "asymptotic"
    offset = zeros * (zeros + 1) / 4 if zero_method == "zsplit" else 0.0
    stat = (
        min(plus, minus) + offset
        if alternative == "two-sided"
        else plus + offset
    )
    z = math.nan
    if method == "asymptotic":
        # Independent sign flips give variance sum(rank**2)/4. Average
        # ranks incorporate ties. Pratt excludes zero ranks from variance.
        if zeros and zero_method == "pratt":
            ranks = [r for r, v in zip(ranks, row) if v]
        scale = math.sqrt(math.sumprod(ranks, ranks))
        delta = plus - minus
        if correction:
            direction = (
                (delta > 0) - (delta < 0)
                if alternative == "two-sided"
                else 1
                if alternative == "greater"
                else -1
            )
            delta -= direction
        if scale:
            z = delta / scale
        prob = _normal(z, alternative)
        if alternative == "two-sided":
            z = -abs(z)
    else:
        if method == "permutation":
            # Average ranks have denominator at most two. The zero split
            # is constant over permutations and cancels in the comparison.
            weights = [int(2 * r) for v, r in zip(row, ranks) if v]
            left = _subset_tail(weights, len(weights), int(2 * plus))
            right = _subset_tail(weights, len(weights), int(2 * minus))
        else:
            # The requested untied null distribution is integral. Round
            # fractional observed ranks outwards for inclusive tails.
            n = len(row)
            left = _exact(n, math.ceil(plus + offset))
            right = _exact(n, n * (n + 1) // 2 - math.floor(plus + offset))
        prob = (
            min(1.0, 2 * min(left, right))
            if alternative == "two-sided"
            else left
            if alternative == "less"
            else right
        )
    return float(stat), prob, z


def wilcoxon(
    x,
    y=None,
    zero_method="wilcox",
    correction=False,
    alternative="two-sided",
    method="auto",
    *,
    axis=0,
    nan_policy="propagate",
    keepdims=False,
):
    """Test paired differences using Wilcoxon signed ranks."""
    _alternative(alternative)
    _check_policy(nan_policy)
    if zero_method not in ("wilcox", "pratt", "zsplit"):
        raise ValueError("Invalid zero handling method")
    if method == "approx":
        method = "asymptotic"
    if method not in ("auto", "exact", "asymptotic"):
        raise ValueError("Invalid signed-rank method")
    if y is None:
        template = Vectors(real_array(x), axis)
        rows = iter(template)
    else:
        template, other = paired_vectors(x, y, axis)
        rows = (
            [a - b for a, b in zip(u, v)]
            for u, v in zip(template, other, strict=True)
        )
    template.dtype = "float64"
    values, probabilities, zscores = [], [], []
    for row in rows:
        row = _sample(row, nan_policy)
        value, prob, z = _signed(
            row, zero_method, correction, alternative, method
        )
        values.append(value)
        probabilities.append(prob)
        zscores.append(z)
    result = WilcoxonResult(
        template.reduced(values, keepdims),
        template.reduced(probabilities, keepdims),
    )
    if method == "asymptotic":
        result.zstatistic = template.reduced(zscores, keepdims)
    return result
