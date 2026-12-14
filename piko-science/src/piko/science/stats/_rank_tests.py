"""Nonparametric tests for independent groups."""

import math
from collections import Counter, namedtuple
from itertools import chain

from piko.science._axis import independent_vectors, real_array
from piko.science._tails import gamma_tail
from piko.science.stats._correlation import _alternative
from piko.science.stats._rank import _ranks
from piko.science.stats._sample import compare_groups

_RankSum = namedtuple("RanksumsResult", "statistic pvalue")
_MannWhitney = namedtuple("MannwhitneyuResult", "statistic pvalue")
_Kruskal = namedtuple("KruskalResult", "statistic pvalue")


def _ties(values):
    return sum(
        t * (t - 1) * (t + 1) for t in Counter(values).values() if t > 1
    )


def tiecorrect(rankvals):
    """Return the rank variance correction for groups of tied ranks."""
    values = real_array(rankvals)
    if values.ndim != 1:
        raise ValueError("Expected a rank vector")
    n = values.size
    return 1.0 if n < 2 else 1 - _ties(values._flat()) / (n**3 - n)


def _normal(z, alternative):
    if alternative == "two-sided":
        return math.erfc(abs(z) / math.sqrt(2))
    if alternative == "less":
        z = -z
    return 0.5 * math.erfc(z / math.sqrt(2))


def _u(groups):
    left, right = groups
    n, m = len(left), len(right)
    ranks = _ranks([*left, *right], "average", "propagate")
    u = sum(ranks[:n]) - n * (n + 1) / 2
    return n, m, u, ranks


def ranksums(
    x,
    y,
    alternative="two-sided",
    *,
    axis=0,
    nan_policy="propagate",
    keepdims=False,
):
    """Return the standardized Wilcoxon rank sum without tie adjustment."""
    _alternative(alternative)

    def calculate(groups):
        n, m, u, _ = _u(groups)
        z = (u - n * m / 2) / math.sqrt(n * m * (n + m + 1) / 12)
        return z, _normal(z, alternative)

    return compare_groups(
        (x, y), axis, nan_policy, keepdims, calculate, _RankSum
    )


def _lower_tail(m, n, k):
    # The coefficient of q**u in the Gaussian binomial gives the number
    # of rank arrangements with U=u. Divide by (1-q**i) in ascending
    # order and multiply by (1-q**(n+i)) in descending order, truncating
    # the polynomial after the requested tail. Counts stay exact integers.
    if k < 0:
        return 0.0
    if m == 1:
        return (k + 1) / (n + 1)
    counts = [1] + [0] * k
    for i in range(1, min(m, k) + 1):
        for j in range(i, k + 1):
            counts[j] += counts[j - i]
        offset = n + i
        for j in range(k, offset - 1, -1):
            counts[j] -= counts[j - offset]
    return sum(counts) / math.comb(m + n, m)


def _exact(m, n, u):
    # Inclusive upper tail, reflected about the midpoint to limit storage.
    if m > n:
        m, n = n, m
    k = int(u)
    if 2 * k <= m * n:
        return 1 - _lower_tail(m, n, k - 1)
    return _lower_tail(m, n, m * n - k)


def _batch_method(x, y, axis):
    # SciPy vectorizes tie detection across a complete batch. Missing
    # values instead trigger a separate method choice for each slice.
    left, right = independent_vectors((x, y), axis)
    if min(left.length, right.length) > 8 or math.prod(left.outer) <= 1:
        return "auto"
    if any(map(math.isnan, x._flat())) or any(map(math.isnan, y._flat())):
        return "auto"
    size = left.length + right.length
    for a, b in zip(left, right, strict=True):
        if len(set(chain(a, b))) < size:
            return "asymptotic"
    return "exact"


def mannwhitneyu(
    x,
    y,
    use_continuity=True,
    alternative="two-sided",
    axis=0,
    method="auto",
    *,
    nan_policy="propagate",
    keepdims=False,
):
    """Compare two independent samples with the Mann-Whitney U test."""
    _alternative(alternative)
    if method not in ("auto", "exact", "asymptotic"):
        raise ValueError("Expected 'auto', 'exact' or 'asymptotic'")
    if method == "auto":
        x, y = real_array(x), real_array(y)
        method = _batch_method(x, y, axis)
    if use_continuity not in (False, True):
        raise ValueError("use_continuity must be a boolean")

    def calculate(groups):
        n, m, u, ranks = _u(groups)
        ties = _ties(ranks) if method != "exact" else 0
        use_exact = method == "exact" or (
            method == "auto" and min(n, m) <= 8 and not ties
        )
        if use_exact:
            upper = n * m - u if alternative == "less" else u
            if alternative == "two-sided":
                return u, min(1.0, 2 * _exact(n, m, max(u, n * m - u)))
            return u, _exact(n, m, upper)

        size = n + m
        variance = n * m / 12 * (size + 1 - ties / (size * (size - 1)))
        if not variance:
            return (
                u,
                1.0
                if use_continuity and alternative != "two-sided"
                else math.nan,
            )
        diff = u - n * m / 2
        if use_continuity:
            if alternative == "two-sided":
                diff = max(abs(diff) - 0.5, 0.0)
            else:
                diff += 0.5 if alternative == "less" else -0.5
        return u, _normal(diff / math.sqrt(variance), alternative)

    return compare_groups(
        (x, y), axis, nan_policy, keepdims, calculate, _MannWhitney
    )


def _kruskal(groups):
    ranks = _ranks(list(chain.from_iterable(groups)), "average", "propagate")
    n = len(ranks)
    correction = 1 - _ties(ranks) / (n**3 - n)
    if not correction:
        raise ValueError("All observations are identical")
    # Center each rank sum before squaring to avoid cancellation near H=0.
    total = 0.0
    first = 0
    for group in groups:
        size = len(group)
        diff = sum(ranks[first : first + size]) - size * (n + 1) / 2
        total += diff * diff / size
        first += size
    h = 12 * total / (n * (n + 1) * correction)
    return h, gamma_tail((len(groups) - 1) / 2, h / 2, upper=True)


def kruskal(*samples, nan_policy="propagate", axis=0, keepdims=False):
    """Return the tie-adjusted Kruskal-Wallis statistic and chi-square tail."""
    return compare_groups(
        samples, axis, nan_policy, keepdims, _kruskal, _Kruskal
    )
