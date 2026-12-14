"""Tie-aware Kendall rank association and exact inversion probabilities."""

import math
from collections import Counter
from functools import lru_cache

from piko.science._axis import paired_sample, paired_vectors
from piko.science.stats._correlation import _alternative
from piko.science.stats._rank import SignificanceResult
from piko.science.stats._rank_tests import _normal
from piko.science.stats._sample import _check_policy


def _ties(counts):
    pairs = triples = adjustment = 0
    for t in counts:
        if t > 1:
            m = t * (t - 1)
            pairs += m // 2
            triples += m * (t - 2)
            adjustment += m * (2 * t + 5)
    return pairs, triples, adjustment


def _inversions(x, y, ycounts):
    # Sort lexicographically so pairs tied in x never introduce an
    # inversion. A Fenwick tree counts prior values strictly above y.
    ranks = {v: i for i, v in enumerate(sorted(ycounts), 1)}
    tree = [0] * (len(ranks) + 1)
    previous = None
    joint = discordant = duplicates = 0
    for seen, pair in enumerate(sorted(zip(x, y))):
        duplicates = duplicates + 1 if pair == previous else 0
        joint += duplicates
        previous = pair
        p = ranks[pair[1]]
        discordant += seen
        j = p
        while j:
            discordant -= tree[j]
            j -= j & -j
        while p < len(tree):
            tree[p] += 1
            p += p & -p
    return discordant, joint


@lru_cache(maxsize=256)
def _cdf(n, k):
    total = n * (n - 1) // 2
    if k < 0:
        return 0.0
    if k >= total:
        return 1.0
    if 2 * k > total:
        return 1.0 - _cdf(n, total - k - 1)
    if k <= 1:
        if n > 180:
            return 0.0
        return (1 if k == 0 else n) / math.factorial(n)
    # Inserting value i creates 0..i-1 new inversions. A sliding sum
    # multiplies by (1 + q + ... + q**(i-1)) in linear time per value.
    counts = [1] + [0] * k
    for i in range(2, n + 1):
        next_counts = [0] * (k + 1)
        running = 0
        for j in range(min(k, i * (i - 1) // 2) + 1):
            running += counts[j]
            if j >= i:
                running -= counts[j - i]
            next_counts[j] = running
        counts = next_counts
    return sum(counts) / math.factorial(n)


def _kendall(x, y, method, variant, alternative):
    n = len(x)
    if n < 2 or any(map(math.isnan, x)) or any(map(math.isnan, y)):
        return math.nan, math.nan
    xc, yc = Counter(x), Counter(y)
    classes = min(len(xc), len(yc))
    if classes < 2:
        return math.nan, math.nan
    tx, x3, xv = _ties(xc.values())
    ty, y3, yv = _ties(yc.values())
    if method == "exact" and (tx or ty):
        raise ValueError("Exact Kendall probabilities require untied samples")
    discordant, both = _inversions(x, y, yc)
    m = n * (n - 1)
    total = m // 2
    score = total - tx - ty + both - 2 * discordant
    if variant == "b":
        tau = score / math.sqrt((total - tx) * (total - ty))
    else:
        tau = 2 * score * classes / (n * n * (classes - 1))
    tail = min(discordant, total - discordant)
    if method == "auto":
        method = (
            "exact"
            if not (tx or ty) and (n <= 33 or tail <= 1)
            else "asymptotic"
        )
    if method == "exact":
        if alternative == "two-sided":
            prob = min(1.0, 2 * _cdf(n, tail))
        else:
            prob = _cdf(
                n,
                discordant if alternative == "greater" else total - discordant,
            )
    else:
        variance = (m * (2 * n + 5) - xv - yv) / 18 + 2 * tx * ty / m
        if n > 2:
            variance += x3 * y3 / (9 * m * (n - 2))
        prob = _normal(score / math.sqrt(variance), alternative)
    return tau, prob


def kendalltau(
    x,
    y,
    *,
    nan_policy="propagate",
    method="auto",
    variant="b",
    alternative="two-sided",
    axis=None,
    keepdims=False,
):
    """Test Kendall's tau-b or tau-c in O(n log n) time for asymptotic tests."""
    _alternative(alternative)
    _check_policy(nan_policy)
    if method not in ("auto", "exact", "asymptotic"):
        raise ValueError("Invalid Kendall method")
    if variant not in ("b", "c"):
        raise ValueError("Expected tau-b or tau-c")
    a, b = paired_vectors(x, y, axis)
    a.dtype = "float64"
    values, probabilities = [], []
    for left, right in zip(a, b, strict=True):
        left, right = paired_sample(left, right, nan_policy)
        value, prob = _kendall(left, right, method, variant, alternative)
        values.append(value)
        probabilities.append(prob)
    return SignificanceResult(
        a.reduced(values, keepdims), a.reduced(probabilities, keepdims)
    )
