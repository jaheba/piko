"""Ranking, ties and ordinal association."""

import math
from collections import namedtuple
from functools import partial

from piko.science._axis import Vectors, floats, paired_sample, real_array
from piko.science._probability import correlation_pvalue
from piko.science.stats._correlation import _alternative
from piko.science.stats._sample import _check_policy


def _ranks(row, method, policy):
    ranks = [math.nan] * len(row)
    if any(map(math.isnan, row)):
        if policy == "raise":
            raise ValueError("The input contains nan values")
        if policy == "propagate":
            return ranks
        indices = [i for i, v in enumerate(row) if not math.isnan(v)]
    else:
        indices = range(len(row))
    order = sorted(indices, key=row.__getitem__)
    if method == "ordinal":
        for i, j in enumerate(order, 1):
            ranks[j] = float(i)
        return ranks

    start = dense = 0
    while start < len(order):
        value = row[order[start]]
        end = start + 1
        while end < len(order) and row[order[end]] == value:
            end += 1
        dense += 1
        if method == "average":
            rank = (start + 1 + end) / 2
        elif method == "min":
            rank = float(start + 1)
        elif method == "max":
            rank = float(end)
        else:
            rank = float(dense)
        while start < end:
            ranks[order[start]] = rank
            start += 1
    return ranks


def rankdata(a, method="average", *, axis=None, nan_policy="propagate"):
    """Assign one-based ranks, flattening the input by default."""
    _check_policy(nan_policy)
    if method not in ("average", "min", "max", "dense", "ordinal"):
        raise ValueError(f"Unknown ranking method {method!r}")
    a = real_array(a)
    if axis is None:
        a = a.reshape(-1)
    return Vectors(a, axis).transform(
        partial(_ranks, method=method, policy=nan_policy)
    )


class SignificanceResult(namedtuple("SignificanceResult", "statistic pvalue")):
    """Rank correlation statistic and null probability."""

    @property
    def correlation(self):
        """Alias for the rank correlation coefficient."""
        return self.statistic


def spearmanr(
    a, b=None, axis=0, nan_policy="propagate", alternative="two-sided"
):
    """Test rank correlation between variables with averaged tied ranks."""
    _alternative(alternative)
    _check_policy(nan_policy)
    if axis not in (0, 1, None):
        raise ValueError("axis must be 0, 1 or None")
    samples = []
    for data in (a,) if b is None else (a, b):
        array = real_array(data)
        if array.ndim > 2:
            raise ValueError("Expected one- or two-dimensional samples")
        vectors = Vectors(array, None if array.ndim == 1 else axis)
        samples.extend(vectors)
    count = len(samples)
    if count < 2:
        raise ValueError("Expected at least two variables")
    n = len(samples[0])
    if any(len(row) != n for row in samples):
        raise ValueError("Samples must have equal length")
    if n < 2 or any(row.count(row[0]) == n for row in samples[:2]):
        return SignificanceResult(math.nan, math.nan)

    # Complete columns are ranked once. With pairwise omission the ranks
    # depend on both columns and must be recomputed after filtering.
    def centered(row):
        ranks = _ranks(row, "average", nan_policy)
        midpoint = (len(row) + 1) / 2
        values = [v - midpoint for v in ranks]
        return values, math.sumprod(values, values)

    ranked = [
        None
        if nan_policy == "omit" and any(map(math.isnan, row))
        else centered(row)
        for row in samples
    ]

    def pair(i, j):
        size = n
        left, right = ranked[i], ranked[j]
        if left is None or right is None:
            x, y = paired_sample(samples[i], samples[j], "omit")
            size = len(x)
            left, right = centered(x), centered(y)
        dx, xx = left
        dy, yy = right
        if not xx or not yy or math.isnan(xx) or math.isnan(yy):
            return math.nan, math.nan
        r = math.sumprod(dx, dy) / math.sqrt(xx * yy)
        r = max(-1.0, min(1.0, r))
        return r, correlation_pvalue(r, size, alternative)

    if count == 2:
        return SignificanceResult(*pair(0, 1))
    correlations = [0.0] * (count * count)
    probabilities = [0.0] * (count * count)
    for i in range(count):
        for j in range(i, count):
            r, p = pair(i, j)
            correlations[i * count + j] = correlations[j * count + i] = r
            probabilities[i * count + j] = probabilities[j * count + i] = p
    shape = (count, count)
    return SignificanceResult(
        floats(correlations, shape), floats(probabilities, shape)
    )
