"""Exact and randomized permutation tests for real statistics."""

import math
from dataclasses import dataclass
from itertools import combinations, permutations, product

from piko.np._array import _view
from piko.np._dtype import _cast
from piko.science.stats._correlation import _alternative
from piko.science.stats._resampling import Samples, count, random_source

from piko import np


@dataclass
class PermutationTestResult:
    """Observed statistic, tail probability and resampled null distribution."""

    statistic: float | np.ndarray
    pvalue: float | np.ndarray
    null_distribution: np.ndarray


def _exact(kind, lengths, number):
    # Stop counting once the requested budget cannot cover the full
    # enumeration. Even a single factorial may have millions of digits.
    if number == math.inf:
        return True
    if kind == "independent":
        left = sum(lengths)
        total = 1
        for n in lengths[:-1]:
            for i in range(1, min(n, left - n) + 1):
                total = total * (left - i + 1) // i
                if total > number:
                    return False
            left -= n
        return True
    n, k = lengths[0], len(lengths)
    if kind == "samples":
        n, k = max(2, k), n
    if k >= number.bit_length():
        return False
    total = 1
    for i in range(2, n + 1):
        total *= i**k
        if total > number:
            return False
    return True


def _partitions(items, lengths):
    # Within each group only membership matters. Keep the original
    # order to enumerate each distinct assignment exactly once.
    if len(lengths) == 1:
        yield (items,)
        return
    for group in combinations(items, lengths[0]):
        taken = set(group)
        remaining = tuple(i for i in items if i not in taken)
        for rest in _partitions(remaining, lengths[1:]):
            yield (group, *rest)


def _independent(lengths, number, rng):
    items = list(range(sum(lengths)))
    if rng is None:
        yield from _partitions(tuple(items), lengths)
        return
    for _ in range(number):
        rng.shuffle(items)
        offset = 0
        groups = []
        for n in lengths:
            groups.append(items[offset : offset + n])
            offset += n
        yield tuple(groups)


def _pairings(n, k, number, rng):
    if rng is None:
        # Keep permutations lazy, even for an exact one-sample test.
        for first in permutations(range(n)):
            if k == 1:
                yield (first,)
            else:
                for rest in _pairings(n, k - 1, number, None):
                    yield (first, *rest)
        return
    for _ in range(number):
        yield tuple(rng.sample(range(n), n) for _ in range(k))


def _samples(n, k, number, rng):
    if k == 1:
        # A sign flip is a swap between x and -x at each position.
        if rng is None:
            signs = product((0, n), repeat=n)
        else:
            signs = (
                [rng.getrandbits(1) * n for _ in range(n)]
                for _ in range(number)
            )
        for offsets in signs:
            yield ([i + j for i, j in enumerate(offsets)],)
        return

    if rng is None:
        assignments = product(permutations(range(k)), repeat=n)
    else:
        assignments = (
            [rng.sample(range(k), k) for _ in range(n)] for _ in range(number)
        )
    for columns in assignments:
        yield tuple(
            [i + j * n for i, j in enumerate(row)] for row in zip(*columns)
        )


def _probability(value, row, alternative, correction):
    if math.isnan(value):
        return math.nan
    # Roundoff in an equivalent reordering should not break a tie.
    eps = 100 * math.ulp(1.0) * abs(value) if math.isfinite(value) else 0
    size = len(row) + correction
    low = (sum(x <= value + eps for x in row) + correction) / size
    high = (sum(x >= value - eps for x in row) + correction) / size
    if alternative == "less":
        return low
    if alternative == "greater":
        return high
    return min(1.0, 2 * min(low, high))


def permutation_test(
    data,
    statistic,
    *,
    permutation_type="independent",
    vectorized=None,
    n_resamples=9999,
    batch=None,
    alternative="two-sided",
    axis=0,
    rng=None,
    random_state=None,
):
    """Test a scalar statistic against all assignments or random permutations."""
    kind = permutation_type.lower()
    if kind not in ("independent", "samples", "pairings"):
        raise ValueError("Expected independent, samples or pairings")
    alternative = alternative.lower()
    _alternative(alternative)
    number = math.inf if n_resamples == math.inf else count(n_resamples)
    samples = Samples(data, statistic, axis, vectorized, batch)
    lengths = samples.lengths
    n, k = lengths[0], len(lengths)
    if kind == "independent" and k < 2:
        raise ValueError("Expected at least two independent samples")
    if kind != "independent" and len(set(lengths)) != 1:
        raise ValueError("Paired samples must have equal lengths")
    stream = random_source(rng, random_state)
    exact = _exact(kind, lengths, number)
    if exact:
        stream = None
    pool = None
    if kind == "independent":
        draws = _independent(lengths, number, stream)
        pool = samples.pooled()
    elif kind == "pairings":
        draws = _pairings(n, k, number, stream)
    else:
        draws = _samples(n, k, number, stream)
        if k == 1:
            if samples.dtypes[0].kind == "b":
                raise TypeError("Cannot negate boolean observations")
            cast = _cast(samples.dtypes[0], wrap=True)
            rows = [
                (*row, *(cast(-v) for v in row)) for row in samples.rows[0]
            ]
            pool = [rows], samples.dtypes
        else:
            pool = samples.pooled()

    observed = samples.observed()
    distribution = samples.distribution(draws, leading=True, pool=pool)
    pvalues = [
        _probability(value, row, alternative, int(not exact))
        for value, row in zip(observed, distribution)
    ]
    flat = (
        distribution[0]
        if samples.size == 1
        else [v for group in zip(*distribution) for v in group]
    )
    null = _view(flat, (len(distribution[0]), *samples.shape), "float64")
    return PermutationTestResult(
        samples.result(observed), samples.result(pvalues), null
    )
