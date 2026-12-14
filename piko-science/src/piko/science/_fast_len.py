"""Smooth lengths for complex and real transforms."""

import operator
import sys
from bisect import bisect_left, bisect_right
from functools import lru_cache


def _products(bound, factors):
    values = [1]
    for base in factors:
        power = base
        previous = len(values)
        while power <= bound:
            values.extend(
                v * power for v in values[:previous] if v <= bound // power
            )
            power *= base
    return values


@lru_cache(maxsize=2)
def _small(real):
    return sorted(_products(1 << 20, (2, 3, 5) if real else (2, 3, 5, 7, 11)))


@lru_cache(maxsize=128)
def _nearest(target, real, upper):
    if target < 0 or target > sys.maxsize:
        raise ValueError(
            "Expected a nonnegative target fitting in a platform index"
        )
    if target <= 1:
        return target
    if target <= 1 << 20:
        lengths = _small(real)
        if upper:
            return lengths[bisect_left(lengths, target)]
        return lengths[bisect_right(lengths, target) - 1]

    # At larger lengths search odd products only. For each, the nearest
    # power of two in either direction follows from integer bit length.
    best = (
        1 << (target - 1).bit_length()
        if upper
        else 1 << (target.bit_length() - 1)
    )
    for odd in _products(
        best if upper else target, (3, 5) if real else (3, 5, 7, 11)
    ):
        if upper:
            candidate = odd << ((target - 1) // odd).bit_length()
            best = min(candidate, best)
        else:
            candidate = odd << ((target // odd).bit_length() - 1)
            best = max(candidate, best)
        if best == target:
            break
    return best


def next_fast_len(target, real=False):
    """Return the smallest supported smooth length at least target."""
    return _nearest(operator.index(target), bool(real), True)


def prev_fast_len(target, real=False):
    """Return the largest supported smooth length at most target."""
    return _nearest(operator.index(target), bool(real), False)
