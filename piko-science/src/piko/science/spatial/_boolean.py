"""Weighted and packed Boolean dissimilarities."""

import math


def _ratio(x, y):
    return x / y if y else math.nan


def _packed(row):
    # Each byte holds one Boolean. Converting a row once lets Python
    # compare all its features in a handful of native integer operations.
    return int.from_bytes(bytes(map(bool, row)))


def _counts(name, total):
    if name == "dice":
        return lambda common, different: _ratio(
            different, 2 * common + different
        )
    if name == "rogerstanimoto":
        return lambda common, different: _ratio(
            2 * different, total + different
        )
    if name == "russellrao":
        return lambda common, different: _ratio(total - common, total)
    if name == "sokalsneath":
        return lambda common, different: _ratio(
            2 * different, common + 2 * different
        )
    if name == "jaccard":
        return lambda common, different: (
            different / (common + different) if common + different else 0.0
        )
    raise ValueError(f"Unknown Boolean metric {name!r}")


def _yule(a, b, c, d):
    cross = b * c
    return 2 * cross / (a * d + cross) if cross else 0.0


def boolean_metric(name, n, weights):
    if weights is None:
        if name == "jaccard":

            def jaccard(u, v):
                union = (u | v).bit_count()
                return (u ^ v).bit_count() / union if union else 0.0

            return _packed, jaccard
        if name == "yule":

            def yule(u, v):
                return _yule(
                    (u & v).bit_count(),
                    (u & ~v).bit_count(),
                    (v & ~u).bit_count(),
                    n - (u | v).bit_count(),
                )

            return _packed, yule
        score = _counts(name, n)
        return _packed, lambda u, v: score(
            (u & v).bit_count(), (u ^ v).bit_count()
        )

    def as_bool(row):
        return tuple(map(bool, row))

    if name == "yule":

        def weighted(u, v):
            cells = [0.0] * 4
            for x, y, w in zip(u, v, weights):
                cells[2 * x + y] += w
            return _yule(*cells)

        return as_bool, weighted
    score = _counts(name, sum(weights))

    def compare(u, v):
        common = sum(w for x, y, w in zip(u, v, weights) if x and y)
        different = sum(w for x, y, w in zip(u, v, weights) if x != y)
        return score(common, different)

    return as_bool, compare
