"""Cophenetic distances, inconsistency coefficients and subtree maxima."""

import math
import operator

from piko.science._axis import Vectors, floats, real_array
from piko.science._center import centered, deviation_scale
from piko.science.cluster._tree import _check, _leaves, _links


def cophenet(Z, Y=None):
    """Return all pairwise merge heights and optionally their correlation with Y."""
    rows = _links(Z)
    n = len(rows) + 1
    length = n * (n - 1) // 2
    if Y is not None:
        y = real_array(Y)
        if y.shape != (length,):
            raise ValueError("Expected one dissimilarity per pair")
    leaves = list(_leaves(rows))
    positions = [0] * n
    for i, leaf in enumerate(leaves):
        positions[leaf] = i
    offsets = [i * (2 * n - i - 1) // 2 - i - 1 for i in range(n)]
    data = [0.0] * length
    # Each subtree occupies a contiguous interval in leaf order. Its
    # left-right cross product visits just the pairs first connected here.
    for a, b, h, count in rows:
        lo, mid = positions[a], positions[b]
        positions.append(lo)
        stop = lo + count
        for i in range(lo, mid):
            x = leaves[i]
            offset = offsets[x]
            for j in range(mid, stop):
                yj = leaves[j]
                data[offset + yj if x < yj else offsets[yj] + x] = h
    result = floats(data, (length,))
    if Y is None:
        return result
    _, u = centered(data)
    _, v = centered(list(y._flat()))
    nu, nv = math.hypot(*u), math.hypot(*v)
    if not nu or not nv:
        return math.nan, result
    rho = math.sumprod((x / nu for x in u), (x / nv for x in v))
    return max(-1.0, min(1.0, rho)) if math.isfinite(rho) else math.nan, result


def inconsistent(Z, d=2):
    """Summarize heights up to d levels below each merge, including itself."""
    rows = _links(Z)
    n = len(rows) + 1
    d = operator.index(d)
    if d < 0:
        raise ValueError("Expected a nonnegative depth")
    result = []
    for i in range(len(rows)):
        stack = [(i, d)]
        sample = []
        while stack:
            j, depth = stack.pop()
            a, b, h, _ = rows[j]
            sample.append(h)
            if depth > 1:
                if a >= n:
                    stack.append((a - n, depth - 1))
                if b >= n:
                    stack.append((b - n, depth - 1))
        count = len(sample)
        mean, delta = centered(sample)
        std = deviation_scale(delta, 1) if count > 1 else 0.0
        result.extend(
            (mean, std, float(count), delta[0] / std if std else 0.0)
        )
    return floats(result, (n - 1, 4))


def _statistics(R, length=None):
    a = real_array(R)
    if (
        a.ndim != 2
        or a.shape[1] != 4
        or not a.shape[0]
        or (length is not None and a.shape[0] != length)
    ):
        raise ValueError(
            "Expected one row of four inconsistency statistics per merge"
        )
    if a.dtype != "float64":
        raise TypeError("Expected float64 inconsistency statistics")
    data = list(Vectors(a, 1))
    if any(
        min(row[:3]) < 0 or not all(map(math.isfinite, row)) for row in data
    ):
        raise ValueError(
            "Expected finite statistics with nonnegative mean, deviation and count"
        )
    return data


def is_valid_im(R, warning=False, throw=False, name=None):
    """Validate the structure and values of an inconsistency matrix."""
    return _check(lambda: _statistics(R), warning, throw, name)


def _maximum(rows, values):
    n = len(rows) + 1
    for i, (a, b, _, _) in enumerate(rows):
        if a >= n:
            values[i] = max(values[i], values[a - n])
        if b >= n:
            values[i] = max(values[i], values[b - n])
    return values


def maxdists(Z):
    """Find the largest merge height in every subtree."""
    rows = _links(Z)
    return floats(_maximum(rows, [row[2] for row in rows]), (len(rows),))


def maxRstat(Z, R, i):
    """Find the largest value of a selected inconsistency column in each subtree."""
    i = operator.index(i)
    if not 0 <= i <= 3:
        raise ValueError("Expected a column from zero through three")
    rows = _links(Z)
    data = _statistics(R, len(rows))
    return floats(_maximum(rows, [row[i] for row in data]), (len(rows),))


def maxinconsts(Z, R):
    """Find the largest inconsistency coefficient in every subtree."""
    return maxRstat(Z, R, 3)
