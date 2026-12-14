"""Agglomerative clustering using a spanning tree or nearest-neighbor chains.

Algorithmic background: D. Müllner, Modern hierarchical, agglomerative
clustering algorithms, https://arxiv.org/abs/1109.2378.
"""

import math
import warnings
from array import array
from itertools import combinations
from operator import itemgetter

from piko.science._axis import Vectors, floats, real_array
from piko.science.spatial import distance


class ClusterWarning(UserWarning):
    """An input resembles a distance matrix passed as observations."""


def _label(edges, n):
    # Reciprocal nearest neighbors can merge out of order. Resolve
    # their original slots to cluster IDs after a stable height sort.
    parents = list(range(2 * n - 1))
    sizes = [1] * n

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    data = []
    for a, b, h in edges:
        i, j = find(a), find(b)
        if i > j:
            i, j = j, i
        count = sizes[i] + sizes[j]
        parents[i] = parents[j] = len(sizes)
        sizes.append(count)
        data.extend((float(i), float(j), h, float(count)))
    return floats(data, (n - 1, 4))


def _spanning(n, points, distances, offset):
    # Prim's algorithm. A point enters exactly once, so each Euclidean
    # distance is computed only once and no pairwise matrix is needed.
    best = [math.inf] * n
    source = [0] * n
    live = list(range(1, n))
    edges = []
    i = 0
    while live:
        if points is not None:
            row = points[i]
            for j in live:
                d = math.dist(row, points[j])
                if d < best[j]:
                    best[j], source[j] = d, i
        else:
            start = offset[i]
            for j in live:
                d = distances[start + j if i < j else offset[j] + i]
                if d < best[j]:
                    best[j], source[j] = d, i
        i = min(live, key=best.__getitem__)
        if not math.isfinite(best[i]):
            raise ValueError("Nonfinite Euclidean distance")
        edges.append((source[i], i, best[i]))
        live.remove(i)
    return edges


def _nearest(index, live, values, offset, previous=None, *, higher=False):
    # Prefer the previous link on ties to prevent cycles of length > 2.
    start = offset[index]
    choice = previous
    if previous is None:
        best = math.inf
    else:
        pos = (
            start + previous if previous > index else offset[previous] + index
        )
        best = values[pos]
    for j in live:
        if j > index:
            d = values[start + j]
        elif not higher and j < index:
            d = values[offset[j] + index]
        else:
            continue
        if d < best:
            best, choice = d, j
    return choice, best


def _update(method, sa, sb, h):
    if method == "complete":
        return lambda x, y, t: max(x, y)
    ratio = 0.5 if method in ("weighted", "median") else sa / (sa + sb)
    if method in ("average", "weighted"):
        return lambda x, y, t: y + ratio * (x - y)
    # Normalize before squaring for very large or very small measurements.
    if method == "ward":

        def ward(x, y, t):
            scale = max(x, y, h)
            if not scale:
                return 0.0
            value = (
                (sa + t) * (x / scale) ** 2
                + (sb + t) * (y / scale) ** 2
                - t * (h / scale) ** 2
            ) / (sa + sb + t)
            return scale * math.sqrt(max(0.0, value))

        return ward

    def centroid(x, y, t):
        scale = max(x, y, h)
        if not scale:
            return 0.0
        value = (
            ratio * (x / scale) ** 2
            + (1 - ratio) * (y / scale) ** 2
            - ratio * (1 - ratio) * (h / scale) ** 2
        )
        return scale * math.sqrt(max(0.0, value))

    return centroid


def _merge(a, b, h, method, live, values, offset, sizes):
    live.remove(a)
    combine = _update(method, sizes[a], sizes[b], h)
    sa, sb = offset[a], offset[b]
    for j in live:
        if j == b:
            continue
        i1 = sa + j if j > a else offset[j] + a
        i2 = sb + j if j > b else offset[j] + b
        values[i2] = combine(values[i1], values[i2], sizes[j])
    sizes[b] += sizes[a]


def _chain(n, values, offset, method):
    live = list(range(n))
    sizes = [1] * n
    chain = []
    edges = []
    while len(live) > 1:
        if not chain:
            chain.append(live[0])
        a = chain[-1]
        previous = chain[-2] if len(chain) > 1 else None
        b, h = _nearest(a, live, values, offset, previous)
        if b is None:
            raise OverflowError(
                "Cluster distance exceeds floating-point range"
            )
        if b != previous:
            chain.append(b)
            continue
        del chain[-2:]
        if a > b:
            a, b = b, a
        edges.append((a, b, h))
        _merge(a, b, h, method, live, values, offset, sizes)
    return edges


def _generic(n, values, offset, method):
    # Centroid and median merges can reduce the next height. Keep a
    # lower bound on each row minimum and lazily repair stale neighbors.
    live = list(range(n))
    sizes = [1] * n
    neighbors = [None] * n
    bounds = [math.inf] * n
    for i in live:
        neighbors[i], bounds[i] = _nearest(
            i, live, values, offset, higher=True
        )
    edges = []
    while len(live) > 1:
        a = min(live, key=bounds.__getitem__)
        b = neighbors[a]
        if b is None:
            raise OverflowError(
                "Cluster distance exceeds floating-point range"
            )
        h = bounds[a]
        if not sizes[b] or values[offset[a] + b] != h:
            neighbors[a], bounds[a] = _nearest(
                a, live, values, offset, higher=True
            )
            continue
        edges.append((a, b, h))
        _merge(a, b, h, method, live, values, offset, sizes)
        sizes[a] = 0
        for j in live:
            if j >= b:
                break
            d = values[offset[j] + b]
            if d < bounds[j]:
                bounds[j], neighbors[j] = d, b
        neighbors[b], bounds[b] = _nearest(
            b, live, values, offset, higher=True
        )
    return edges


def linkage(y, method="single", metric="euclidean", optimal_ordering=False):
    """Merge observations or condensed distances into a linkage matrix."""
    if method not in (
        "single",
        "complete",
        "average",
        "weighted",
        "ward",
        "median",
        "centroid",
    ):
        raise ValueError("Unknown linkage method")
    y = real_array(y)
    points = values = None
    if y.ndim == 1:
        n = distance.num_obs_y(y)
        values = array("d", y._flat())
    elif y.ndim == 2:
        n, m = y.shape
        if n < 2:
            raise ValueError("Expected at least two observations")
        if n == m and distance.is_valid_dm(y) and min(y._flat()) >= 0:
            warnings.warn(
                "Pass condensed distances or an observation matrix",
                ClusterWarning,
                stacklevel=2,
            )
        if method in ("centroid", "median", "ward") and metric != "euclidean":
            raise ValueError("This method requires Euclidean observations")
        if metric == "euclidean":
            points = list(Vectors(y, 1))
            if not all(map(math.isfinite, y._flat())):
                raise ValueError("Expected finite coordinates")
            if method != "single":
                values = array(
                    "d", (math.dist(x, z) for x, z in combinations(points, 2))
                )
        else:
            values = array("d", distance.pdist(y, metric)._flat())
    else:
        raise ValueError(
            "Expected observations or a condensed distance vector"
        )
    if values is not None and not all(
        math.isfinite(d) and d >= 0 for d in values
    ):
        raise ValueError("Expected finite, nonnegative distances")
    # offset[i]+j is the position of (i,j) in the upper triangle for i<j.
    offset = [i * (2 * n - i - 1) // 2 - i - 1 for i in range(n)]
    if method in ("centroid", "median"):
        edges = _generic(n, values, offset, method)
    else:
        if method == "single":
            edges = _spanning(n, points, values, offset)
        else:
            edges = _chain(n, values, offset, method)
        edges.sort(key=itemgetter(2))
    result = _label(edges, n)
    if optimal_ordering:
        from piko.science.cluster._ordering import optimal_leaf_ordering

        return optimal_leaf_ordering(result, y, metric)
    return result


def single(y):
    """Cluster observations or condensed distances with single linkage."""
    return linkage(y, "single")


def complete(y):
    """Cluster observations or condensed distances with complete linkage."""
    return linkage(y, "complete")


def average(y):
    """Cluster observations or condensed distances with average linkage."""
    return linkage(y, "average")


def weighted(y):
    """Cluster observations or condensed distances with weighted linkage."""
    return linkage(y, "weighted")


def centroid(y):
    """Cluster observations or condensed distances with centroid linkage."""
    return linkage(y, "centroid")


def median(y):
    """Cluster observations or condensed distances with median linkage."""
    return linkage(y, "median")


def ward(y):
    """Cluster observations or condensed distances with Ward's linkage."""
    return linkage(y, "ward")
