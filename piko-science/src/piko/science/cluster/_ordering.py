"""Order leaves by minimizing adjacent distances subject to a fixed tree."""

import math
from array import array

from piko.science._axis import floats, real_array
from piko.science.cluster._tree import _leaves, _links
from piko.science.spatial import distance


def _distances(y, n, metric, leaves):
    a = real_array(y)
    if a.ndim == 2:
        if a.shape[0] != n:
            raise ValueError("Expected one observation per leaf")
        a = distance.pdist(a, metric)
    if a.shape != (n * (n - 1) // 2,):
        raise ValueError("Expected one distance for each pair of leaves")
    if not all(math.isfinite(x) and x >= 0 for x in a._flat()):
        raise ValueError("Expected finite nonnegative distances")
    values = array("d", a._flat())
    # Work in original leaf order, where every subtree is an interval.
    offsets = [i * (2 * n - i - 1) // 2 - i - 1 for i in range(n)]
    matrix = []
    for i in leaves:
        matrix.append(
            array(
                "d",
                (
                    values[offsets[i] + j]
                    if i < j
                    else values[offsets[j] + i]
                    if j < i
                    else 0.0
                    for j in leaves
                ),
            )
        )
    return matrix


def _combine(lo, mid, hi, dist, cost, join, partners):
    # For endpoints i,j in opposite children, the optimal ordering costs
    # min_{u,v} cost[i,u] + dist[u,v] + cost[v,j]. Minimize over u first
    # and reuse that result for every j. This keeps time cubic overall.
    for i in range(lo, mid):
        best = [math.inf] * (hi - mid)
        left = [-1] * (hi - mid)
        for u in partners[i]:
            c = cost[i][u]
            if c == math.inf:
                continue
            row = dist[u]
            for k, v in enumerate(range(mid, hi)):
                trial = c + row[v]
                if trial < best[k]:
                    best[k], left[k] = trial, u
        for j in range(mid, hi):
            minimum = math.inf
            row = cost[j]
            for v in partners[j]:
                k = v - mid
                total = best[k] + row[v]
                if total < minimum:
                    minimum = total
                    u1, v1 = left[k], v
            if math.isfinite(minimum):
                cost[i][j] = cost[j][i] = minimum
                join[i][j], join[j][i] = u1, v1


def optimal_leaf_ordering(Z, y, metric="euclidean"):
    """Reorient branches to minimize the sum of neighboring leaf distances."""
    rows = _links(Z)
    n = len(rows) + 1
    leaves = list(_leaves(rows))
    dist = _distances(y, n, metric, leaves)
    cost = [array("d", [math.inf]) * n for _ in range(n)]
    join = [array("i", [-1]) * n for _ in range(n)]
    position = [0] * n
    partners = [range(i, i + 1) for i in range(n)]
    for i, leaf in enumerate(leaves):
        position[leaf] = i
        cost[i][i] = 0.0
    for a, b, _, size in rows:
        lo, mid = position[a], position[b]
        position.append(lo)
        hi = lo + size
        _combine(lo, mid, hi, dist, cost, join, partners)
        # A non-singleton subtree must start and finish in opposite
        # children. Shorter paths inside a child no longer qualify.
        partners[lo:mid] = [range(mid, hi)] * (mid - lo)
        partners[mid:hi] = [range(lo, mid)] * (hi - mid)

    split = position[rows[-1][1]]
    value, i, j = min(
        (cost[i][j], i, j) for i in range(split) for j in range(split, n)
    )
    if not math.isfinite(value):
        raise OverflowError(
            "Optimal leaf distance exceeds floating-point range"
        )
    stack = [(2 * n - 2, i, j)]
    while stack:
        node, i, j = stack.pop()
        if node < n:
            continue
        a, b, h, count = rows[node - n]
        if i > j:
            a, b = b, a
            rows[node - n] = a, b, h, count
        stack.extend(((a, i, join[i][j]), (b, join[j][i], j)))
    return floats([float(v) for row in rows for v in row], (n - 1, 4))
