"""Shortest paths for sparse graphs with real edge lengths."""

import math
from heapq import heappop, heappush
from itertools import chain

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science.sparse._graph import NULL, Graph


class NegativeCycleError(Exception):
    """Raised when a negative-weight cycle makes shortest paths undefined."""


def _sources(n, indices):
    if indices is None:
        return range(n), (n,)
    a = real_array(indices)
    if a.size and a.dtype.kind not in "iu":
        raise TypeError("Source indices must be integers")
    values = []
    for i in a._flat():
        if not -n <= i < n:
            raise IndexError("Source index out of bounds")
        values.append(i % n)
    return values, a.shape


def _heap(g, sources, limit, unit, owners=None, potential=None):
    distances = [math.inf] * g.n
    pred = [NULL] * g.n
    queue = []
    for i in sources:
        if distances[i]:
            distances[i] = 0.0
            heappush(queue, (0.0, -i))
            if owners is not None:
                owners[i] = i
    while queue:
        length, negative = heappop(queue)
        i = -negative
        if length > distances[i]:
            continue
        for idx, ptr, values in g.adjacency:
            for p in range(ptr[i], ptr[i + 1]):
                j = idx[p]
                weight = 1.0 if unit else values[p]
                if potential is not None:
                    # Johnson reweighting is nonnegative up to roundoff.
                    weight = max(0.0, weight + potential[i] - potential[j])
                candidate = length + weight
                if candidate < distances[j] and candidate <= limit:
                    pred[j] = i
                    distances[j] = candidate
                    if owners is not None:
                        owners[j] = owners[i]
                    heappush(queue, (candidate, -j))
    if potential is not None:
        start = potential[sources[0]]
        distances = [d + (p - start) for d, p in zip(distances, potential)]
    return distances, pred


def _relax(g, source, unit):
    # With no source, the implicit super-source reaches every vertex with
    # zero cost. Johnson uses these distances once for all subsequent rows.
    pred = [NULL] * g.n
    if source is None:
        dist = [0.0] * g.n
        frontier = range(g.n)
    else:
        dist = [math.inf] * g.n
        dist[source] = 0.0
        frontier = [source]
    # Only scan vertices whose label improved in the previous pass.
    marked = [-1] * g.n
    for step in range(g.n):
        changed = []
        for i in frontier:
            for idx, ptr, weights in g.adjacency:
                for p in range(ptr[i], ptr[i + 1]):
                    j = idx[p]
                    d = dist[i] + (1.0 if unit else weights[p])
                    if d < dist[j]:
                        dist[j] = d
                        pred[j] = i
                        if marked[j] != step:
                            marked[j] = step
                            changed.append(j)
        if not changed:
            break
        if step == g.n - 1:
            raise NegativeCycleError("Negative cycle detected")
        frontier = changed
    return dist, pred


def _paths(
    g, method, indices, predecessors, unit, limit=math.inf, min_only=False
):
    sources, shape = _sources(g.n, indices)
    negative = not unit and any(w < 0 for w in g.out[2])
    if method == "auto":
        method = "J" if negative else "D"
    if method == "D" and negative:
        raise ValueError(
            "Dijkstra requires nonnegative weights. Use shortest_path instead."
        )
    if min_only:
        owners = [NULL] * g.n if predecessors else None
        dist, pred = _heap(g, sources, limit, unit, owners)
        x = _view(dist, (g.n,), "float64")
        if predecessors:
            return (
                x,
                _view(pred, (g.n,), "int32"),
                _view(owners, (g.n,), "int32"),
            )
        return x
    potential = (
        _relax(g, None, False)[0] if method == "J" and negative else None
    )
    data = []
    parents = []
    for source in sources:
        if method == "BF":
            row, pred = _relax(g, source, unit)
        else:
            row, pred = _heap(g, (source,), limit, unit, potential=potential)
        data.extend(row)
        if predecessors:
            parents.extend(pred)
    shape = (*shape, g.n)
    result = _view(data, shape, "float64")
    return (result, _view(parents, shape, "int32")) if predecessors else result


def dijkstra(
    csgraph,
    directed=True,
    indices=None,
    return_predecessors=False,
    unweighted=False,
    limit=math.inf,
    min_only=False,
):
    """Compute nonnegative shortest paths, optionally from the nearest source."""
    if limit < 0:
        raise ValueError("Distance limit must be nonnegative")
    return _paths(
        Graph(csgraph, directed),
        "D",
        indices,
        return_predecessors,
        unweighted,
        limit,
        min_only,
    )


def bellman_ford(
    csgraph,
    directed=True,
    indices=None,
    return_predecessors=False,
    unweighted=False,
):
    """Relax edges from each source, detecting reachable negative cycles."""
    return _paths(
        Graph(csgraph, directed),
        "BF",
        indices,
        return_predecessors,
        unweighted,
    )


def johnson(
    csgraph,
    directed=True,
    indices=None,
    return_predecessors=False,
    unweighted=False,
):
    """Reweight negative edges once, then use a heap per source."""
    return _paths(
        Graph(csgraph, directed), "J", indices, return_predecessors, unweighted
    )


def _floyd(g, predecessors, unit):
    n = g.n
    dist = [[math.inf] * n for _ in range(n)]
    pred = [[NULL] * n for _ in range(n)] if predecessors else None
    for i in range(n):
        dist[i][i] = 0.0
    for i, j, w in g.edges():
        weight = 1.0 if unit else float(w)
        if weight < dist[i][j]:
            dist[i][j] = weight
            if predecessors:
                pred[i][j] = i
    for k, via in enumerate(dist):
        if via[k] < 0:
            raise NegativeCycleError("Negative cycle detected")
        for i, row in enumerate(dist):
            step = row[k]
            if step == math.inf or i == k:
                continue
            for j, tail in enumerate(via):
                candidate = step + tail
                if candidate < row[j]:
                    row[j] = candidate
                    if predecessors:
                        pred[i][j] = pred[k][j]
    result = _view(list(chain.from_iterable(dist)), (n, n), "float64")
    if predecessors:
        return result, _view(list(chain.from_iterable(pred)), (n, n), "int32")
    return result


def floyd_warshall(
    csgraph,
    directed=True,
    return_predecessors=False,
    unweighted=False,
    overwrite=False,
):
    """Compute all-pairs paths using a dense distance table."""
    return _floyd(Graph(csgraph, directed), return_predecessors, unweighted)


def shortest_path(
    csgraph,
    method="auto",
    directed=True,
    return_predecessors=False,
    unweighted=False,
    overwrite=False,
    indices=None,
):
    """Compute shortest paths from selected vertices or all sources."""
    g = Graph(csgraph, directed)
    if method == "FW":
        if indices is not None:
            raise ValueError("Floyd-Warshall requires all sources")
        return _floyd(g, return_predecessors, unweighted)
    if method not in ("auto", "D", "BF", "J"):
        raise ValueError("Expected auto, D, BF, J or FW")
    return _paths(g, method, indices, return_predecessors, unweighted)
