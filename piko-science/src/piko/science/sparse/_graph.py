"""Numeric graph conversion and shared adjacency storage."""

import math

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science.sparse._arithmetic import _arrays
from piko.science.sparse._arrays import _make, issparse
from piko.science.sparse._storage import index_dtype

NULL = -9999


def _check(a):
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A graph must be a square matrix")
    if a.dtype.kind == "c":
        raise TypeError("Graph weights must be real")


def _csr(n, indices, ptr, data):
    size = (len(data),)
    width = index_dtype((n, n), nnz=len(data))
    parts = (_view(indices, size, width), _view(ptr, (n + 1,), width))
    return _make("csr", (n, n), _view(data, size, "float64"), parts)


def csgraph_from_dense(graph, null_value=0, nan_null=True, infinity_null=True):
    """Convert a dense adjacency matrix to CSR while preserving valid zero edges."""
    a = real_array(graph)
    _check(a)
    n = a.shape[0]
    indices, ptr, data = [], [0], []
    flat = a._flat()
    threshold = None
    if null_value is not None and math.isfinite(null_value):
        threshold = 1.0e-8 + 1.0e-5 * abs(null_value)
    for _ in range(n):
        for j in range(n):
            v = float(next(flat))
            if (nan_null and math.isnan(v)) or (
                infinity_null and math.isinf(v)
            ):
                continue
            if threshold is not None and abs(v - null_value) <= threshold:
                continue
            indices.append(j)
            data.append(v)
        ptr.append(len(data))
    return _csr(n, indices, ptr, data)


def csgraph_to_dense(csgraph, null_value=0):
    """Expand a sparse graph, filling absent edges with the chosen sentinel."""
    if not issparse(csgraph):
        raise ValueError("Expected a sparse graph")
    _check(csgraph)
    n = csgraph.shape[0]
    data = [None] * (n * n)
    idx, ptr, weights = _arrays(csgraph.tocsr())
    for i in range(n):
        for p in range(ptr[i], ptr[i + 1]):
            k = i * n + idx[p]
            if data[k] is None or weights[p] < data[k]:
                data[k] = float(weights[p])
    fill = float(null_value)
    for i, v in enumerate(data):
        if v is None:
            data[i] = fill
    return _view(data, (n, n), "float64")


class Graph:
    """Hold CSR buffers and optionally a reverse adjacency for undirected walks."""

    def __init__(self, a, directed):
        if issparse(a):
            _check(a)
            # Visit the existing compressed direction first for undirected
            # CSC input. This also preserves traversal order in tied walks.
            a = a.T if not directed and a.format == "csc" else a.tocsr()
        else:
            a = csgraph_from_dense(a)
        self.n = a.shape[0]
        self.out = _arrays(a)
        self.adjacency = (
            (self.out,) if directed else (self.out, _arrays(a.T.tocsr()))
        )

    def neighbors(self, i):
        for idx, ptr, _ in self.adjacency:
            for p in range(ptr[i], ptr[i + 1]):
                yield idx[p]

    def edges(self):
        for idx, ptr, weight in self.adjacency:
            for i in range(self.n):
                for p in range(ptr[i], ptr[i + 1]):
                    yield i, idx[p], weight[p]


class UnionFind:
    """Merge components by size and shorten paths during lookups."""

    def __init__(self, n):
        self.parent = [-1] * n

    def root(self, v):
        parent = self.parent
        while parent[v] >= 0:
            w = parent[v]
            if parent[w] >= 0:
                parent[v] = parent[w]
            v = w
        return v

    def merge(self, u, v):
        a, b = self.root(u), self.root(v)
        if a == b:
            return False
        parent = self.parent
        if parent[a] > parent[b]:
            a, b = b, a
        parent[a] += parent[b]
        parent[b] = a
        return True
