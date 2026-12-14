"""Iterative graph walks, component labeling and spanning forests."""

import operator

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science.sparse._graph import NULL, Graph, UnionFind, _csr


def _weak(g):
    groups = UnionFind(g.n)
    for i, j, _ in g.edges():
        groups.merge(i, j)
    numbers = {}
    labels = [
        numbers.setdefault(groups.root(i), len(numbers)) for i in range(g.n)
    ]
    return len(numbers), labels


def _strong(g):
    # Tarjan's algorithm, with an explicit edge cursor for each open
    # vertex. A long chain cannot exhaust Python's recursion limit.
    idx, ptr, _ = g.out
    rank = [-1] * g.n
    low = [0] * g.n
    labels = [-1] * g.n
    active = []
    count = clock = 0
    for start in range(g.n):
        if rank[start] != -1:
            continue
        rank[start] = low[start] = clock
        clock += 1
        active.append(start)
        frames = [(start, ptr[start])]
        while frames:
            i, p = frames[-1]
            if p < ptr[i + 1]:
                j = idx[p]
                frames[-1] = (i, p + 1)
                if rank[j] < 0:
                    rank[j] = low[j] = clock
                    clock += 1
                    active.append(j)
                    frames.append((j, ptr[j]))
                elif labels[j] < 0:
                    low[i] = min(low[i], rank[j])
            else:
                frames.pop()
                if frames:
                    parent = frames[-1][0]
                    low[parent] = min(low[parent], low[i])
                if low[i] == rank[i]:
                    while True:
                        j = active.pop()
                        labels[j] = count
                        if j == i:
                            break
                    count += 1
    return count, labels


def connected_components(
    csgraph, directed=True, connection="weak", return_labels=True
):
    """Count weak or strong components and optionally label each vertex."""
    connection = connection.lower()
    if connection not in ("weak", "strong"):
        raise ValueError("Expected weak or strong connectivity")
    g = Graph(csgraph, True)
    n, labels = _strong(g) if directed and connection == "strong" else _weak(g)
    return (n, _view(labels, (g.n,), "int32")) if return_labels else n


def _walk(g, start, depth):
    start = operator.index(start)
    if not 0 <= start < g.n:
        raise IndexError("Starting vertex out of bounds")
    order = [start]
    pred = [NULL] * g.n
    pred[start] = start
    if depth:
        stack = [(start, g.neighbors(start))]
        while stack:
            i, neighbors = stack[-1]
            for j in neighbors:
                if pred[j] == NULL:
                    pred[j] = i
                    order.append(j)
                    stack.append((j, g.neighbors(j)))
                    break
            else:
                stack.pop()
    else:
        # Appending to the visit order also extends the pending FIFO queue.
        for i in order:
            for j in g.neighbors(i):
                if pred[j] == NULL:
                    pred[j] = i
                    order.append(j)
    pred[start] = NULL
    return order, pred


def _order(csgraph, i_start, directed, return_predecessors, depth):
    order, pred = _walk(Graph(csgraph, directed), i_start, depth)
    a = _view(order, (len(order),), "int32")
    return (
        (a, _view(pred, (len(pred),), "int32")) if return_predecessors else a
    )


def breadth_first_order(
    csgraph, i_start, directed=True, return_predecessors=True
):
    """Visit reachable vertices in breadth-first order."""
    return _order(csgraph, i_start, directed, return_predecessors, False)


def depth_first_order(
    csgraph, i_start, directed=True, return_predecessors=True
):
    """Visit reachable vertices in depth-first order."""
    return _order(csgraph, i_start, directed, return_predecessors, True)


def _tree(g, pred):
    # A vertex has at most one parent, so at most n weights are needed
    # even when the original graph has many edges per vertex.
    weights = [None] * g.n
    for i, j, v in g.edges():
        # SciPy's undirected tree reconstruction minimizes over nonzero
        # weights, using infinity if both directions have zero weight.
        if len(g.adjacency) == 2 and not v:
            v = float("inf")
        if pred[j] == i and (weights[j] is None or v < weights[j]):
            weights[j] = float(v)
    children = [[] for _ in range(g.n)]
    for j, i in enumerate(pred):
        if i != NULL:
            if weights[j] is None:
                raise ValueError("Predecessor does not describe a graph edge")
            children[i].append(j)
    indices, values, ptr = [], [], [0]
    for row in children:
        indices.extend(row)
        values.extend(weights[j] for j in row)
        ptr.append(len(indices))
    return _csr(g.n, indices, ptr, values)


def reconstruct_path(csgraph, predecessors, directed=True):
    """Reconstruct a weighted CSR tree from a predecessor vector."""
    g = Graph(csgraph, directed)
    pred = real_array(predecessors)
    if pred.shape != (g.n,) or pred.dtype.kind not in "iu":
        raise ValueError("Expected one integer predecessor per vertex")
    return _tree(g, list(pred._flat()))


def breadth_first_tree(csgraph, i_start, directed=True):
    """Build the weighted tree of breadth-first discovery edges."""
    g = Graph(csgraph, directed)
    return _tree(g, _walk(g, i_start, False)[1])


def depth_first_tree(csgraph, i_start, directed=True):
    """Build the weighted tree of depth-first discovery edges."""
    g = Graph(csgraph, directed)
    return _tree(g, _walk(g, i_start, True)[1])


def minimum_spanning_tree(csgraph, overwrite=False):
    """Select an undirected minimum spanning forest by Kruskal's algorithm."""
    g = Graph(csgraph, True)
    groups = UnionFind(g.n)
    idx, ptr, weights = g.out
    # Stable input order breaks ties between opposite directions. Preserve
    # the selected direction in the output, including asymmetric inputs.
    sources = [i for i in range(g.n) for _ in range(ptr[i], ptr[i + 1])]
    selected = []
    for p in sorted(range(len(idx)), key=weights.__getitem__):
        if groups.merge(sources[p], idx[p]):
            selected.append(p)
            if len(selected) == g.n - 1:
                break
    selected.sort()
    indices, data, indptr = [], [], [0] * (g.n + 1)
    for p in selected:
        if weights[p]:
            indices.append(idx[p])
            data.append(float(weights[p]))
            indptr[sources[p] + 1] += 1
    for i in range(g.n):
        indptr[i + 1] += indptr[i]
    return _csr(g.n, indices, indptr, data)
