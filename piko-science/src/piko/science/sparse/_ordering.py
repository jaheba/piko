"""Bandwidth reduction by degree-ordered graph traversal."""

from piko.np._array import _view
from piko.science.sparse._arithmetic import _arrays
from piko.science.sparse._arrays import issparse


def reverse_cuthill_mckee(graph, symmetric_mode=False):
    """Return a symmetric permutation intended to reduce matrix bandwidth."""
    if (
        not issparse(graph)
        or graph.ndim != 2
        or graph.shape[0] != graph.shape[1]
    ):
        raise ValueError("Expected a square sparse graph")
    a = graph.tocsr()
    if not symmetric_mode:
        a = a + a.T
    idx, ptr, _ = _arrays(a)
    n = a.shape[0]
    degree = [
        ptr[i + 1] - ptr[i] + (i in idx[ptr[i] : ptr[i + 1]]) for i in range(n)
    ]
    seen = bytearray(n)
    order = []
    cursor = 0
    for start in sorted(range(n), key=degree.__getitem__):
        if seen[start]:
            continue
        seen[start] = 1
        order.append(start)
        while cursor < len(order):
            i = order[cursor]
            cursor += 1
            children = []
            for p in range(ptr[i], ptr[i + 1]):
                j = idx[p]
                if not seen[j]:
                    seen[j] = 1
                    children.append(j)
            children.sort(key=degree.__getitem__)
            order.extend(children)
    order.reverse()
    return _view(order, (n,), a.indices.dtype)
