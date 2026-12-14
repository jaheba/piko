"""Dual-tree traversal for radius searches and pair histograms."""

import math
from bisect import bisect_left
from itertools import accumulate

from piko.np._array import _view
from piko.science._axis import real_array


def box_bounds(low, high, left, right, metric, box):
    # The interval of absolute displacements is [gap,span]. On a
    # periodic axis its maximum wrapped distance can be attained in
    # the interior, at exactly half the circumference.
    near = []
    far = []
    for i, (lo, hi, u, v) in enumerate(zip(low, high, left, right)):
        gap = max(0.0, u - hi, lo - v)
        span = max(hi - u, v - lo)
        if box and box[i]:
            length = box[i]
            if gap >= length / 2:
                gap, span = length - span, length - gap
            elif span > length / 2:
                gap, span = min(gap, length - span), length / 2
        near.append(gap)
        far.append(span)
    origin = (0.0,) * len(near)
    return metric(origin, near), metric(origin, far)


def _blocks(first, second, metric, edges, *, eps=0.0, triangular=False):
    """Emit disjoint node pairs with a known bin, or leaves for direct tests."""
    stack = [(first._root, second._root)]
    while stack:
        a, b = stack.pop()
        minimum, maximum = box_bounds(
            a.low, a.high, b.low, b.high, metric, first._box
        )
        # Approximate radius queries have exactly one bin.
        index = bisect_left(edges, minimum * (1 + eps))
        if index == len(edges):
            continue
        if maximum <= edges[index] * (1 + eps):
            yield a, b, index
        elif a.axis < 0 and b.axis < 0:
            yield a, b, None
        elif triangular and a is b:
            stack.extend(
                ((a.left, a.left), (a.left, a.right), (a.right, a.right))
            )
        elif b.axis < 0 or (
            a.axis >= 0 and a.stop - a.start >= b.stop - b.start
        ):
            stack.extend(((a.left, b), (a.right, b)))
        else:
            stack.extend(((a, b.left), (a, b.right)))


def nearby(first, second, r, metric, eps, *, triangular=False):
    """Yield point indices within the radius, optionally excluding the diagonal."""
    if not r >= 0:
        raise ValueError("Radius must be nonnegative")
    for a, b, index in _blocks(
        first, second, metric, [r], eps=eps, triangular=triangular
    ):
        right = second._order[b.start : b.stop]
        for offset in range(a.start, a.stop):
            i = first._order[offset]
            point = first._points[i]
            start = offset - a.start + 1 if triangular and a is b else 0
            for pos in range(start, len(right)):
                j = right[pos]
                if index is not None or metric(point, second._points[j]) <= r:
                    yield i, j


def _weights(tree, values):
    if values is None:
        return None
    a = real_array(values)
    if a.shape != (tree.n,):
        raise ValueError("Expected one weight per data point")
    return list(map(float, a._flat()))


def _sums(tree, weights):
    if weights is None:
        return lambda node: node.stop - node.start
    # Sum leaves once, then combine children bottom-up. A prefix difference
    # could lose small weights after a very heavy unrelated point.
    totals = {}
    stack = [tree._root]
    nodes = []
    while stack:
        node = stack.pop()
        nodes.append(node)
        if node.axis >= 0:
            stack.extend((node.left, node.right))
    for node in reversed(nodes):
        if node.axis < 0:
            value = math.fsum(
                weights[tree._order[i]] for i in range(node.start, node.stop)
            )
        else:
            value = totals[node.left] + totals[node.right]
        totals[node] = value
    return totals.__getitem__


def count(first, second, r, metric, weights, cumulative):
    a = real_array(r)
    if a.ndim > 1:
        raise ValueError("Expected a scalar radius or a vector of bin edges")
    radii = list(a._flat())
    if not all(v >= 0 for v in radii):
        raise ValueError("Radii must be nonnegative")
    edges = sorted(radii)
    if not cumulative and edges != radii:
        raise ValueError("Bin edges must be nondecreasing")
    if isinstance(weights, tuple):
        left, right = weights
    else:
        if weights is not None and first is not second:
            raise ValueError("Use a pair of weight arrays for distinct trees")
        left = right = weights
    u = _weights(first, left)
    v = u if first is second and left is right else _weights(second, right)
    weighted = u is not None or v is not None
    bins = [0.0 if weighted else 0] * len(edges)
    total_a = _sums(first, u)
    total_b = total_a if first is second and u is v else _sums(second, v)
    for x, y, index in _blocks(first, second, metric, edges):
        if index is not None:
            bins[index] += total_a(x) * total_b(y)
            continue
        for i in first._order[x.start : x.stop]:
            point = first._points[i]
            w = u[i] if u is not None else 1
            for pos in range(y.start, y.stop):
                j = second._order[pos]
                k = bisect_left(edges, metric(point, second._points[j]))
                if k < len(edges):
                    bins[k] += w if v is None else w * v[j]
    if not a.ndim:
        return bins[0]
    if cumulative:
        sums = list(accumulate(bins))
        bins = [sums[bisect_left(edges, edge)] for edge in radii]
    return _view(bins, a.shape, "float64" if weighted else "int64")
