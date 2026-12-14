"""Median-split spatial index for repeated searches on real point clouds."""

import heapq
import math
import operator
from dataclasses import dataclass

from piko.np._array import _view
from piko.science._axis import Vectors, real_array
from piko.science.spatial._pairs import box_bounds, count, nearby
from piko.science.spatial.distance import _minkowski

from piko import np


@dataclass(slots=True, eq=False)
class _Node:
    start: int
    stop: int
    low: tuple
    high: tuple
    axis: int = -1
    split: float = 0.0
    left: _Node | None = None
    right: _Node | None = None


def _bounds(points, indices, m):
    if not indices:
        return (0.0,) * m, (0.0,) * m
    columns = list(zip(*(points[i] for i in indices)))
    return tuple(map(min, columns)), tuple(map(max, columns))


def _build(points, order, leafsize, m, compact, balanced):
    low, high = _bounds(points, order, m)
    root = _Node(0, len(order), low, high)
    stack = [root]
    size = 1
    while stack:
        node = stack.pop()
        start, stop = node.start, node.stop
        if stop - start <= leafsize:
            continue
        indices = order[start:stop]
        low, high = node.low, node.high
        # The widest dimension limits the aspect ratio of child cells.
        axis = max(range(m), key=lambda j: high[j] - low[j])
        if high[axis] == low[axis]:
            continue
        indices.sort(key=lambda i: points[i][axis])
        first, last = points[indices[0]][axis], points[indices[-1]][axis]
        if first == last:
            # An inherited cell can span empty space. Retry with tight
            # bounds to avoid splitting a degenerate point cloud forever.
            node.low, node.high = _bounds(points, indices, m)
            stack.append(node)
            continue
        mid = len(indices) // 2
        split = points[indices[mid]][axis]
        if not balanced:
            split = max(first, min(last, low[axis] / 2 + high[axis] / 2))
            mid = next(
                i
                for i, idx in enumerate(indices)
                if points[idx][axis] >= split
            )
            if mid == 0:
                mid = 1
        order[start:stop] = indices
        if compact:
            left_bounds = _bounds(points, indices[:mid], m)
            right_bounds = _bounds(points, indices[mid:], m)
        else:
            left_bounds = low, high[:axis] + (split,) + high[axis + 1 :]
            right_bounds = low[:axis] + (split,) + low[axis + 1 :], high
        node.axis, node.split = axis, split
        node.left = _Node(start, start + mid, *left_bounds)
        node.right = _Node(start + mid, stop, *right_bounds)
        stack.extend((node.left, node.right))
        size += 2
    return root, size


def _metric(box, p, eps=0.0, workers=1):
    if workers not in (1, None):
        raise NotImplementedError("Only single-worker queries are supported")
    if not p >= 1 or not eps >= 0:
        raise ValueError("Expected p >= 1 and eps >= 0")
    metric = _minkowski(p, None)
    if not box:
        return metric
    origin = (0.0,) * len(box)

    def periodic(x, y):
        deltas = []
        for u, v, length in zip(x, y, box):
            delta = abs(u - v)
            if length and delta > length / 2:
                delta = length - delta
            deltas.append(delta)
        return metric(origin, deltas)

    return periodic


def _wrap(point, box):
    return tuple(x % length if length else x for x, length in zip(point, box))


def _ranks(k):
    if isinstance(k, (list, tuple, np.ndarray)):
        ranks = tuple(map(operator.index, k))
        if not ranks or min(ranks) < 1:
            raise ValueError("Neighbor ranks must be positive")
        return ranks, (len(ranks),)
    k = operator.index(k)
    if k < 1:
        raise ValueError("Expected a positive number of neighbors")
    return range(1, k + 1), () if k == 1 else (k,)


class KDTree:
    """Index the rows of a finite, two-dimensional point array."""

    def __init__(
        self,
        data,
        leafsize=10,
        compact_nodes=True,
        copy_data=False,
        balanced_tree=True,
        boxsize=None,
    ):
        """Partition points into leaves along the widest coordinate."""
        a = real_array(data)
        if a.ndim != 2 or a.shape[1] == 0:
            raise ValueError("Expected an (n, m) point matrix with m > 0")
        self.leafsize = operator.index(leafsize)
        if self.leafsize < 1:
            raise ValueError("leafsize must be positive")
        self.n, self.m = a.shape
        self.boxsize = None
        self.data = np.array(a, dtype="float64", copy=True)
        self._points = list(Vectors(self.data, 1))
        if not all(map(math.isfinite, self.data._flat())):
            raise ValueError("Point coordinates must be finite")
        self._order = list(range(self.n))
        self._root, self.size = _build(
            self._points,
            self._order,
            self.leafsize,
            self.m,
            compact_nodes,
            balanced_tree,
        )
        self.mins = np.asarray(self._root.low)
        self.maxes = np.asarray(self._root.high)
        self.indices = np.asarray(self._order, dtype="int64")
        self._box = None
        if boxsize is not None:
            lengths = tuple(
                map(float, real_array(boxsize)._broadcast((self.m,)))
            )
            for length, lo, hi in zip(
                lengths, self._root.low, self._root.high
            ):
                if not math.isfinite(length) or length < 0:
                    raise ValueError(
                        "Box lengths must be finite and nonnegative"
                    )
                if length and (lo < 0 or hi >= length):
                    raise ValueError(
                        "Periodic data must satisfy 0 <= x < boxsize"
                    )
            self.boxsize = np.asarray(lengths)
            if any(lengths):
                self._box = lengths

    def _queries(self, x):
        a = real_array(x)
        if not a.ndim or a.shape[-1] != self.m:
            raise ValueError("Last axis must match the coordinate dimension")
        if not all(map(math.isfinite, a._flat())):
            raise ValueError("Query points must be finite")
        return Vectors(a, -1)

    def _nearest(self, point, count, metric, bound, eps):
        # The maximum heap stores only the best k (distance, index) pairs.
        # Visit the near child first, then recheck the far child's lower
        # bound against the improved cutoff before descending.
        if self._box:
            point = _wrap(point, self._box)
        best = []
        cutoff = bound
        pending = [(self._root, 0.0)]
        order, points = self._order, self._points
        while pending:
            node, lower = pending.pop()
            if lower > cutoff:
                continue
            while node.axis >= 0:
                axis = node.axis
                value = point[axis]
                if value < node.split:
                    near, far = node.left, node.right
                    gap = far.low[axis] - value
                else:
                    near, far = node.right, node.left
                    gap = value - far.high[axis]
                if self._box and self._box[axis]:
                    # The far child can be closer across the periodic seam.
                    span = max(value - far.low[axis], far.high[axis] - value)
                    gap = min(gap, self._box[axis] - span)
                if gap <= cutoff:
                    pending.append((far, max(lower, gap)))
                node = near
            for j in range(node.start, node.stop):
                index = order[j]
                distance = metric(point, points[index])
                if distance >= bound or distance > cutoff:
                    continue
                pair = distance, index
                if len(best) < count:
                    heapq.heappush_max(best, pair)
                elif pair < best[0]:
                    heapq.heapreplace_max(best, pair)
                if len(best) == count:
                    cutoff = best[0][0] / (1 + eps)
        best.sort()
        return best

    def query(
        self, x, k=1, eps=0.0, p=2.0, distance_upper_bound=math.inf, workers=1
    ):
        """Return nearest distances and indices for one point or a batch."""
        metric = _metric(self._box, p, eps, workers)
        vectors = self._queries(x)
        ranks, trailing = _ranks(k)
        count = max(ranks)
        distances, indices = [], []
        for point in vectors:
            best = self._nearest(
                point, count, metric, distance_upper_bound, eps
            )
            for rank in ranks:
                d, i = (
                    best[rank - 1] if rank <= len(best) else (math.inf, self.n)
                )
                distances.append(d)
                indices.append(i)
        shape = vectors.outer + trailing
        if not shape:
            return float(distances[0]), indices[0]
        return _view(distances, shape, "float64"), _view(
            indices, shape, "int64"
        )

    def _ball(self, point, r, metric, eps, only_count):
        if not r >= 0:
            raise ValueError("Radius must be nonnegative")
        if self._box:
            point = _wrap(point, self._box)
        inside, outside = r * (1 + eps), r / (1 + eps)
        hits = []
        count = 0
        stack = [self._root]
        order, points = self._order, self._points
        while stack:
            node = stack.pop()
            if node.axis >= 0:
                minimum, maximum = box_bounds(
                    point, point, node.low, node.high, metric, self._box
                )
                if minimum > outside:
                    continue
                if maximum <= inside:
                    if only_count:
                        count += node.stop - node.start
                    else:
                        hits.extend(order[node.start : node.stop])
                    continue
                axis = node.axis
                if self._box and self._box[axis]:
                    stack.extend((node.left, node.right))
                    continue
                if node.right.low[axis] - point[axis] <= outside:
                    stack.append(node.right)
                if point[axis] - node.left.high[axis] <= outside:
                    stack.append(node.left)
                continue
            for j in range(node.start, node.stop):
                index = order[j]
                if metric(point, points[index]) <= r:
                    if only_count:
                        count += 1
                    else:
                        hits.append(index)
        return count if only_count else hits

    def query_ball_point(
        self,
        x,
        r,
        p=2.0,
        eps=0.0,
        workers=1,
        return_sorted=None,
        return_length=False,
    ):
        """Find indices or counts of points within each broadcast radius."""
        metric = _metric(self._box, p, eps, workers)
        vectors = self._queries(x)
        radii = real_array(r)._broadcast(vectors.outer)
        results = []
        sort = bool(vectors.outer) if return_sorted is None else return_sorted
        for point, radius in zip(vectors, radii, strict=True):
            matches = self._ball(point, radius, metric, eps, return_length)
            if sort and not return_length:
                matches.sort()
            results.append(matches)
        if not vectors.outer:
            return results[0]
        return _view(
            results, vectors.outer, "int64" if return_length else "object"
        )

    def _check_tree(self, other):
        if not isinstance(other, KDTree) or self.m != other.m:
            raise ValueError(
                "Expected a tree with the same coordinate dimension"
            )

        if self._box != other._box:
            raise ValueError("Both trees must use the same periodic box")

    def query_ball_tree(self, other, r, p=2.0, eps=0.0):
        """List neighbors in another tree for each original data point."""
        self._check_tree(other)
        metric = _metric(self._box, p, eps)
        result = [[] for _ in range(self.n)]
        for i, j in nearby(self, other, r, metric, eps):
            result[i].append(j)
        for matches in result:
            matches.sort()
        return result

    def count_neighbors(self, other, r, p=2.0, weights=None, cumulative=True):
        """Count ordered pairs in one or more radius bins, optionally weighted."""
        self._check_tree(other)
        return count(
            self, other, r, _metric(self._box, p), weights, cumulative
        )

    def query_pairs(self, r, p=2.0, eps=0.0, output_type="set"):
        """Find distinct index pairs within a radius, with the smaller index first."""
        metric = _metric(self._box, p, eps)
        if output_type not in ("set", "ndarray"):
            raise ValueError("Expected output_type='set' or 'ndarray'")
        pairs = (
            (i, j) if i < j else (j, i)
            for i, j in nearby(self, self, r, metric, eps, triangular=True)
        )
        if output_type == "set":
            return set(pairs)
        data = [i for pair in pairs for i in pair]
        return _view(data, (len(data) // 2, 2), "int64")
