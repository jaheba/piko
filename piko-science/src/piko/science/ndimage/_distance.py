"""Exact Euclidean distance and feature transforms in linear time."""

import math

from piko.np._array import _is_masked, _strides, _view
from piko.science._axis import numeric_array
from piko.science.ndimage._core import expand

from piko import np


def _binary_sites(cost):
    # On the first axis the only finite site cost is zero. Adjacent
    # sites meet at their midpoint, with the earlier site winning ties.
    last = -1
    best = []
    for i, value in enumerate(cost):
        if not value:
            if last >= 0:
                best.extend([last] * ((i + last) // 2 + 1 - len(best)))
            last = i
    if last < 0:
        return None
    best.extend([last] * (len(cost) - len(best)))
    return best


def _envelope(cost, weight, squares, integral):
    # Felzenszwalb & Huttenlocher (2012): every site j contributes a
    # parabola cost[j] + weight * (x-j)^2. In site order, intersections
    # on the lower envelope must increase. Each site is removed at most once.
    if not weight:
        winner = cost.index(min(cost))
        return [winner] * len(cost)
    sites, starts = [], []
    for j, value in enumerate(cost):
        if value == math.inf:
            continue
        cross = -math.inf
        while sites:
            i = sites[-1]
            cross = (i + j) / 2 + (value - cost[i]) / (2 * weight * (j - i))
            if cross > starts[-1]:
                break
            sites.pop()
            starts.pop()
        starts.append(cross if sites else -math.inf)
        sites.append(j)
    if not sites:
        return None
    starts.append(math.inf)
    best = []
    position = 0
    if integral:
        for i in range(len(cost)):
            while i > starts[position + 1]:
                position += 1
            best.append(sites[position])
        return best
    # With nonintegral sampling a rounded intersection can move across
    # a pixel center. Compare squared distances there to resolve ties.
    for i in range(len(cost)):
        while position + 1 < len(sites):
            j, k = sites[position], sites[position + 1]
            if cost[k] + squares[i - k] >= cost[j] + squares[i - j]:
                break
            position += 1
        best.append(sites[position])
    return best


def _transform(cost, nearest, shape, spacing):
    # Work in place one line at a time. A single flat site ID suffices
    # during the passes, regardless of the image rank.
    first = True
    integral = all(step.is_integer() for step in spacing)
    for n, stride, step in zip(shape, _strides(shape), spacing):
        if n < 2:
            continue
        weight = step * step
        squares = [(i * step) ** 2 for i in range(n)]
        squares.extend(squares[:0:-1])
        block = n * stride
        for start in range(0, len(cost), block):
            for base in range(start, start + stride):
                line = slice(base, base + block, stride)
                values = cost[line]
                if first and weight:
                    sites = _binary_sites(values)
                else:
                    sites = _envelope(values, weight, squares, integral)
                if sites is None:
                    continue
                cost[line] = [
                    values[j] + squares[i - j] for i, j in enumerate(sites)
                ]
                if nearest is not None:
                    previous = nearest[line]
                    nearest[line] = [previous[j] for j in sites]
        first = False


def _output(a, requested, name, shape, dtype):
    if a is None:
        return
    if not requested:
        raise RuntimeError(f"return_{name} must be True if {name} is supplied")
    if (
        not isinstance(a, np.ndarray)
        or _is_masked(a)
        or a.shape != shape
        or a.dtype != dtype
    ):
        raise RuntimeError(f"{name} must have shape {shape} and dtype {dtype}")


def distance_transform_edt(
    input,
    sampling=None,
    return_distances=True,
    return_indices=False,
    distances=None,
    indices=None,
):
    """Compute Euclidean distances to background pixels and their coordinates."""
    a = numeric_array(input)
    if not a.ndim:
        a = a.reshape(1)
    if not return_distances and not return_indices:
        raise RuntimeError("Request distances, indices or both")
    _output(distances, return_distances, "distances", a.shape, "float64")
    _output(indices, return_indices, "indices", (a.ndim,) + a.shape, "int32")
    spacing = [
        abs(float(v))
        for v in expand(1.0 if sampling is None else sampling, a.ndim)
    ]
    if not all(map(math.isfinite, spacing)):
        raise ValueError("Sampling must be finite")
    largest = max(spacing)
    scale = largest if largest and not 1e-100 <= largest <= 1e100 else 1.0
    spacing = [step / scale for step in spacing]
    cost = [math.inf if v else 0.0 for v in a._flat()]
    nearest = None
    background = 0.0 in cost
    if background:
        if return_indices:
            nearest = list(range(a.size))
        _transform(cost, nearest, a.shape, spacing)
    elif a.size and return_distances:
        # Without a background site SciPy measures from (-1, 0, ..., 0).
        for i in range(a.size):
            cost[i] = 0.0
        for axis, (n, stride, step) in enumerate(
            zip(a.shape, _strides(a.shape), spacing)
        ):
            for i in range(a.size):
                delta = (i // stride % n + (axis == 0)) * step
                cost[i] += delta * delta

    results = []
    if return_distances:
        for i, v in enumerate(cost):
            cost[i] = math.sqrt(v) * scale
        values = _view(cost, a.shape, "float64")
        if distances is None:
            results.append(values)
        else:
            distances[...] = values
    if return_indices:
        if nearest is None:
            data = [-1] * a.size + [0] * ((a.ndim - 1) * a.size)
        else:
            data = []
            for n, stride in zip(a.shape, _strides(a.shape)):
                data.extend(site // stride % n for site in nearest)
        coords = _view(data, (a.ndim,) + a.shape, "int32")
        if indices is None:
            results.append(coords)
        else:
            indices[...] = coords
    if len(results) == 2:
        return tuple(results)
    return results[0] if results else None
