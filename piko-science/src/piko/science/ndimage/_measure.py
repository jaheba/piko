"""Reductions by image label without allocating a dense label range."""

import math
import warnings
from statistics import median as _median

from piko.np._array import _broadcast_shape, _result, _strides
from piko.science._axis import broadcast_view, real_array
from piko.science._center import centered, deviation_scale


class _Groups:
    """Map requested labels to compact accumulator slots, preserving duplicates."""

    def __init__(self, input, labels, index):
        data = real_array(input)
        self.data, self.labels = data, None
        self.multiple = False
        self.order = [0]
        self.count = 1
        self.slots = None
        if labels is None:
            return
        keys = real_array(labels)
        shape = _broadcast_shape(data, keys)
        self.data = broadcast_view(data, shape)
        self.labels = broadcast_view(keys, shape)
        if index is not None:
            requested = real_array(index)
            if requested.ndim > 1:
                raise ValueError("Expected a scalar or vector of labels")
            self.multiple = requested.ndim == 1
            self.slots = {}
            self.order = [
                self.slots.setdefault(v, len(self.slots))
                for v in requested._flat()
            ]
            self.count = len(self.slots)

    def records(self):
        if self.labels is None:
            for i, v in enumerate(self.data._flat()):
                yield 0, i, v
            return
        for i, (v, key) in enumerate(
            zip(self.data._flat(), self.labels._flat())
        ):
            if self.slots is None:
                if key > 0:
                    yield 0, i, v
            else:
                slot = self.slots.get(key)
                if slot is not None:
                    yield slot, i, v

    def numbers(self, values, dtype="float64"):
        if self.multiple:
            return _result(
                (values[i] for i in self.order), (len(self.order),), dtype
            )
        return _result(values, (), dtype)

    def coordinates(self, values):
        return [values[i] for i in self.order] if self.multiple else values[0]

    def samples(self):
        buckets = [[] for _ in range(self.count)]
        for group, _, v in self.records():
            buckets[group].append(v)
        return buckets


def sum_labels(input, labels=None, index=None):
    """Sum samples globally, over positive labels, or for specified labels."""
    groups = _Groups(input, labels, index)
    if not groups.multiple:
        dtype = groups.data.dtype
        if dtype.kind in "biu":
            dtype = "uint64" if dtype.kind == "u" else "int64"
        total = sum(v for _, _, v in groups.records())
        return groups.numbers([total], dtype)
    totals = [0.0] * groups.count
    for group, _, v in groups.records():
        totals[group] += v
    return groups.numbers(totals)


def _statistic(input, labels, index, method):
    groups = _Groups(input, labels, index)
    result = []
    for sample in groups.samples():
        if not sample:
            warnings.warn("Empty label group", RuntimeWarning, stacklevel=3)
            result.append(math.nan)
        elif method == "median":
            result.append(
                math.nan if any(map(math.isnan, sample)) else _median(sample)
            )
        elif method == "mean":
            result.append(sum(sample) / len(sample))
        elif not all(map(math.isfinite, sample)):
            result.append(math.nan)
        else:
            _, delta = centered(sample)
            if method == "variance":
                result.append(math.sumprod(delta, delta) / len(sample))
            else:
                result.append(deviation_scale(delta, 0))
    dtype = (
        groups.data.dtype
        if method == "median" and groups.data.dtype.kind == "f"
        else "float64"
    )
    return groups.numbers(result, dtype)


def mean(input, labels=None, index=None):
    """Return the arithmetic mean for each requested label."""
    return _statistic(input, labels, index, "mean")


def median(input, labels=None, index=None):
    """Return the median for each requested label."""
    return _statistic(input, labels, index, "median")


def variance(input, labels=None, index=None):
    """Return population variance for each requested label."""
    return _statistic(input, labels, index, "variance")


def standard_deviation(input, labels=None, index=None):
    """Return population standard deviation for each requested label."""
    return _statistic(input, labels, index, "std")


def center_of_mass(input, labels=None, index=None):
    """Compute mass-weighted coordinates, allowing negative masses."""
    groups = _Groups(input, labels, index)
    shape = groups.data.shape
    strides = _strides(shape)
    masses = [0.0] * groups.count
    moments = [[0.0] * len(shape) for _ in masses]
    for group, i, v in groups.records():
        masses[group] += v
        totals = moments[group]
        for j, (stride, n) in enumerate(zip(strides, shape)):
            totals[j] += (i // stride % n) * v

    centers = []
    for mass, totals in zip(masses, moments):
        if not mass:
            warnings.warn("Zero total mass", RuntimeWarning, stacklevel=2)
            centers.append(
                tuple(
                    math.copysign(math.inf, v) if v else math.nan
                    for v in totals
                )
            )
        else:
            centers.append(tuple(v / mass for v in totals))
    return groups.coordinates(centers)


def _extrema(input, labels, index, need_min, need_max, positions):
    groups = _Groups(input, labels, index)
    low, high = [None] * groups.count, [None] * groups.count
    first, last = [0] * groups.count, [0] * groups.count
    for g, i, v in groups.records():
        if need_min and (low[g] is None or v < low[g] or math.isnan(v)):
            low[g], first[g] = v, i
        if need_max and (
            high[g] is None
            or v > high[g]
            or (groups.multiple and v == high[g])
            or math.isnan(v)
        ):
            high[g], last[g] = v, i
    if not groups.multiple and (low if need_min else high)[0] is None:
        raise ValueError("Cannot find extrema of an empty region")

    def numbers(values):
        return groups.numbers(
            [0 if v is None else v for v in values], groups.data.dtype
        )

    def locations(indices):
        shape = groups.data.shape
        layout = tuple(zip(_strides(shape), shape))
        return groups.coordinates(
            [tuple(i // s % n if n else 0 for s, n in layout) for i in indices]
        )

    if need_min and need_max:
        return numbers(low), numbers(high), locations(first), locations(last)
    if positions:
        return locations(first if need_min else last)
    return numbers(low if need_min else high)


def extrema(input, labels=None, index=None):
    """Return minima, maxima and their respective coordinates."""
    return _extrema(input, labels, index, True, True, True)


def minimum(input, labels=None, index=None):
    """Return the minimum value for each requested label."""
    return _extrema(input, labels, index, True, False, False)


def maximum(input, labels=None, index=None):
    """Return the maximum value for each requested label."""
    return _extrema(input, labels, index, False, True, False)


def minimum_position(input, labels=None, index=None):
    """Return the coordinates of a minimum in each requested region."""
    return _extrema(input, labels, index, True, False, True)


def maximum_position(input, labels=None, index=None):
    """Return the coordinates of a maximum in each requested region."""
    return _extrema(input, labels, index, False, True, True)
