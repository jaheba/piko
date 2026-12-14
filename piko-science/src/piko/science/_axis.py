"""Operate on whole vectors, including strided views, without scalar indexing."""

import math
from itertools import batched
from math import prod

from piko.np._array import _axis_index, _broadcast_shape, _is_masked, _view

from piko import np


def numeric_array(a):
    if _is_masked(a):
        raise TypeError("Masked arrays are not supported")
    a = np.asarray(a)
    if a.dtype.kind not in "biufc":
        raise TypeError("Expected numeric data")
    return a


def real_array(a):
    a = numeric_array(a)
    if a.dtype.kind == "c":
        raise TypeError("Expected real numeric data")
    return a


def floats(values, shape, dtype="float64"):
    # The kernels produce native doubles. Only narrow when explicitly needed.
    if len(values) != prod(shape):
        raise ValueError("Output length does not match the requested shape")
    out = _view(values, shape, "float64")
    return out if dtype != "float32" else out.astype("float32")


def broadcast_view(a, shape):
    """Expand singleton dimensions without materializing repeated values."""
    if a.shape == shape:
        return a
    leading = len(shape) - a.ndim
    strides = (0,) * leading + tuple(
        0 if n == 1 else step for n, step in zip(a.shape, a._strides)
    )
    return _view(a._data, shape, a.dtype, strides, a._offset)


def _rows(array, length, outer):
    if not length:
        for _ in range(prod(outer)):
            yield ()
    else:
        yield from batched(array._flat(), length, strict=True)


class Reduction:
    """Group any set of axes into rows, retaining a view of strided input."""

    def __init__(self, a, axis):
        if axis is None:
            axes = tuple(range(a.ndim))
        elif isinstance(axis, tuple):
            axes = tuple(sorted(_axis_index(i, a.ndim) for i in axis))
            if len(set(axes)) != len(axes):
                raise ValueError("Duplicate reduction axis")
        else:
            axes = (_axis_index(axis, a.ndim),)
        kept = tuple(i for i in range(a.ndim) if i not in axes)
        self.order = kept + axes
        self.array = (
            a
            if self.order == tuple(range(a.ndim))
            else a.transpose(self.order)
        )
        self.outer = self.array.shape[: len(kept)]
        self.length = prod(self.array.shape[len(kept) :])
        self.keepdims = tuple(
            1 if i in axes else n for i, n in enumerate(a.shape)
        )

    def __iter__(self):
        return _rows(self.array, self.length, self.outer)

    def transform(self, kernel):
        data = []
        for row in self:
            data.extend(kernel(row))
        result = floats(data, self.array.shape, self.array.dtype)
        if self.order == tuple(range(result.ndim)):
            return result
        return result.transpose(
            tuple(self.order.index(i) for i in range(result.ndim))
        )

    def reduced(self, values, keepdims):
        shape = self.keepdims if keepdims else self.outer
        result = floats(values, shape, self.array.dtype)
        return result if shape else result[()]


class Vectors:
    """Visit an axis last and restore the original dimension order on output."""

    def __init__(self, a, axis):
        self.shape = a.shape
        self.dtype = a.dtype
        self.axis = None if axis is None else _axis_index(axis, a.ndim)
        if axis is None:
            self.array = a
            self.outer = ()
            self.length = a.size
        else:
            axes = list(range(a.ndim))
            axes.append(axes.pop(self.axis))
            self.array = a.transpose(axes)
            self.outer = self.array.shape[:-1]
            self.length = self.array.shape[-1]

    @classmethod
    def along(cls, a, axis):
        """Require one explicit axis for transforms without a flattening mode."""
        if axis is None:
            raise TypeError("Expected an integer axis")
        return cls(a, axis)

    def __iter__(self):
        return _rows(self.array, self.length, self.outer)

    def transform(self, kernel):
        data = []
        for row in self:
            data.extend(kernel(row))
        return self.restore(data, self.length)

    def restore(self, data, length, *, dtype=None):
        """Move a transformed last dimension back to the input axis."""
        if self.axis is None:
            if length != self.length:
                raise ValueError(
                    "A changed sample length requires an explicit axis"
                )
            return floats(data, self.shape, self.dtype)
        shape = self.outer + (length,)
        if len(data) != prod(shape):
            raise ValueError(
                "Transformed data does not match the output shape"
            )
        if dtype is None:
            result = floats(data, shape, self.dtype)
        elif dtype in ("complex64", "float32"):
            source = "complex128" if dtype == "complex64" else "float64"
            result = _view(data, shape, source).astype(dtype)
        else:
            result = _view(data, shape, dtype)
        axes = list(range(result.ndim))
        axes.insert(self.axis, axes.pop())
        return result.transpose(axes)

    def reduced(self, values, keepdims=False):
        shape = self.outer
        if keepdims:
            shape = tuple(
                1 if self.axis in (None, i) else n
                for i, n in enumerate(self.shape)
            )
        result = floats(values, shape, self.dtype)
        return result if shape else result[()]


def independent_vectors(samples, axis):
    """Broadcast all dimensions except independent sample lengths."""
    arrays = [real_array(a) for a in samples]
    ndim = max(1, *(a.ndim for a in arrays))
    if axis is None:
        return [
            Vectors(
                a.reshape((1,) * (ndim - a.ndim) + a.shape)
                if a.ndim < ndim
                else a,
                None,
            )
            for a in arrays
        ]
    axis = _axis_index(axis, ndim)
    # Insert leading singleton dimensions before selecting the shared axis.
    # Broadcast the other dimensions without copying the observations.
    shapes = [(1,) * (ndim - a.ndim) + a.shape for a in arrays]
    outer = [1] * ndim
    for shape in shapes:
        for i, size in enumerate(shape):
            if i == axis or size == 1:
                continue
            if outer[i] not in (1, size):
                raise ValueError("Non-sample dimensions must broadcast")
            outer[i] = size

    result = []
    for a, shape in zip(arrays, shapes):
        outer[axis] = shape[axis]
        result.append(Vectors(broadcast_view(a, tuple(outer)), axis))
    return result


def paired_vectors(x, y, axis, *, broadcast_samples=False):
    """Broadcast sample dimensions by adding zero strides to each view."""
    a, b = real_array(x), real_array(y)
    if axis is None or a.shape == b.shape:
        xs, ys = Vectors(a, axis), Vectors(b, axis)
        if xs.length != ys.length:
            raise ValueError("Samples must have equal length")
        return xs, ys

    shape = _broadcast_shape(a, b)
    axis = _axis_index(axis, len(shape))

    def expand(array):
        leading = len(shape) - array.ndim
        sizes = (1,) * leading + array.shape
        if not broadcast_samples and sizes[axis] != shape[axis]:
            raise ValueError("Samples must have equal length")
        return Vectors(broadcast_view(array, shape), axis)

    return expand(a), expand(b)


def paired_sample(x, y, policy):
    """Keep observations paired when dropping a missing value on either side."""
    if policy == "propagate" or not (
        any(map(math.isnan, x)) or any(map(math.isnan, y))
    ):
        return x, y
    if policy == "raise":
        raise ValueError("The input contains nan values")
    left, right = [], []
    for a, b in zip(x, y, strict=True):
        if not (math.isnan(a) or math.isnan(b)):
            left.append(a)
            right.append(b)
    return left, right
