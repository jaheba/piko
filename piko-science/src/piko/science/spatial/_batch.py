"""Shared indexing, broadcasting and reductions for rigid motions."""

import math
from itertools import batched, repeat

from piko.np._array import _advanced_index, _broadcast_shape, _shape, _view
from piko.science._axis import Reduction, broadcast_view, real_array


def _vectors(x, width):
    a = real_array(x)
    if a.shape[-1:] != (width,):
        raise ValueError(f"Expected shape (..., {width})")
    return a.shape[:-1], batched(a._flat(), width, strict=True)


def _batch(num, shape):
    if shape is not None and num is not None:
        raise ValueError("Specify num or shape, not both")
    if shape is not None:
        return _shape(shape)
    return () if num is None else _shape((num,))


class Batch:
    """Store one immutable tuple per batch entry, without component axes."""

    @classmethod
    def _new(cls, values, shape):
        # Each object-array entry is one immutable tuple. This keeps
        # component indices separate from broadcast and slicing dimensions.
        result = object.__new__(cls)
        result._data = _view(values, shape, "object")
        return result

    @property
    def shape(self):
        """Return the batch dimensions, excluding component axes."""
        return self._data.shape

    @property
    def single(self):
        """Return whether this transform has no batch dimensions."""
        return not self.shape

    def __len__(self):
        """Return the length of the leading batch axis."""
        if self.single:
            raise TypeError("Single transform has no length")
        return self.shape[0]

    def __getitem__(self, indexer):
        """Extract a single transform or a sub-batch."""
        if self.single:
            raise TypeError("Single transform is not subscriptable")
        result = self._data[indexer]
        if isinstance(result, tuple):
            return self._new([result], ())
        return self._new(list(result._flat()), result.shape)

    def __setitem__(self, indexer, value):
        """Replace selected transforms with a broadcast transform or batch."""
        if self.single or not isinstance(value, type(self)):
            raise TypeError(
                "Assignment requires a batch and a matching transform"
            )
        if _advanced_index(indexer):
            shape, positions = self._data._selection(indexer)
        else:
            view = self._data._slice(indexer)
            shape, positions = view.shape, view._indices()
        values = list(value._data._broadcast(shape))
        for i, v in zip(positions, values, strict=True):
            self._data._data[i] = v

    @classmethod
    def _concatenate(cls, transforms):
        """Join transforms along their leading dimension."""
        if isinstance(transforms, cls):
            return cls._new(list(transforms._data._flat()), transforms.shape)
        parts = list(transforms)
        if not parts or not all(isinstance(r, cls) for r in parts):
            raise ValueError("Expected a nonempty sequence of transforms")
        tail = parts[0].shape[1:]
        if any(r.shape[1:] != tail for r in parts):
            raise ValueError("Expected compatible trailing dimensions")
        count = sum(1 if r.single else len(r) for r in parts)
        return cls._new(
            [q for r in parts for q in r._data._flat()], (count,) + tail
        )

    def _pairs(self, other):
        shape = _broadcast_shape(self._data, other._data)
        return shape, zip(
            self._data._broadcast(shape),
            other._data._broadcast(shape),
            strict=True,
        )

    def _vectors(self, outer, rows):
        if self.single:
            return outer, zip(repeat(self._data._data[0]), rows)
        if outer == self.shape:
            shape = self.shape
            values = self._data._flat()
        elif not outer:
            shape = self.shape
            values = self._data._flat()
            rows = repeat(next(rows), math.prod(shape))
        else:
            obs = _view(list(rows), outer, "object")
            shape = _broadcast_shape(self._data, obs)
            values = self._data._broadcast(shape)
            rows = obs._broadcast(shape)

        return shape, zip(values, rows, strict=True)

    def _reduce(self, weights, axis, kernel):
        a = self._data.reshape(1) if self.single else self._data
        if not a.size:
            raise ValueError("Mean of an empty transform batch is undefined")
        reductions = Reduction(a, axis)
        if weights is None:
            results = [kernel(row, None) for row in reductions]
        else:
            w = real_array(weights)
            if _broadcast_shape(a, w) != a.shape or not all(
                math.isfinite(x) and x >= 0 for x in w._flat()
            ):
                raise ValueError(
                    "Expected nonnegative weights matching the transforms"
                )
            weights = Reduction(broadcast_view(w, a.shape), axis)
            results = [
                kernel(row, ws)
                for row, ws in zip(reductions, weights, strict=True)
            ]
        return self._new(results, reductions.outer)
