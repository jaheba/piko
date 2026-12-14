"""Sample axes, callback conventions and shared resampling batches."""

import inspect
import math
import operator
from functools import reduce
from itertools import batched, chain

from piko.np._array import _view
from piko.np._dtype import _promote
from piko.science._axis import floats, independent_vectors, real_array
from piko.science.stats._gaussian import generator


def random_source(rng, random_state):
    if rng is not None and random_state is not None:
        raise TypeError("Pass rng or random_state, not both")
    return generator(random_state if rng is None else rng)._random


def count(value, minimum=1):
    if value == math.inf or value < minimum or int(value) != value:
        raise ValueError(f"Expected an integer of at least {minimum}")
    return int(value)


def _values(output, shape):
    a = real_array(output)
    if a.shape != shape:
        raise ValueError("Expected one real statistic per sample slice")
    return list(map(float, a._flat()))


class Samples:
    """Align the sample axes once, then gather a batch by shared indices."""

    def __init__(self, data, statistic, axis, vectorized, batch):
        data = tuple(data)
        if not data:
            raise ValueError("Expected at least one sample")
        groups = independent_vectors(data, operator.index(axis))
        self.lengths = tuple(g.length for g in groups)
        if min(self.lengths) < 2:
            raise ValueError("Each sample needs at least two observations")
        self.shape = groups[0].outer
        self.size = math.prod(self.shape)
        if not self.size:
            raise ValueError("Expected at least one sample slice")
        self.arrays = [g.array for g in groups]
        self.rows = [list(g) for g in groups]
        self.dtypes = [g.dtype for g in groups]
        if vectorized is None:
            try:
                vectorized = "axis" in inspect.signature(statistic).parameters
            except TypeError, ValueError:
                vectorized = False
        if vectorized is not True and vectorized is not False:
            raise ValueError("Expected a boolean vectorized option")
        self.vectorized = vectorized
        self.statistic = statistic
        # Avoid materializing all resamples for a large array. Each batch
        # also holds integer indices shared across all broadcast slices.
        if batch is None:
            batch = max(1, 131072 // ((self.size + 1) * sum(self.lengths)))
        self.batch = count(batch)

    def result(self, values):
        return floats(values, self.shape) if self.shape else values[0]

    def _call(self, arrays, shape):
        if self.vectorized:
            return _values(self.statistic(*arrays, axis=-1), shape)
        values = []
        for rows in zip(
            *(batched(a._flat(), a.shape[-1]) for a in arrays), strict=True
        ):
            args = [
                _view(list(row), (len(row),), a.dtype)
                for row, a in zip(rows, arrays)
            ]
            values.append(float(self.statistic(*args)))
        return values

    def observed(self):
        return self._call(self.arrays, self.shape)

    def pooled(self):
        # Independent partitions and paired swaps index the same pooled
        # rows. Cast once so a callback always sees the promoted dtype.
        dtype = reduce(_promote, self.dtypes)
        rows = [
            list(batched(a.astype(dtype)._flat(), n))
            if a.dtype != dtype
            else row
            for a, row, n in zip(self.arrays, self.rows, self.lengths)
        ]
        pool = [tuple(chain.from_iterable(parts)) for parts in zip(*rows)]
        return [pool] * len(rows), [dtype] * len(rows)

    def distribution(self, draws, *, leading=False, pool=None):
        rows, dtypes = pool if pool is not None else (self.rows, self.dtypes)
        distribution = [[] for _ in range(self.size)]
        for chunk in batched(draws, self.batch):
            n = len(chunk)
            shape = (n, *self.shape) if leading else (*self.shape, n)
            arrays = []
            for source, dtype, indices in zip(
                rows, dtypes, zip(*chunk), strict=True
            ):
                length = len(indices[0])
                flat = []
                if leading:
                    for idx in indices:
                        for row in source:
                            flat.extend(map(row.__getitem__, idx))
                else:
                    for row in source:
                        for idx in indices:
                            flat.extend(map(row.__getitem__, idx))
                arrays.append(_view(flat, (*shape, length), dtype))
            values = self._call(arrays, shape)
            if leading:
                for i, result in enumerate(distribution):
                    result.extend(values[i :: self.size])
            else:
                for i, result in enumerate(distribution):
                    result.extend(values[i * n : (i + 1) * n])
        return distribution
