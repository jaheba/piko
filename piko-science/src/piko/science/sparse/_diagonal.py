"""Diagonal storage and construction of banded sparse arrays."""

import operator
import warnings
from functools import reduce

from piko.np._array import _view
from piko.np._dtype import _promote
from piko.science._axis import numeric_array
from piko.science.sparse._arrays import _make, coo_array, sparray
from piko.science.sparse._storage import (
    buffer,
    dimensions,
    index_dtype,
    numeric_dtype,
)

from piko import np


def _bounds(m, n, k):
    # DIA buffers are indexed by matrix column, even on a lower diagonal.
    start = max(0, k)
    return start, max(start, min(n, m + k))


def _offsets(seq, shape):
    keys = list(map(operator.index, seq))
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated diagonal offset")
    width = index_dtype(shape, nnz=max(map(abs, keys), default=0))
    return _view(keys, (len(keys),), width)


def _from_coo(a):
    if a.ndim != 2:
        raise ValueError("Diagonal storage requires two dimensions")
    if not a.has_canonical_format:
        a = a.copy()
        a.sum_duplicates()
    rows, cols = map(buffer, a.coords)
    keys = [j - i for i, j in zip(rows, cols)]
    offsets = _offsets(sorted(set(keys)), a.shape)
    if offsets.size > 100:
        warnings.warn(
            "Constructing a DIA array with many diagonals may require substantial memory",
            RuntimeWarning,
            stacklevel=3,
        )
    width = max(cols, default=-1) + 1
    data = np.zeros((offsets.size, width), dtype=a.dtype)
    starts = {k: i * width for i, k in enumerate(offsets._flat())}
    for k, j, v in zip(keys, cols, a.data._flat()):
        data._data[starts[k] + j] = v
    return data, offsets


class dia_array(sparray):
    """Sparse matrix with one padded data row per diagonal."""

    format = "dia"

    def __init__(
        self, arg1, shape=None, dtype=None, copy=False, *, maxprint=None
    ):
        """Construct from a matrix, dimensions or a pair of data and offsets."""
        if dtype is not None:
            dtype = numeric_dtype(dtype)
        if isinstance(arg1, dia_array):
            self._shape = arg1.shape
            self.offsets = arg1.offsets.copy() if copy else arg1.offsets
            self.data = arg1.data.astype(dtype or arg1.dtype, copy=copy)
        elif isinstance(arg1, tuple) and all(
            hasattr(v, "__index__") for v in arg1
        ):
            self._shape = dimensions(arg1, "csc")
            self.offsets = _offsets([], self.shape)
            self.data = np.zeros((0, 0), dtype=dtype or float)
        elif isinstance(arg1, tuple):
            if shape is None:
                raise ValueError("Diagonal storage requires an explicit shape")
            self._shape = dimensions(shape, "csc")
            data, offsets = arg1
            self.offsets = _offsets(np.asarray(offsets)._flat(), self.shape)
            data = numeric_array(data)
            if data.ndim == 1:
                data = data.reshape(1, data.size)
            if data.ndim != 2 or len(data) != self.offsets.size:
                raise ValueError("Expected one buffer per offset")
            self.data = data.astype(dtype or data.dtype, copy=copy)
        else:
            a = coo_array(arg1, shape=shape, dtype=dtype)
            self._shape = a.shape
            self.data, self.offsets = _from_coo(a)
        if shape is not None and tuple(shape) != self.shape:
            raise ValueError("Shape does not match the input")
        self._canonical = True

    @property
    def _parts(self):
        return (self.offsets,)

    def _set(self, data, parts):
        self.data = data
        (self.offsets,) = parts

    def _bands(self):
        m, n = self.shape
        for r, k in enumerate(self.offsets._flat()):
            start, stop = _bounds(m, min(n, self.data.shape[1]), k)
            yield r, k, start, stop

    @property
    def nnz(self):
        """Count diagonal entries excluding padding."""
        return sum(stop - start for _, _, start, stop in self._bands())

    @property
    def has_canonical_format(self):
        """Each diagonal offset is unique."""
        return True

    def sum_duplicates(self):
        """Diagonal storage already has unique positions."""

    def eliminate_zeros(self):
        """Explicit zeros inside diagonals cannot be removed individually."""
        raise NotImplementedError("Convert to CSR or COO to eliminate zeros")

    def count_nonzero(self, axis=None):
        """Count nonzero values, ignoring padding."""
        return self.tocoo().count_nonzero(axis)

    def asformat(self, format, copy=False):
        """Convert diagonal bands to another storage format."""
        if format in (None, "dia"):
            return self.copy() if copy else self
        rows, cols, values = [], [], []
        raw = self.data._data
        dr, dc = self.data._strides
        for r, k, start, stop in self._bands():
            base = self.data._offset + r * dr
            for j in range(start, stop):
                v = raw[base + j * dc]
                if v:
                    rows.append(j - k)
                    cols.append(j)
                    values.append(v)
        size = (len(values),)
        width = self.offsets.dtype
        coords = _view(rows, size, width), _view(cols, size, width)
        return _make(
            "coo", self.shape, _view(values, size, self.dtype), coords
        ).asformat(format)

    def toarray(self, order=None, out=None):
        """Expand valid diagonal entries into a dense array."""
        return self.tocoo().toarray(order, out)

    def transpose(self, axes=None, copy=False):
        """Transpose and realign each diagonal to its new column positions."""
        if axes is not None and tuple(axes) != (1, 0):
            raise ValueError("Expected axes (1, 0)")
        m, _ = self.shape
        data = np.zeros((self.offsets.size, m), dtype=self.dtype)
        raw = self.data._data
        dr, dc = self.data._strides
        for r, k, start, stop in self._bands():
            base = self.data._offset + r * dr
            for j in range(start, stop):
                data._data[r * m + j - k] = raw[base + j * dc]
        return _make("dia", self.shape[::-1], data, (-self.offsets,), True)

    def __getitem__(self, key):
        """Direct indexing requires conversion to COO or compressed storage."""
        raise TypeError("DIA arrays do not support indexing")

    def _matvec(self, x):
        raw = self.data._data
        dr, dc = self.data._strides
        result = [0] * self.shape[0]
        for r, k, start, stop in self._bands():
            base = self.data._offset + r * dr
            for j in range(start, stop):
                result[j - k] += raw[base + j * dc] * x[j]
        return result


_DEFAULT = object()


def diags_array(
    diagonals, /, *, offsets=0, shape=None, format=None, dtype=_DEFAULT
):
    """Create a sparse matrix from unpadded diagonal vectors or scalar bands."""
    if hasattr(offsets, "__index__"):
        diagonals = (diagonals,)
        offsets = (operator.index(offsets),)
    else:
        offsets = tuple(map(operator.index, offsets))
    arrays = [numeric_array(d) for d in diagonals]
    if (
        not arrays
        or len(arrays) != len(offsets)
        or any(a.ndim > 1 for a in arrays)
    ):
        raise ValueError("Expected one diagonal vector per offset")
    if shape is None:
        n = arrays[0].size + abs(offsets[0])
        shape = n, n
    shape = dimensions(shape, "csc")
    keys = _offsets(offsets, shape)
    if dtype is None or dtype is _DEFAULT:
        common = np.dtype(reduce(_promote, (a.dtype for a in arrays)))
        if dtype is _DEFAULT and common.kind in "biu":
            warnings.warn(
                "Pass dtype=None to preserve integer diagonals",
                FutureWarning,
                stacklevel=2,
            )
            common = np.dtype(float)
        dtype = common
    dtype = numeric_dtype(dtype)
    m, n = shape
    if any(k < -m or k > n for k in offsets):
        raise ValueError("Offset out of bounds")
    bounds = [_bounds(m, n, k) for k in offsets]
    width = max(min(m + k, n - k) + max(0, k) for k in offsets)
    # Construct COO directly for other formats. A short upper diagonal
    # can have an enormous starting column and would waste DIA padding.
    padded = format in (None, "dia")
    if padded:
        data = np.zeros((len(arrays), width), dtype=dtype)
    else:
        rows, cols, values = [], [], []
    for r, (a, k, (start, stop)) in enumerate(zip(arrays, offsets, bounds)):
        count = stop - start
        if a.size != 1 and a.size < count:
            raise ValueError(
                "Diagonal length does not match matrix dimensions"
            )
        band = a.astype(dtype, copy=False)
        vals = (
            [band.item()] * count
            if band.size == 1
            else list(band._flat())[:count]
        )
        if padded:
            data._data[r * width + start : r * width + stop] = vals
        else:
            for j, v in enumerate(vals, start):
                if v:
                    rows.append(j - k)
                    cols.append(j)
                    values.append(v)
    if padded:
        return _make("dia", shape, data, (keys,), True)
    size = (len(values),)
    coords = _view(rows, size, keys.dtype), _view(cols, size, keys.dtype)
    return _make("coo", shape, _view(values, size, dtype), coords).asformat(
        format
    )


def eye_array(m, n=None, *, k=0, dtype=float, format=None):
    """Return a sparse rectangular matrix with ones on diagonal k."""
    m = operator.index(m)
    n = m if n is None else operator.index(n)
    k = operator.index(k)
    if m == n and k == 0 and format in ("csr", "csc"):
        shape = dimensions((m, n), format)
        width = index_dtype(shape)
        parts = (np.arange(m, dtype=width), np.arange(m + 1, dtype=width))
        return _make(
            format,
            shape,
            np.ones(m, dtype=numeric_dtype(dtype or float)),
            parts,
        )
    return diags_array(
        [1], offsets=k, shape=(m, n), format=format, dtype=dtype or float
    )
