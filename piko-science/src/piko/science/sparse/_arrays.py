"""Sparse arrays backed by coordinate or compressed Piko storage."""

import operator
from math import prod

from piko.np._array import _axis_index, _result, _view
from piko.np._dtype import _cast
from piko.science.sparse import _arithmetic as ops
from piko.science.sparse import _storage as st

from piko import np


def _make(fmt, shape, data, parts, canonical=False, copy=False):
    if fmt == "dia":
        from piko.science.sparse._diagonal import dia_array

        a = object.__new__(dia_array)
    else:
        a = object.__new__(_formats[fmt])
    a._shape = shape
    if copy:
        data = data.copy()
        parts = tuple(v.copy() for v in parts)
    a._set(data, parts)
    a._canonical = canonical
    return a


def _input(arg, shape, dtype, copy, fmt):
    if dtype is not None:
        dtype = st.numeric_dtype(dtype)
    if issparse(arg):
        if shape is not None and tuple(shape) != arg.shape:
            raise ValueError("Incompatible sparse shape")
        a = arg.asformat(fmt, copy=copy)
        return a if dtype is None else a.astype(dtype, copy=False)
    if isinstance(arg, tuple):
        if all(hasattr(v, "__index__") for v in arg):
            shape = st.dimensions(arg, fmt)
            data = np.empty(0, dtype=dtype or float)
            width = st.index_dtype(shape)
            if fmt == "coo":
                parts = tuple(np.empty(0, dtype=width) for _ in shape)
            else:
                n, _ = st.layout(shape, fmt)
                parts = np.empty(0, dtype=width), np.zeros(n + 1, dtype=width)
            return _make(fmt, shape, data, parts, True)
        if len(arg) == 3 and fmt != "coo":
            return _make(
                fmt, *st.compressed_input(arg, shape, dtype, copy, fmt)
            )
        if len(arg) != 2:
            raise ValueError("Unrecognized sparse array input")
        a = _make("coo", *st.coordinate_input(arg, shape, dtype, copy))
    else:
        a = _make("coo", *st.dense_input(arg, shape, dtype), True)
    return a.asformat(fmt)


class sparray:
    """Base type for sparse vectors and matrices."""

    def __init__(
        self, arg1, shape=None, dtype=None, copy=False, *, maxprint=None
    ):
        """Construct from a shape, dense values, sparse array or storage tuple."""
        if type(self) is sparray:
            raise TypeError("Use a concrete sparse array format")
        a = _input(arg1, shape, dtype, copy, self.format)
        self._shape = a.shape
        self._canonical = a._canonical
        self._set(a.data, a._parts)

    def _set(self, data, parts):
        self.data = data
        if self.format == "coo":
            self.coords = parts
        else:
            self.indices, self.indptr = parts

    @property
    def _parts(self):
        return (
            self.coords
            if self.format == "coo"
            else (self.indices, self.indptr)
        )

    @property
    def shape(self):
        """Return the logical dimensions including implicit zeros."""
        return self._shape

    @property
    def ndim(self):
        """Return the number of array dimensions."""
        return len(self.shape)

    @property
    def dtype(self):
        """Return the dtype of stored values."""
        return self.data.dtype

    @property
    def nnz(self):
        """Count stored entries, including explicit zeros and duplicates."""
        return self.data.size

    @property
    def size(self):
        """Return the number of stored values."""
        return self.nnz

    @property
    def has_canonical_format(self):
        """Report whether entries are known to be sorted and unique."""
        if self.format == "coo":
            return self._canonical
        return st.is_ordered(self._parts, True)

    def copy(self):
        """Copy the data and all index buffers."""
        return _make(
            self.format,
            self.shape,
            self.data,
            self._parts,
            self._canonical,
            True,
        )

    def astype(self, dtype, casting="unsafe", copy=True):
        """Convert the stored data to a new numeric dtype."""
        dtype = st.numeric_dtype(dtype)
        if casting != "unsafe":
            raise NotImplementedError("Only unsafe casting is supported")
        if dtype == self.dtype:
            return self.copy() if copy else self
        a = (
            self.copy()
            if copy
            else _make(
                self.format,
                self.shape,
                self.data,
                self._parts,
                self._canonical,
            )
        )
        a.data = self.data.astype(dtype)
        a.sum_duplicates()
        return a

    def asformat(self, format, copy=False):
        """Convert sparse storage, optionally copying shared buffers."""
        if format is None or format == self.format:
            return self.copy() if copy else self
        if format == "dia":
            from piko.science.sparse._diagonal import dia_array

            return dia_array(self)
        if format not in _formats:
            raise ValueError("Expected coo, csr, csc or dia")
        st.dimensions(self.shape, format)
        coords = (
            self.coords
            if self.format == "coo"
            else st.expand(self.shape, self.format, self._parts)
        )
        if format == "coo":
            canonical = self.format == "csr" and self.has_canonical_format
            return _make(
                format, self.shape, self.data, coords, canonical, copy
            )
        data, parts = st.compress(
            self.shape, format, self.data, coords, self.format == "coo"
        )
        return _make(
            format, self.shape, data, parts, copy=copy and data is self.data
        )

    def tocoo(self, copy=False):
        """Convert to coordinate storage."""
        return self.asformat("coo", copy)

    def tocsr(self, copy=False):
        """Convert to compressed sparse row storage."""
        return self.asformat("csr", copy)

    def todia(self, copy=False):
        """Convert a matrix to padded diagonal storage."""
        return self.asformat("dia", copy)

    def tocsc(self, copy=False):
        """Convert a matrix to compressed sparse column storage."""
        return self.asformat("csc", copy)

    @property
    def T(self):
        """Return a transpose with shared buffers."""
        return self.transpose()

    def transpose(self, axes=None, copy=False):
        """Reverse the dimensions, optionally copying all storage."""
        if axes is not None and tuple(axes) != tuple(
            reversed(range(self.ndim))
        ):
            raise ValueError("Only reversing the axes is supported")
        if self.ndim == 1:
            return self.copy() if copy else self
        if self.format == "coo":
            return _make(
                "coo",
                self.shape[::-1],
                self.data,
                self.coords[::-1],
                copy=copy,
            )
        fmt = "csc" if self.format == "csr" else "csr"
        return _make(fmt, self.shape[::-1], self.data, self._parts, copy=copy)

    def sum_duplicates(self):
        """Sort and combine duplicate positions in place."""
        if self.format == "coo":
            if not self._canonical:
                self._set(*st.coalesce(self.data, self.coords))
                self._canonical = True
        else:
            self._set(*st.ordered(self.data, self._parts, True))

    def eliminate_zeros(self):
        """Remove explicit zeros from storage in place."""
        self._set(*st.discard_zeros(self.data, self._parts, self.format))

    def nonzero(self):
        """Return coordinates of nonzero stored entries."""
        a = self.tocoo()
        values = st.buffer(a.data)
        positions = [i for i, v in enumerate(values) if v]
        if self.format == "csc":
            positions.sort(key=st.buffer(a.row).__getitem__)
        result = []
        for c in a.coords:
            raw = st.buffer(c)
            result.append(
                _view([raw[i] for i in positions], (len(positions),), c.dtype)
            )
        return tuple(result)

    def count_nonzero(self, axis=None):
        """Count entries remaining nonzero after summing duplicates."""
        self.sum_duplicates()
        if axis is None or self.ndim == 1:
            if axis is not None:
                _axis_index(axis, 1)
            return sum(map(bool, self.data._flat()))
        axis = _axis_index(axis, 2)
        counts = [0] * self.shape[1 - axis]
        if (self.format, axis) in (("csr", 1), ("csc", 0)):
            ptr = st.buffer(self.indptr)
            raw = st.buffer(self.data)
            for i in range(len(counts)):
                counts[i] = sum(
                    bool(raw[k]) for k in range(ptr[i], ptr[i + 1])
                )
            return _view(counts, (len(counts),), self.indptr.dtype)
        idx = self.coords[1 - axis] if self.format == "coo" else self.indices
        for j, v in zip(idx._flat(), self.data._flat()):
            if v:
                counts[j] += 1
        return _view(counts, (len(counts),), "int64")

    def _with_data(self, data):
        return _make(
            self.format,
            self.shape,
            data,
            tuple(c.copy() for c in self._parts),
            self._canonical,
        )

    def conjugate(self, copy=True):
        """Conjugate stored complex entries."""
        if self.dtype.kind != "c":
            return self.copy() if copy else self
        values = [x.conjugate() for x in self.data._flat()]
        return self._with_data(_view(values, self.data.shape, self.dtype))

    conj = conjugate

    def __neg__(self):
        """Negate all stored entries."""
        return self._with_data(-self.data)

    def __abs__(self):
        """Take absolute values after combining duplicate positions."""
        self.sum_duplicates()
        return self._with_data(abs(self.data))

    def power(self, n, dtype=None):
        """Raise each stored element to a nonzero scalar power."""
        if not n:
            raise NotImplementedError("Zero powers require a dense result")
        self.sum_duplicates()
        data = self.data if dtype is None else self.data.astype(dtype)
        # Boolean squaring uses the signed byte result of the square ufunc.
        if data.dtype == "bool" and type(n) is int and n == 2:
            return self._with_data(data.astype("int8"))
        return self._with_data(data**n)

    def __pow__(self, n):
        """Compute an elementwise power."""
        return self.power(n)

    def __add__(self, other):
        """Add two arrays elementwise."""
        return ops.binary(self, other, operator.add)

    __radd__ = __add__

    def __sub__(self, other):
        """Subtract an array elementwise."""
        return ops.binary(self, other, operator.sub)

    def __rsub__(self, other):
        """Subtract this sparse array from another operand."""
        return -self.__sub__(other)

    def multiply(self, other):
        """Multiply elementwise by a scalar, sparse array or dense factor."""
        return ops.binary(self, other, operator.mul)

    __mul__ = multiply
    __rmul__ = multiply

    def __truediv__(self, other):
        """Divide stored values by a scalar."""
        if issparse(other) or np.asarray(other).ndim:
            raise NotImplementedError("Only scalar division is supported")
        data = (
            self.data.astype(float) if self.dtype == "float32" else self.data
        )
        return self._with_data(data / other)

    def __matmul__(self, other):
        """Multiply by a dense or sparse vector or matrix."""
        return ops.product(self, other)

    def dot(self, other):
        """Compute a matrix product or scale by a scalar."""
        if not issparse(other):
            value = np.asarray(other)
            if value.ndim == 0:
                return self.multiply(other)
            other = value
        return self @ other

    def sum(self, axis=None, dtype=None, out=None):
        """Sum along an axis or over all entries."""
        return ops.reduce_sum(self, axis, dtype, out)

    def mean(self, axis=None, dtype=None, out=None):
        """Average along an axis or over all entries including implicit zeros."""
        return ops.reduce_sum(self, axis, dtype, out, mean=True)

    def toarray(self, order=None, out=None):
        """Expand into a dense Piko array, optionally using an output buffer."""
        if order not in (None, "C", "F") or (
            out is not None and order is not None
        ):
            raise ValueError("Provide either an output buffer or C/F order")
        if out is None:
            if order == "F" or (order is None and self.format == "csc"):
                out = np.zeros(self.shape[::-1], dtype=self.dtype).T
            else:
                out = np.zeros(self.shape, dtype=self.dtype)
        else:
            if (
                not isinstance(out, np.ndarray)
                or out.shape != self.shape
                or out.dtype != self.dtype
            ):
                raise ValueError("Output must match shape and dtype")
            if not out._contiguous() and not out.T._contiguous():
                raise ValueError("Output must be contiguous")
            out[...] = 0
        raw = out._data
        start = out._offset
        step = out._strides[-1]
        cast = _cast(self.dtype, wrap=True)
        if self.format == "coo" or self.ndim == 1:
            a = self.tocoo()
            row_stride = out._strides[0]
            for i, j, v in zip(
                a.row._flat(), a.col._flat(), self.data._flat()
            ):
                p = start + i * row_stride + j * step
                raw[p] = cast(raw[p] + v)
        else:
            row_stride, step = (
                out._strides[::-1] if self.format == "csc" else out._strides
            )
            idx, ptr, values = map(
                st.buffer, (self.indices, self.indptr, self.data)
            )
            for i in range(len(ptr) - 1):
                base = start + i * row_stride
                for k in range(ptr[i], ptr[i + 1]):
                    p = base + idx[k] * step
                    raw[p] = cast(raw[p] + values[k])
        return out

    def diagonal(self, k=0):
        """Read a dense matrix diagonal, with positive offsets above the main diagonal."""
        k = operator.index(k)
        m, n = self.shape
        size = max(0, min(m + min(k, 0), n - max(k, 0)))
        values = [0] * size
        a = self.tocoo()
        for i, j, v in zip(a.row._flat(), a.col._flat(), a.data._flat()):
            if j - i == k:
                values[min(i, j)] += v
        return _result(values, (size,), self.dtype)

    def reshape(self, *shape, order="C", copy=False):
        """Reshape stored coordinates in row-major or column-major order."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        shape = tuple(map(operator.index, shape))
        size = prod(self.shape)
        if shape.count(-1) == 1 and prod(shape):
            shape = tuple(
                size // -prod(shape) if n == -1 else n for n in shape
            )
        shape = st.dimensions(shape, "coo")
        if prod(shape) != size or order not in ("C", "F"):
            raise ValueError("Incompatible reshape dimensions or order")
        if shape == self.shape:
            return self.copy() if copy else self
        a = self.tocoo()
        if self.format == "dia":
            return a.reshape(shape, order=order, copy=copy)
        if self.ndim == 1:
            offsets = st.buffer(a.col)
        else:
            first, last = a.coords if order == "C" else a.coords[::-1]
            stride = self.shape[-1 if order == "C" else 0]
            offsets = [
                i * stride + j for i, j in zip(first._flat(), last._flat())
            ]
        width = st.index_dtype(shape, a.coords, self.nnz)
        if len(shape) == 1:
            coords = (_view(offsets, (self.nnz,), width),)
        else:
            stride = shape[-1 if order == "C" else 0]
            coords = (
                _view([x // stride for x in offsets], (self.nnz,), width),
                _view([x % stride for x in offsets], (self.nnz,), width),
            )
            if order == "F":
                coords = coords[::-1]
        return _make(
            "coo", shape, self.data.copy() if copy else self.data, coords
        )

    def __getitem__(self, key):
        """Read a scalar or sparse slice using basic integer and slice indices."""
        if not isinstance(key, tuple):
            key = (key,)
        if any(k is ... for k in key):
            i = next(i for i, k in enumerate(key) if k is ...)
            key = (
                key[:i]
                + (slice(None),) * (self.ndim - len(key) + 1)
                + key[i + 1 :]
            )
        if len(key) > self.ndim:
            raise IndexError("Too many indices")
        key += (slice(None),) * (self.ndim - len(key))
        selection = []
        for k, n in zip(key, self.shape):
            if isinstance(k, slice):
                selection.append(range(*k.indices(n)))
            else:
                i = operator.index(k)
                if not -n <= i < n:
                    raise IndexError("Index out of bounds")
                selection.append(i % n)
        shape = tuple(len(s) for s in selection if isinstance(s, range))
        if not shape:
            return self._scalar(tuple(selection))
        if self.format == "csc":
            result = self.T[tuple(reversed(key))]
            return result.T
        if self.format == "csr" and self.ndim == 2:
            return self._slice_rows(selection, shape)
        a = self.tocoo()
        coords = [[] for _ in shape]
        values = []
        for pos, v in zip(zip(*(c._flat() for c in a.coords)), a.data._flat()):
            if all(
                p in s if isinstance(s, range) else p == s
                for p, s in zip(pos, selection)
            ):
                values.append(v)
                j = 0
                for p, s in zip(pos, selection):
                    if isinstance(s, range):
                        coords[j].append(s.index(p))
                        j += 1
        size = (len(values),)
        parts = tuple(_view(c, size, a.col.dtype) for c in coords)
        result = _make("coo", shape, _view(values, size, self.dtype), parts)
        if self.shape == (0,) and selection[0].step < 0:
            return result
        return result.asformat(self.format)

    def _scalar(self, pos):
        if self.format == "coo":
            entries = zip(
                zip(*(v._flat() for v in self.coords)), self.data._flat()
            )
            value = sum(v for key, v in entries if key == pos)
        else:
            if self.ndim == 1:
                pos = (0, *pos)
            i, j = pos[::-1] if self.format == "csc" else pos
            indices, ptr, data = map(
                st.buffer, (self.indices, self.indptr, self.data)
            )
            value = sum(
                data[k] for k in range(ptr[i], ptr[i + 1]) if indices[k] == j
            )
        return _result([value], (), self.dtype)


class coo_array(sparray):
    """Sparse coordinate array with a vector of positions for each axis."""

    format = "coo"

    @property
    def row(self):
        """Return row positions, all zero for a vector."""
        if self.ndim == 1:
            return np.zeros(self.nnz, dtype=self.col.dtype)
        return self.coords[0]

    @property
    def col(self):
        """Return column positions."""
        return self.coords[-1]


class _Compressed(sparray):
    @property
    def has_sorted_indices(self):
        """Report whether minor indices are ordered within each segment."""
        return st.is_ordered(self._parts, False)

    def sort_indices(self):
        """Sort indices within each compressed segment in place."""
        self._set(*st.ordered(self.data, self._parts, False))

    def sorted_indices(self):
        """Return an independent copy with sorted indices."""
        a = self.copy()
        a.sort_indices()
        return a


class csr_array(_Compressed):
    """Compressed sparse row array."""

    format = "csr"

    def _slice_rows(self, selection, shape):
        rows, cols = selection
        indices, ptr, data = map(
            st.buffer, (self.indices, self.indptr, self.data)
        )
        values, minor, pointers = [], [], [0]
        for r, i in enumerate(rows if isinstance(rows, range) else (rows,)):
            for k in range(ptr[i], ptr[i + 1]):
                j = indices[k]
                if isinstance(cols, range):
                    if j not in cols:
                        continue
                    minor.append(cols.index(j))
                elif j == cols:
                    minor.append(r)
                else:
                    continue
                values.append(data[k])
            pointers.append(len(values))
        size = (len(values),)
        result = _view(values, size, self.dtype)
        idx = _view(minor, size, self.indices.dtype)
        if len(shape) == 1:
            return _make("coo", shape, result, (idx,))
        return _make(
            "csr",
            shape,
            result,
            (idx, _view(pointers, (len(pointers),), self.indptr.dtype)),
        )


class csc_array(_Compressed):
    """Compressed sparse column matrix."""

    format = "csc"


_formats = {"coo": coo_array, "csr": csr_array, "csc": csc_array}


def issparse(x):
    """Return whether x is a Piko sparse array."""
    return isinstance(x, sparray)


def find(A):
    """Return row, column and value vectors of the mathematical nonzeros."""
    a = coo_array(A, copy=True)
    a.sum_duplicates()
    a.eliminate_zeros()
    return a.row, a.col, a.data
