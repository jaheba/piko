"""Arithmetic kernels that visit stored entries and dense output only."""

import math
import operator

from piko.np._array import (
    _axis_index,
    _broadcast_shape,
    _result,
    _view,
    _write_out,
)
from piko.np._dtype import _cast, _promote
from piko.science._axis import broadcast_view, numeric_array
from piko.science.sparse._storage import buffer, index_dtype, numeric_dtype


def _compressed(fmt, shape, indices, ptr, values, dtype, a, b):
    from piko.science.sparse._arrays import _make

    size = (len(values),)
    width = index_dtype(shape, (a._parts[0], b._parts[0]), size[0])
    parts = _view(indices, size, width), _view(ptr, (len(ptr),), width)
    return _make(fmt, shape, _view(values, size, dtype), parts)


def _coo(shape, coords, values, dtype, width):
    from piko.science.sparse._arrays import _make

    size = (len(values),)
    parts = tuple(_view(c, size, width) for c in coords)
    return _make("coo", shape, _view(values, size, dtype), parts)


def _arrays(a):
    return buffer(a.indices), buffer(a.indptr), buffer(a.data)


def _canonical(a, fmt):
    result = a.asformat(fmt)
    if not result.has_canonical_format:
        result = result.copy()
        result.sum_duplicates()
    return result


def _combine(a, b, op):
    if a.shape != b.shape:
        raise ValueError("Sparse operands must have the same shape")
    fmt = "csc" if a.format == "csc" else "csr"
    a, b = _canonical(a, fmt), _canonical(b, fmt)
    dtype = _promote(a.dtype, b.dtype)
    cast = _cast(dtype, wrap=True)
    ai, ap, av = _arrays(a)
    bi, bp, bv = _arrays(b)
    indices, ptr, values = [], [0], []
    # Merge ordered segments, skipping unmatched keys for intersections.
    for i in range(len(ap) - 1):
        p, q = ap[i], bp[i]
        end, stop = ap[i + 1], bp[i + 1]
        while p < end or q < stop:
            if q == stop or (p < end and ai[p] < bi[q]):
                col, x, y = ai[p], av[p], 0
                p += 1
                if op is operator.mul:
                    continue
            elif p == end or bi[q] < ai[p]:
                col, x, y = bi[q], 0, bv[q]
                q += 1
                if op is operator.mul:
                    continue
            else:
                col, x, y = ai[p], av[p], bv[q]
                p += 1
                q += 1
            v = cast(op(x, y))
            if v:
                indices.append(col)
                values.append(v)
        ptr.append(len(values))
    return _compressed(fmt, a.shape, indices, ptr, values, dtype, a, b)


def binary(a, b, op):
    from piko.science.sparse._arrays import issparse

    if issparse(b):
        return _combine(a, b, op)
    other = numeric_array(b)
    if other.ndim == 0:
        if op is operator.mul:
            return a._with_data(a.data * b)
        if not other.item():
            return a.copy()
        raise NotImplementedError("Cannot add a nonzero scalar to sparse data")
    if op is not operator.mul:
        return op(a.toarray(), other)
    shape = _broadcast_shape(a, other)
    if shape != a.shape:
        raise NotImplementedError("Cannot expand the sparse operand")
    # Broadcast the dense factor as a strided view and gather only nonzeros.
    b = broadcast_view(other, shape)
    coo = a.tocoo()
    selected = [
        b._data[b._offset + sum(map(operator.mul, b._strides, pos))]
        for pos in zip(*(v._flat() for v in coo.coords))
    ]
    return coo._with_data(
        coo.data * _view(selected, (len(selected),), b.dtype)
    )


def reduce_sum(a, axis, dtype, out, mean=False):
    if a.format == "dia":
        a = a.tocoo()
    if dtype is None:
        dtype = a.dtype
        if dtype.kind in "biu":
            dtype = (
                "float64"
                if mean
                else "uint64"
                if dtype.kind == "u"
                else "int64"
            )
    dtype = numeric_dtype(dtype)
    if axis is not None:
        axis = _axis_index(axis, a.ndim)
    if axis is None or a.ndim == 1:
        # SciPy's full sum merges duplicates in storage dtype before
        # widening the accumulator. Axis sums and means promote first.
        if not mean:
            a.sum_duplicates()
        shape = ()
        values = [sum(a.data._flat())]
        n = math.prod(a.shape)
    else:
        n = a.shape[axis]
        length = a.shape[1 - axis]
        shape = (length,)
        if (a.format, axis) in (("csr", 1), ("csc", 0)):
            ptr = buffer(a.indptr)
            raw = buffer(a.data)
            values = [sum(raw[ptr[i] : ptr[i + 1]]) for i in range(length)]
        else:
            idx = a.coords[1 - axis] if a.format == "coo" else a.indices
            values = [0] * length
            for i, v in zip(idx._flat(), a.data._flat()):
                values[i] += v
    if mean:
        if not n:
            raise ZeroDivisionError("Cannot average an empty dimension")
        values = [v / n for v in values]
    return _write_out(_result(values, shape, dtype), out)


def matvec(a, x):
    """Multiply prevalidated CSR buffers by a dense vector."""
    idx, ptr, data = a
    result = []
    ends = iter(ptr)
    k = next(ends)
    for end in ends:
        if k == end:
            result.append(0)
            continue
        total = data[k] * x[idx[k]]
        k += 1
        while k < end:
            total += data[k] * x[idx[k]]
            k += 1
        result.append(total)
    return result


def column_matvec(a, rows, x):
    """Accumulate CSC columns without building a row-compressed copy."""
    idx, ptr, data = a
    result = [0.0] * rows
    ends = iter(ptr)
    start = next(ends)
    for value, end in zip(x, ends):
        for k in range(start, end):
            result[idx[k]] += data[k] * value
        start = end
    return result


def _dense_product(a, b):
    dtype = _promote(a.dtype, b.dtype)
    shape = a.shape[:-1] + b.shape[1:]
    if b.ndim == 1 and a.format == "dia":
        result = a._matvec(buffer(b))
    elif b.ndim == 1 and a.format == "csr":
        result = matvec(_arrays(a), buffer(b))
    else:
        m = a.shape[0] if a.ndim == 2 else 1
        n = b.shape[1] if b.ndim == 2 else 1
        result = [0] * (m * n)
        x = b._data
        step = b._strides[-1]
        if a.format == "csr":
            idx, ptr, data = _arrays(a)
            for i in range(m):
                base = i * n
                for k in range(ptr[i], ptr[i + 1]):
                    v = data[k]
                    p = b._offset + idx[k] * b._strides[0]
                    for t in range(n):
                        result[base + t] += v * x[p + t * step]
        else:
            a = a.tocoo()
            for i, j, v in zip(a.row._flat(), a.col._flat(), a.data._flat()):
                p = b._offset + j * b._strides[0]
                base = i * n
                if n == 1:
                    result[base] += v * x[p]
                else:
                    for t in range(n):
                        result[base + t] += v * x[p + t * step]
    return _result(result, shape, dtype)


def _stored_rows(a):
    # For hypersparse inner dimensions even a CSR pointer per row is too
    # expensive. Index just the occupied rows of a COO or CSC right operand.
    rows = {}
    if a.ndim == 1:
        a = a.tocoo()
        for i, v in zip(a.col._flat(), a.data._flat()):
            rows.setdefault(i, []).append((0, v))
    else:
        a = a.tocoo()
        for i, j, v in zip(a.row._flat(), a.col._flat(), a.data._flat()):
            rows.setdefault(i, []).append((j, v))
    return rows


def _sparse_product(a, b):
    if a.format == "csc" and b.ndim == 2:
        return _sparse_product(b.T.tocsr(), a.T).T
    shape = a.shape[:-1] + b.shape[1:]
    dtype = _promote(a.dtype, b.dtype)
    cast = _cast(dtype, wrap=True)
    a = a.tocsr()
    ai, ap, av = _arrays(a)
    rows = None
    if b.ndim == 1 or (
        b.format != "csr" and b.shape[0] > max(2048, b.nnz * 8)
    ):
        rows = _stored_rows(b)
    else:
        bi, bp, bv = _arrays(b.tocsr())
    indices, ptr, values = [], [0], []
    # A dictionary accumulator needs space proportional to the active
    # columns in one output row, independent of the logical output width.
    for i in range(len(ap) - 1):
        row = {}
        for p in range(ap[i], ap[i + 1]):
            j, v = ai[p], av[p]
            if rows is None:
                for q in range(bp[j], bp[j + 1]):
                    col = bi[q]
                    row[col] = row.get(col, 0) + v * bv[q]
            else:
                for col, w in rows.get(j, ()):
                    row[col] = row.get(col, 0) + v * w
        for col in sorted(row):
            value = cast(row[col])
            if value:
                indices.append(i if b.ndim == 1 else col)
                values.append(value)
        ptr.append(len(values))
    if not shape:
        return _result(values or [0], (), dtype)
    if len(shape) == 1:
        width = index_dtype(shape, (a.indices, b._parts[0]), len(values))
        return _coo(shape, (indices,), values, dtype, width)
    return _compressed("csr", shape, indices, ptr, values, dtype, a, b)


def product(a, b):
    from piko.science.sparse._arrays import issparse

    if not issparse(b):
        b = numeric_array(b)
    if b.ndim not in (1, 2) or a.shape[-1] != b.shape[0]:
        raise ValueError("Incompatible sparse matrix product dimensions")
    return _sparse_product(a, b) if issparse(b) else _dense_product(a, b)
