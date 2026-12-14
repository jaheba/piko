"""Assemble sparse block matrices without expanding empty regions."""

from functools import reduce
from itertools import accumulate

from piko.np._array import _result, _view
from piko.np._dtype import _promote
from piko.science._axis import numeric_array
from piko.science.sparse._arrays import _make, coo_array, issparse
from piko.science.sparse._storage import buffer, index_dtype, numeric_dtype

from piko import np


def _matrix(a, explicit=False):
    if issparse(a):
        if a.ndim == 2:
            return a
        if a.format == "csr":
            return _make("csr", (1, a.shape[0]), a.data, a._parts)
        return a.reshape(1, -1)
    array = numeric_array(a)
    if array.ndim < 2:
        array = array.reshape(1, array.size)
    if explicit and isinstance(a, np.ndarray):
        m, n = array.shape
        width = index_dtype(array.shape, nnz=array.size)
        size = (array.size,)
        coords = (
            _view([i for i in range(m) for _ in range(n)], size, width),
            _view(list(range(n)) * m, size, width),
        )
        return _make("coo", array.shape, array.reshape(-1), coords, True)
    return coo_array(array)


def _compressed_stack(arrays, shape, fmt, dtype):
    indices, values, ptr = [], [], [0]
    for a in arrays:
        base = len(indices)
        indices.extend(a.indices._flat())
        values.extend(a.data._flat())
        ptr.extend(base + x for x in buffer(a.indptr)[1:])
    size = (len(values),)
    width = index_dtype(shape, (a.indices for a in arrays), len(values))
    parts = _view(indices, size, width), _view(ptr, (len(ptr),), width)
    data = (
        _view(values, size, dtype)
        if all(a.dtype == dtype for a in arrays)
        else _result(values, size, dtype)
    )
    return _make(fmt, shape, data, parts)


def _assemble(entries, shape, dtype, fmt):
    rows, cols, values = [], [], []
    for i, j, block in entries:
        a = block.tocoo()
        rows.extend(r + i for r in a.row._flat())
        cols.extend(c + j for c in a.col._flat())
        values.extend(a.data._flat())
    width = index_dtype(
        shape, (a._parts[0] for _, _, a in entries), len(values)
    )
    size = (len(values),)
    coords = (_view(rows, size, width), _view(cols, size, width))
    data = _result(values, size, dtype)
    return _make("coo", shape, data, coords).asformat(fmt)


def _dtype(arrays, dtype):
    if dtype is None:
        dtype = (
            reduce(_promote, (a.dtype for a in arrays)) if arrays else float
        )
    return numeric_dtype(dtype)


def block_array(blocks, *, format=None, dtype=None):
    """Assemble a rectangular grid of blocks, with None for zero blocks."""
    grid = [list(row) for row in blocks]
    if (
        not grid
        or not grid[0]
        or any(len(row) != len(grid[0]) for row in grid)
    ):
        raise ValueError("Expected a nonempty rectangular grid of blocks")
    heights = [None] * len(grid)
    widths = [None] * len(grid[0])
    entries = []
    for i, row in enumerate(grid):
        for j, block in enumerate(row):
            if block is None:
                continue
            a = _matrix(block)
            m, n = a.shape
            if heights[i] not in (None, m) or widths[j] not in (None, n):
                raise ValueError("Incompatible sparse block dimensions")
            heights[i] = m
            widths[j] = n
            entries.append((i, j, a))
    rows = list(accumulate((n or 0 for n in heights), initial=0))
    cols = list(accumulate((n or 0 for n in widths), initial=0))
    shape = rows[-1], cols[-1]
    arrays = [a for _, _, a in entries]
    dtype = _dtype(arrays, dtype)
    if len(arrays) == len(heights) * len(widths):
        fmt = arrays[0].format
        if fmt in ("csr", "csc") and all(a.format == fmt for a in arrays):
            if format is None:
                format = fmt
            if format == fmt and (
                (fmt == "csr" and len(widths) == 1)
                or (fmt == "csc" and len(heights) == 1)
            ):
                return _compressed_stack(arrays, shape, fmt, dtype)
    return _assemble(
        [(rows[i], cols[j], a) for i, j, a in entries], shape, dtype, format
    )


def hstack(blocks, format=None, dtype=None):
    """Join sparse blocks horizontally."""
    return block_array([blocks], format=format, dtype=dtype)


def vstack(blocks, format=None, dtype=None):
    """Join sparse blocks vertically."""
    return block_array([[a] for a in blocks], format=format, dtype=dtype)


def block_diag(mats, format=None, dtype=None):
    """Place matrices along a block diagonal with zero off-diagonal blocks."""
    entries = []
    rows = cols = 0
    for block in mats:
        a = _matrix(block, explicit=True)
        entries.append((rows, cols, a))
        rows += a.shape[0]
        cols += a.shape[1]
    if not entries:
        raise ValueError("Expected at least one matrix")
    return _assemble(
        entries,
        (rows, cols),
        _dtype([a for _, _, a in entries], dtype),
        format,
    )


def kron(A, B, format=None):
    """Compute a sparse Kronecker product using only stored pairs."""
    a, b = coo_array(A), coo_array(B)
    if a.ndim < b.ndim:
        a = a.reshape(1, -1)
    if b.ndim < a.ndim:
        b = b.reshape(1, -1)
    shape = tuple(m * n for m, n in zip(a.shape, b.shape))
    if not a.nnz or not b.nnz:
        return coo_array(shape).asformat(format)
    size = (a.nnz * b.nnz,)
    width = index_dtype(shape, (a.col, b.col), size[0])
    coords = []
    for x, y, n in zip(a.coords, b.coords, b.shape):
        minor = buffer(y)
        offsets = [i * n + j for i in x._flat() for j in minor]
        coords.append(_view(offsets, size, width))
    right = buffer(b.data)
    dtype = _promote(a.dtype, b.dtype)
    values = _result(
        (v * w for v in a.data._flat() for w in right), size, dtype
    )
    return _make("coo", shape, values, tuple(coords)).asformat(format)
