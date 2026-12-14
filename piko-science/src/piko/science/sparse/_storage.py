"""Validate and convert coordinate and compressed sparse storage."""

import operator
from itertools import chain, islice, repeat

from piko.np._array import _view
from piko.np._dtype import _cast
from piko.science._axis import numeric_array

from piko import np


def dimensions(shape, fmt):
    shape = tuple(map(operator.index, shape))
    if len(shape) not in (1, 2) or (fmt == "csc" and len(shape) == 1):
        raise ValueError(
            "Expected a vector or matrix, with two dimensions for CSC"
        )
    if min(shape) < 0:
        raise ValueError("Negative dimensions are not allowed")
    return shape


def index_dtype(shape, arrays=(), nnz=0):
    if max(*shape, nnz) > 2**31 - 1 or any(
        a.dtype.itemsize > 4 for a in arrays
    ):
        return "int64"
    return "int32"


def numeric_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype.kind not in "biufc":
        raise TypeError("Sparse arrays require numeric values")
    return dtype


def buffer(a):
    # Most kernels can use the underlying list directly. Honor explicit
    # strided index and data vectors without indexing them one scalar at a time.
    if not a._offset and a._strides == (1,) and len(a._data) == a.size:
        return a._data
    return list(a._flat())


def vector(arg, indices=False):
    a = numeric_array(arg)
    if a.ndim != 1:
        raise ValueError("Expected one-dimensional storage vectors")
    if indices and a.size and a.dtype.kind not in "iu":
        raise TypeError("Sparse indices must be integers")
    return a


def _copy(a, dtype, copy):
    if dtype is None or a.dtype == dtype:
        return a.copy() if copy else a
    return a.astype(dtype)


def coordinate_input(arg, shape, dtype, copy):
    data = vector(arg[0])
    coords = tuple(vector(v, True) for v in arg[1])
    if not coords or any(v.size != data.size for v in coords):
        raise ValueError("Data and coordinates must have matching lengths")
    if shape is None:
        if not data.size:
            raise ValueError("Cannot infer dimensions from empty coordinates")
        shape = tuple(max(c._flat()) + 1 for c in coords)
    shape = dimensions(shape, "coo")
    if len(shape) != len(coords):
        raise ValueError("Expected one coordinate vector per dimension")
    for n, coord in zip(shape, coords):
        if any(not 0 <= i < n for i in coord._flat()):
            raise ValueError("Coordinate out of bounds")
    width = index_dtype(shape, coords, data.size)
    return (
        shape,
        _copy(data, dtype, copy),
        tuple(_copy(v, width, copy) for v in coords),
    )


def compressed_input(arg, shape, dtype, copy, fmt):
    data = vector(arg[0])
    indices, ptr = (vector(v, True) for v in arg[1:])
    if indices.size != data.size or not ptr.size:
        raise ValueError("Invalid compressed array lengths")
    if shape is None:
        if not indices.size:
            raise ValueError("Cannot infer dimensions from empty indices")
        shape = ptr.size - 1, max(indices._flat()) + 1
        if fmt == "csc":
            shape = shape[::-1]
    shape = dimensions(shape, fmt)
    major, minor = layout(shape, fmt)
    pointers = buffer(ptr)
    if ptr.size != major + 1 or pointers[0] != 0 or pointers[-1] != data.size:
        raise ValueError("Invalid compressed index pointer")
    if any(v < w for w, v in zip(pointers, islice(pointers, 1, None))):
        raise ValueError("Index pointers must be nondecreasing")
    if any(not 0 <= i < minor for i in indices._flat()):
        raise ValueError("Minor index out of bounds")
    width = index_dtype(shape, (indices, ptr), data.size)
    return (
        shape,
        _copy(data, dtype, copy),
        (_copy(indices, width, copy), _copy(ptr, width, copy)),
    )


def layout(shape, fmt):
    if len(shape) == 1:
        return 1, shape[0]
    return shape[::-1] if fmt == "csc" else shape


def dense_input(arg, shape, dtype):
    a = numeric_array(arg)
    if shape is not None and tuple(shape) != a.shape:
        raise ValueError("Shape does not match the input")
    shape = dimensions(a.shape, "coo")
    positions, values = [], []
    for i, v in enumerate(a._flat()):
        if v:
            positions.append(i)
            values.append(v)
    n = len(values)
    width = index_dtype(shape, nnz=n)
    if len(shape) == 1:
        coords = (_view(positions, (n,), width),)
    else:
        cols = shape[1]
        coords = (
            _view([i // cols for i in positions], (n,), width),
            _view([i % cols for i in positions], (n,), width),
        )
    data = _view(values, (n,), a.dtype)
    return shape, _copy(data, dtype, False), coords


def expand(shape, fmt, parts):
    indices, ptr = parts
    if len(shape) == 1:
        return (indices,)
    pointers = buffer(ptr)
    major = list(
        chain.from_iterable(
            repeat(i, pointers[i + 1] - pointers[i])
            for i in range(len(pointers) - 1)
        )
    )
    coords = _view(major, (len(major),), indices.dtype), indices
    return coords[::-1] if fmt == "csc" else coords


def compress(shape, fmt, data, coords, merge):
    # Counting by major index avoids sorting the full coordinate list.
    # A CSR-to-CSC conversion already visits minor indices in order.
    size = data.size
    n, _ = layout(shape, fmt)
    width = coords[0].dtype
    if len(shape) == 1:
        parts = coords[0], _view([0, size], (2,), width)
        return ordered(data, parts, merge)
    rows, cols = coords[::-1] if fmt == "csc" else coords
    major = buffer(rows)
    ptr = [0] * (n + 1)
    for i in major:
        ptr[i + 1] += 1
    for i in range(n):
        ptr[i + 1] += ptr[i]
    cursors = ptr[:-1]
    indices = [0] * size
    values = [None] * size
    for i, j, v in zip(major, cols._flat(), data._flat()):
        k = cursors[i]
        indices[k], values[k] = j, v
        cursors[i] = k + 1
    parts = _view(indices, (size,), width), _view(ptr, (n + 1,), width)
    data = _view(values, (size,), data.dtype)
    return ordered(data, parts, True) if merge else (data, parts)


def is_ordered(parts, strict):
    idx, ptr = map(buffer, parts)
    compare = operator.ge if strict else operator.gt
    for i in range(len(ptr) - 1):
        for j in range(ptr[i] + 1, ptr[i + 1]):
            if compare(idx[j - 1], idx[j]):
                return False
    return True


def ordered(data, parts, merge):
    """Sort within each segment and optionally combine duplicate entries."""
    if is_ordered(parts, merge):
        return data, parts
    idx, ptr = map(buffer, parts)
    raw = buffer(data)
    indices, values, pointers = [], [], [0]
    cast = _cast(data.dtype, wrap=True)
    for i in range(len(ptr) - 1):
        last = -1
        for k in sorted(range(ptr[i], ptr[i + 1]), key=idx.__getitem__):
            j = idx[k]
            if merge and j == last:
                values[-1] = cast(values[-1] + raw[k])
            else:
                values.append(raw[k])
                indices.append(j)
            last = j
        pointers.append(len(indices))
    n = len(values)
    width = parts[0].dtype
    return _view(values, (n,), data.dtype), (
        _view(indices, (n,), width),
        _view(pointers, (len(pointers),), width),
    )


def coalesce(data, coords):
    # Sorting just the stored positions keeps even very tall COO arrays sparse.
    keys = list(zip(*(v._flat() for v in coords)))
    values = buffer(data)
    cast = _cast(data.dtype, wrap=True)
    unique, combined = [], []
    for k in sorted(range(len(keys)), key=keys.__getitem__):
        if unique and unique[-1] == keys[k]:
            combined[-1] = cast(combined[-1] + values[k])
        else:
            unique.append(keys[k])
            combined.append(values[k])
    shape = (len(unique),)
    return _view(combined, shape, data.dtype), tuple(
        _view([p[i] for p in unique], shape, v.dtype)
        for i, v in enumerate(coords)
    )


def discard_zeros(data, parts, fmt):
    raw = buffer(data)
    keep = [i for i, v in enumerate(raw) if v]
    if len(keep) == len(raw):
        return data, parts
    shape = (len(keep),)

    def take(a):
        values = buffer(a)
        return _view([values[i] for i in keep], shape, a.dtype)

    if fmt == "coo":
        return take(data), tuple(map(take, parts))
    ptr = parts[1]
    pointers = []
    count = 0
    for end in ptr._flat():
        while count < len(keep) and keep[count] < end:
            count += 1
        pointers.append(count)
    return take(data), (take(parts[0]), _view(pointers, ptr.shape, ptr.dtype))
