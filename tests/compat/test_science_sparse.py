"""Cross-check sparse array storage and transformations against SciPy."""

import numpy as np
import pytest
from piko.science import sparse
from scipy import sparse as ref

from piko import np as pnp

FORMATS = ["coo_array", "csr_array", "csc_array"]
DENSE = [[0, -2, 0, 1], [0, 0, 0, 0], [1, 0, 3, -4]]
RAW = ([2, 4, 0, -2, 1, -1], ([2, 0, 1, 2, 2, 2], [3, 0, 3, 3, 1, 0]))


def pair(name, *args, **kwargs):
    return getattr(sparse, name)(*args, **kwargs), getattr(ref, name)(
        *args, **kwargs
    )


def equal(a, b):
    assert a.shape == b.shape
    assert a.dtype == str(b.dtype)
    np.testing.assert_array_equal(np.array(a.tolist()).reshape(b.shape), b)


def check(a, b, storage=True):
    assert sparse.issparse(a)
    assert a.format == b.format
    assert a.shape == b.shape
    assert a.ndim == b.ndim
    assert a.size == a.nnz == b.nnz
    equal(a.toarray(), b.toarray())
    if storage:
        equal(a.data, b.data)
        if b.format == "coo":
            equal(a.col, b.col)
            equal(a.row, b.row)
        else:
            assert a.has_sorted_indices == b.has_sorted_indices
            equal(a.indices, b.indices)
            equal(a.indptr, b.indptr)


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("arg", [DENSE, RAW, (0, 3), (3, 0), (2, 5)])
def test_formats(name, arg):
    a, b = pair(name, arg)
    check(a, b)
    check(a.T, b.T)
    for fmt in ["coo", "csr", "csc"]:
        check(a.asformat(fmt), b.asformat(fmt))
    for k in range(-4, 6):
        equal(a.diagonal(k), b.diagonal(k))
    for x, y in zip(a.nonzero(), b.nonzero(), strict=True):
        equal(x, y)
    for x, y in zip(sparse.find(a), ref.find(b), strict=True):
        equal(x, y)
    assert a.count_nonzero() == b.count_nonzero()
    for axis in (0, 1, -1, -2):
        equal(a.count_nonzero(axis), b.count_nonzero(axis))
    a.eliminate_zeros()
    b.eliminate_zeros()
    check(a, b)


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize(
    "key",
    [
        0,
        -1,
        (slice(None), -2),
        (slice(1, None), slice(None, None, -1)),
        (slice(None, None, -1), slice(1, 4, 2)),
        (slice(0, 0), slice(0, 0)),
        (..., 2),
        (1, 3),
        (-1, -1),
    ],
)
def test_slicing(name, key):
    a, b = pair(name, DENSE)
    x, y = a[key], b[key]
    if ref.issparse(y):
        check(x, y, False)
    else:
        assert x == y


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("order", ["C", "F"])
def test_dense_and_reshape(name, order):
    a, b = pair(name, DENSE, dtype="complex64")
    for shape in [(2, -1), (12,), (4, 3)]:
        check(
            a.reshape(shape, order=order), b.reshape(shape, order=order), False
        )
    equal(a.toarray(order=order), b.toarray(order=order))
    target = pnp.ones((4, 3), dtype="complex64").T
    assert a.toarray(out=target) is target
    equal(target, b.toarray())


@pytest.mark.parametrize("name", FORMATS[:2])
def test_vector(name):
    for arg in [[0, 2, 0, 3], ([1, -3, 2], ([3, 1, 3],)), (0,)]:
        a, b = pair(name, arg)
        check(a, b)
        check(a.T, b.T)
        check(a[::-1], b[::-1], False)
        check(a.reshape(1, -1), b.reshape(1, -1), False)
        assert a.count_nonzero() == b.count_nonzero()
        with pytest.raises(ValueError):
            a.tocsc()


@pytest.mark.parametrize("name", FORMATS[1:])
def test_compressed(name):
    a, b = pair(name, ([1, 4, 3, 0, -1], [2, 1, 0, 0, 2], [0, 2, 2, 5]))
    assert not a.has_canonical_format
    check(a, b)
    check(a.sorted_indices(), b.sorted_indices())
    a.sum_duplicates()
    b.sum_duplicates()
    assert a.has_canonical_format
    check(a, b)
    a.eliminate_zeros()
    b.eliminate_zeros()
    check(a, b)


@pytest.mark.parametrize("name", FORMATS)
def test_buffer_sharing(name):
    a = getattr(sparse, name)(DENSE)
    assert a.asformat(name[:3]) is a
    b = a.asformat(name[:3], copy=True)
    first = a.data[0]
    t = a.T
    t.data[0] = 42
    assert a.data[0] == 42
    assert b.data[0] == first
    assert a.astype("int64", copy=False) is a
    assert a.astype(float).dtype == "float64"
    assert not sparse.issparse(a.data)


def test_large_shape_and_strides():
    values = pnp.array([1, 2, 3], dtype="int8")[::-1]
    a = sparse.coo_array((values, ([2**35, 2**35, 0], [1, 1, 2**34])))
    assert a.row.dtype == "int64"
    assert a[2**35, 1] == 5
    assert a.T[2**34, 0] == 1
    a.sum_duplicates()
    assert a.data.tolist() == [1, 5]
    assert a.nnz == 2


@pytest.mark.parametrize(
    "arg",
    [
        ((1, 2), ([1, 0], [1])),
        ([1], ([-1], [0])),
        ([1], ([2], [1])),
        ([1], [-1], [0, 1, 1]),
        ([1], [0], [0, 1, 0]),
        ([1], [0], [0, 2, 1]),
        ([1], [0], [0, 1]),
        ([1], [2], [0, 0, 1]),
    ],
)
def test_invalid_indices(arg):
    with pytest.raises(ValueError):
        sparse.csr_array(arg, shape=(2, 2))


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize(
    "dtype",
    [
        "int8",
        "uint16",
        "float32",
        "float64",
        "complex64",
        "complex128",
        "bool",
    ],
)
def test_products(name, dtype):
    values = np.array(DENSE).astype(dtype)
    if values.dtype.kind == "c":
        values *= 1 + 2j
    a, b = pair(name, values.tolist(), dtype=dtype)
    for rhs in [
        np.arange(8, dtype=float)[::2],
        np.arange(12).reshape(3, 4).T,
        np.zeros((4, 0)),
        np.ones((4, 1)),
        np.arange(4).astype(dtype),
    ]:
        other = pnp.array(rhs.tolist(), dtype=str(rhs.dtype)).reshape(
            rhs.shape
        )
        equal(a @ other, b @ rhs)
        equal(a.dot(other), b.dot(rhs))
    for fmt in ["csr", "coo", "csc"]:
        check(a @ a.T.asformat(fmt), b @ b.T.asformat(fmt), False)
        check(a + a.asformat(fmt), b + b.asformat(fmt), False)
        check(a.multiply(a.asformat(fmt)), b.multiply(b.asformat(fmt)), False)
        if dtype != "bool":
            check(a - a.asformat(fmt), b - b.asformat(fmt), False)
    for scale in [2, 0.5, [1, 2, -3, 1], [[1], [2], [3]]]:
        check(a * scale, b * scale, False)
    check(a / 2, b / 2, False)
    check(a.conj(), b.conj())
    check(a.power(2), b.power(2))
    magnitude = abs(a)
    assert magnitude.dtype == str(abs(b).dtype)
    np.testing.assert_allclose(
        magnitude.toarray().tolist(), abs(b).toarray(), rtol=1e-7
    )
    for axis in (None, 0, 1, -1):
        for f in ("sum", "mean"):
            x, y = getattr(a, f)(axis), getattr(b, f)(axis)
            assert str(x.dtype) == str(y.dtype)
            np.testing.assert_allclose(
                x.tolist() if axis is not None else x, y, rtol=2e-6
            )


@pytest.mark.parametrize("name", FORMATS)
@pytest.mark.parametrize("dtype", ["bool", "int8", "uint8"])
@pytest.mark.parametrize("out_dtype", [None, "float64"])
def test_full_sum_coalesces_in_storage_dtype(name, dtype, out_dtype):
    values = [127, 127, 3]
    if name == "coo_array":
        raw = values, ([0, 0, 0], [1, 1, 1])
    else:
        raw = values, [1, 1, 1], [0, 3, 3]
    a, b = pair(name, raw, shape=(2, 2), dtype=dtype)
    assert a.mean() == b.mean()
    for axis in (0, 1):
        equal(a.sum(axis=axis), b.sum(axis=axis))
    assert a.nnz == b.nnz == 3
    expected = b.sum(dtype=out_dtype)
    assert a.sum(dtype=out_dtype) == expected
    assert a.nnz == b.nnz == 1
    assert a.tocsr().sum(dtype=out_dtype) == expected


@pytest.mark.parametrize("axis", [None, 0, -1])
def test_vector_sum_coalesces_duplicates(axis):
    a, b = pair("coo_array", ([True, True], ([0, 0],)), shape=(2,))
    assert a.sum(axis=axis) == b.sum(axis=axis) == 1
    assert a.nnz == b.nnz == 1


@pytest.mark.parametrize("name", FORMATS)
def test_product_shapes_and_duplicates(name):
    a, b = pair(name, RAW)
    u, v = pair("csr_array", [1, 0, 2, 2])
    check(a @ u, b @ v, False)
    check(u @ a.T, v @ b.T, False)
    assert u @ u == v @ v
    assert u @ pnp.array([3, 5, 7, 9])[::-1] == v @ np.array([9, 7, 5, 3])
    check(a @ a.T, b @ b.T, False)
    out = pnp.empty(4, dtype="int64")
    assert a.sum(axis=0, out=out) is out
    equal(out, b.sum(axis=0))
    with pytest.raises(ValueError):
        a @ pnp.ones(3)
    with pytest.raises(ValueError):
        a + a.T
    with pytest.raises(NotImplementedError):
        a**0


def test_sparse_product_large_dimensions():
    n = 2**34
    a = sparse.csr_array(([2, 3], ([0, 1], [n - 1, 2])), shape=(2, n))
    b = sparse.coo_array(
        ([4, 5, 6], ([n - 1, 2, 2], [8, n - 1, 3])), shape=(n, n)
    )
    c = a @ b
    assert c.shape == (2, n) and c.nnz == 3
    assert c.indices.dtype == "int64"
    assert c[0, 8] == 8 and c[1, n - 1] == 15 and c[1, 3] == 18
    assert (a @ a.T).toarray().tolist() == [[4, 0], [0, 9]]
