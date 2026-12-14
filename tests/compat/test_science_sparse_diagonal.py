"""DIA layout, padding and banded products."""

import numpy as np
import pytest
from piko.science import sparse
from scipy import sparse as ref

from piko import np as pnp


def compare(a, b):
    assert a.format == b.format
    assert a.shape == b.shape
    assert a.dtype == str(b.dtype)
    assert a.nnz == b.nnz
    np.testing.assert_array_equal(
        np.array(a.toarray().tolist()).reshape(a.shape), b.toarray()
    )
    if a.format == "dia":
        assert a.data.shape == b.data.shape
        np.testing.assert_array_equal(a.offsets.tolist(), b.offsets)
        np.testing.assert_array_equal(
            np.array(a.data.tolist()).reshape(a.data.shape), b.data
        )


@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (4, 4), (0, 3), (0, 0)])
@pytest.mark.parametrize("fmt", [None, "coo", "csr", "csc", "dia"])
def test_eye(shape, fmt):
    m, n = shape
    for k in range(-m, n + 1):
        a = sparse.eye_array(m, n, k=k, format=fmt)
        b = ref.eye_array(m, n, k=k, format=fmt)
        compare(a, b)
        assert a.sum() == b.sum()
        np.testing.assert_array_equal(
            (a @ pnp.arange(n)).tolist(), b @ np.arange(n)
        )


@pytest.mark.parametrize("shape", [(4, 4), (3, 5), (5, 3)])
@pytest.mark.parametrize("fmt", [None, "coo", "csr", "csc"])
@pytest.mark.parametrize("dtype", [None, "float32", "complex128"])
def test_bands(shape, fmt, dtype):
    kw = {"shape": shape, "offsets": [-2, 0, 1], "format": fmt, "dtype": dtype}
    values = [1, [3, 0, 5, 7, 9], -3]
    a = sparse.diags_array(values, **kw)
    b = ref.diags_array(values, **kw)
    compare(a, b)
    compare(a.T, b.T)
    compare(a.copy(), b.copy())
    compare(a.tocsr(), b.tocsr())
    assert a.count_nonzero() == b.count_nonzero()
    np.testing.assert_array_equal(a.sum(axis=1).tolist(), b.sum(axis=1))
    np.testing.assert_array_equal(
        (a @ pnp.arange(shape[1])[::-1]).tolist(),
        b @ np.arange(shape[1])[::-1],
    )
    np.testing.assert_array_equal(
        (a @ a.T).toarray().tolist(), (b @ b.T).toarray()
    )


@pytest.mark.parametrize(
    "arg",
    [(3, 4), [[1, 2, 0], [0, 3, 4]], ([[99, 1, 3], [2, 3, 77]], [1, -1])],
)
def test_construct(arg):
    kw = (
        {"shape": (3, 4)}
        if isinstance(arg, tuple) and isinstance(arg[0], list)
        else {}
    )
    a = sparse.dia_array(arg, **kw)
    b = ref.dia_array(arg, **kw)
    compare(a, b)
    compare(a.tocsr().todia(), b.tocsr().todia())
    compare(a.astype(float), b.astype(float))
    compare(3 * a, 3 * b)
    np.testing.assert_array_equal(
        a.reshape(-1).toarray().tolist(), b.reshape(-1).toarray()
    )


def test_implicit_shape_and_errors():
    compare(
        sparse.diags_array([2.0, 3.0], offsets=1),
        ref.diags_array([2.0, 3.0], offsets=1),
    )
    with pytest.warns(FutureWarning):
        assert sparse.diags_array([1, 2]).dtype == "float64"
    for kw in [
        {"shape": (4, 4)},
        {"offsets": 4, "shape": (2, 2)},
        {"offsets": [0, 0]},
    ]:
        with pytest.raises(ValueError):
            sparse.diags_array([1.0, 2.0], **kw)
    with pytest.raises(ValueError):
        sparse.dia_array(([[1]], [0]))
    with pytest.raises(TypeError):
        sparse.eye_array(3)[0]
    with pytest.raises(ValueError):
        sparse.csr_array([1, 2]).todia()


def test_wide_upper_diagonal():
    n = 2**34
    a = sparse.eye_array(3, n, k=n - 2, format="csr")
    assert a.nnz == 2
    assert a.indices.tolist() == [n - 2, n - 1]
