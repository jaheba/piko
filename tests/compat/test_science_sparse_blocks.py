"""Sparse assembly checks against SciPy."""

import numpy as np
import pytest
from piko.science import sparse
from scipy import sparse as ref

from piko import np as pnp


def compare(a, b):
    assert a.shape == b.shape
    assert a.format == b.format
    assert a.nnz == b.nnz
    assert a.dtype == str(b.dtype)
    np.testing.assert_array_equal(
        np.array(a.toarray().tolist()).reshape(a.shape), b.toarray()
    )


@pytest.mark.parametrize("source", ["coo", "csr", "csc", "dia"])
@pytest.mark.parametrize("fmt", [None, "coo", "csr", "csc"])
@pytest.mark.parametrize("dtype", [None, "complex64"])
def test_stack(source, fmt, dtype):
    a = sparse.eye_array(3, format=source)
    b = ref.eye_array(3, format=source)
    for name in ("vstack", "hstack", "block_diag"):
        x = getattr(sparse, name)([a, 2 * a, a], format=fmt, dtype=dtype)
        y = getattr(ref, name)([b, 2 * b, b], format=fmt, dtype=dtype)
        compare(x, y)
    compare(
        sparse.block_array([[a, None], [a, 2 * a]], format=fmt, dtype=dtype),
        ref.block_array([[b, None], [b, 2 * b]], format=fmt, dtype=dtype),
    )


@pytest.mark.parametrize("a", [[1, 0, 3], [[3, 0], [0, 2]], [[0, 0], [0, 0]]])
@pytest.mark.parametrize("b", [[2, 0], [[0], [4]], [[1, 0, 0], [0, 0, 3]]])
@pytest.mark.parametrize("fmt", ["csr", "coo"])
def test_kron(a, b, fmt):
    x = sparse.kron(sparse.csr_array(a), b, format=fmt)
    y = ref.kron(ref.csr_array(a), b, format=fmt)
    compare(x, y)


def test_mixed_blocks():
    a = sparse.csr_array([1, 0, 2])
    b = ref.csr_array([1, 0, 2])
    for name in ("hstack", "vstack", "block_diag"):
        compare(getattr(sparse, name)([a, a]), getattr(ref, name)([b, b]))
    compare(
        sparse.block_diag([a, [[1j, 0]], pnp.array([[1, 0]]), 4]),
        ref.block_diag([b, [[1j, 0]], np.array([[1, 0]]), 4]),
    )
    compare(
        sparse.block_array([[None, a], [a, None]]),
        ref.block_array([[None, b], [b, None]]),
    )
    with pytest.raises(ValueError):
        sparse.block_array([[a], [a, a]])
    with pytest.raises(ValueError):
        sparse.vstack([a, a.reshape(3, 1)])
    with pytest.raises(ValueError):
        sparse.block_diag([])


def test_no_expansion_of_empty_blocks():
    n = 2**34
    a = sparse.coo_array(([3], ([0], [n - 1])), shape=(1, n))
    b = sparse.block_diag([a, a, a], format="csr")
    assert b.indices.tolist() == [n - 1, 2 * n - 1, 3 * n - 1]
    c = sparse.kron(a, sparse.eye_array(2))
    assert c.shape == (2, 2 * n)
    assert c.col.tolist() == [2 * n - 2, 2 * n - 1]
