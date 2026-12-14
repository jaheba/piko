"""Matrix exponential actions and reuse of the Taylor basis on a time grid."""

import math

import numpy as np
import pytest
from piko.science import sparse
from piko.science.sparse.linalg import LinearOperator, expm_multiply
from scipy import linalg
from scipy.sparse import linalg as ref

from piko import np as pnp


@pytest.mark.parametrize(
    "fmt", ["dense", "csr", "csc", "coo", "dia", "callback"]
)
@pytest.mark.parametrize("shape", [(7,), (7, 1), (7, 3)])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("times", [(), (0, 1, 21), (-0.8, 1.4, 10, False)])
def test_actions(fmt, shape, complex_data, times):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(7, 7))
    b = rng.normal(size=shape)
    if complex_data:
        a = a + 1j * rng.normal(size=a.shape)
        b = b + 1j * rng.normal(size=b.shape)
    a[abs(a) < 1] = 0
    matrix = pnp.array(a.tolist())
    if fmt == "callback":
        op = LinearOperator(a.shape, lambda v: matrix @ v, dtype=matrix.dtype)
    elif fmt == "dense":
        op = matrix
    else:
        op = sparse.coo_array(matrix).asformat(fmt)
    trace = np.trace(a).item() if fmt == "callback" else None
    actual = expm_multiply(op, b.tolist(), *times, traceA=trace)
    expected = ref.expm_multiply(a, b, *times)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(
        actual.tolist(), expected, rtol=2e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "times", [(1, 0), (1, -1, 20), (0.25, 0.25, 3), (-1, -0.5, 6)]
)
def test_time_order(times):
    a = np.array([[-4.0, 2.0], [1.0, -4.0]])
    b = sparse.eye_array(2)
    result = expm_multiply(sparse.csr_array(a.tolist()), b, *times)
    # (A + 4I)^2 = 2I gives an independent closed form.
    t = np.linspace(*times)
    diagonal = np.exp(-4 * t) * np.cosh(np.sqrt(2) * t)
    lower = np.exp(-4 * t) * np.sinh(np.sqrt(2) * t) / np.sqrt(2)
    expected = np.stack(
        (diagonal, 2 * lower, lower, diagonal), axis=1
    ).reshape(-1, 2, 2)
    np.testing.assert_allclose(
        result.tolist(), expected, rtol=1e-13, atol=1e-14
    )


@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex64", "complex128"]
)
def test_precision(dtype):
    a = np.array([[0, -1], [1, 0]], dtype=dtype)
    b = np.ones(2, dtype=dtype)
    matrix = sparse.csr_array(a.tolist(), dtype=dtype)
    x = pnp.ones(2, dtype=dtype)
    for args in [(), (0, 2, 4)]:
        actual = expm_multiply(matrix, x, *args)
        expected = ref.expm_multiply(a, b, *args)
        assert actual.dtype == expected.dtype.name
        np.testing.assert_allclose(actual.tolist(), expected, rtol=1e-6)


def test_diagonal_and_underflow():
    a = sparse.diags_array([-1e12, -1e5, -1.0])
    result = expm_multiply(a, [1, 2, 3], 1, 0, 3)
    np.testing.assert_allclose(
        result.tolist(),
        [[0, 0, 3 / math.e], [0, 0, 3 / math.sqrt(math.e)], [1, 2, 3]],
    )


def test_products_reused():
    calls = []

    def rotate(v):
        calls.append(v)
        return [-v[1], v[0]]

    op = LinearOperator((2, 2), rotate, dtype=float)
    grid = expm_multiply(op, [1, 0], 0, 1, 101, traceA=0)
    t = np.linspace(0, 1, 101)
    np.testing.assert_allclose(
        grid.tolist(), np.stack([np.cos(t), np.sin(t)], axis=1), atol=1e-15
    )
    assert len(calls) < 25
    with pytest.warns(UserWarning, match="trace"):
        np.testing.assert_allclose(
            expm_multiply(op, [1, 0]).tolist(), grid[-1].tolist()
        )


def test_duplicate_coordinates_and_mixed_arithmetic():
    a = sparse.coo_array(([1, 2, 4], ([0, 0, 1], [0, 0, 0])), shape=(2, 2))
    b = pnp.array([3j, 1, 2j, 4])[::2]
    expected = linalg.expm([[3, 0], [4, 0]]) @ [3j, 2j]
    result = expm_multiply(a, b, traceA=1.5)
    np.testing.assert_allclose(result.tolist(), expected)
    assert a.nnz == 3


@pytest.mark.parametrize("dense", [False, True])
def test_large_nilpotent(dense):
    # The series terminates after two powers despite the enormous norm.
    a = [[0.0, 1e100, 0.0], [0.0, 0.0, 1e100], [0.0, 0.0, 0.0]]
    matrix = a if dense else sparse.csr_array(a)
    out = expm_multiply(matrix, [0, 0, 1])
    np.testing.assert_allclose(out.tolist(), [5e199, 1e100, 1.0])


@pytest.mark.parametrize("n", [2, 3, 7, 128])
def test_asymmetric_tridiagonal(n):
    a = sparse.diags_array(
        [0.3, -1.0, -0.75], offsets=[-1, 0, 1], shape=(n, n)
    )
    b = pnp.arange(n, dtype=float)
    y = expm_multiply(a, b)
    expected = ref.expm_multiply(
        np.array(a.toarray().tolist()), np.arange(n, dtype=float)
    )
    np.testing.assert_allclose(y.tolist(), expected, rtol=2e-13, atol=1e-14)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="square"):
        expm_multiply([[1, 2]], [1, 2])
    with pytest.raises(ValueError, match="row"):
        expm_multiply([[1]], [1, 2])
    with pytest.raises(ValueError, match="row"):
        expm_multiply([[1]], [[[1]]])
    with pytest.raises(TypeError, match="start"):
        expm_multiply([[1]], [1], stop=1)
    with pytest.raises(ValueError, match="time"):
        expm_multiply([[1]], [1], 0, 1, 1)
    with pytest.raises(ValueError, match="finite"):
        expm_multiply([[1]], [1], 0, math.inf)
