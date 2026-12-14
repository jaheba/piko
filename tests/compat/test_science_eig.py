"""Spectral residuals for ordinary and nonsingular generalized problems."""

import numpy
import pytest
from piko.science import linalg
from scipy import linalg as reference
from scipy.optimize import linear_sum_assignment


def asarray(a):
    return numpy.array(a.tolist()).reshape(a.shape)


def compare(values, expected, tol):
    delta = abs(values[:, None] - expected[None, :])
    i, j = linear_sum_assignment(delta)
    numpy.testing.assert_allclose(values[i], expected[j], rtol=tol, atol=tol)


@pytest.mark.parametrize("size", [0, 1, 2, 4, 9, 16])
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex64", "complex128"]
)
@pytest.mark.parametrize("generalized", [False, True])
def test_eigensystem(size, dtype, generalized):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(size, size)).astype(dtype)
    b = numpy.eye(size, dtype=dtype)
    if dtype.startswith("complex"):
        a += 1j * rng.normal(size=a.shape)
    if generalized:
        b += rng.normal(size=a.shape) * 0.1
    args = (a, b) if generalized else (a,)
    expected = reference.eigvals(*args)
    values, left, right = linalg.eig(*args, left=True)
    assert values.shape == (size,)
    assert str(values.dtype) == str(expected.dtype)
    values, left, right = map(asarray, (values, left, right))
    tol = 3e-5 if a.dtype.char in "fF" else 3e-12
    compare(values, expected, tol)
    numpy.testing.assert_allclose(a @ right, (b @ right) * values, atol=tol)
    numpy.testing.assert_allclose(
        a.conj().T @ left, (b.conj().T @ left) * values.conj(), atol=tol
    )
    for basis in (left, right):
        numpy.testing.assert_allclose(
            numpy.linalg.norm(basis, axis=0), 1, atol=tol
        )
    w = linalg.eigvals(*args, homogeneous_eigvals=True)
    assert w.shape == (2, size)
    compare(asarray(w[0]) / asarray(w[1]), expected, tol)


def test_balance_eigenvectors():
    for scale in [1e-120, 1, 1e120]:
        a = numpy.array([[0, scale], [-4 / scale, 0]])
        w, v = map(asarray, linalg.eig(a))
        compare(w, numpy.array([2j, -2j]), 1e-12)
        numpy.testing.assert_allclose(a @ v, v * w, rtol=2e-12, atol=1e-140)


def test_defective_and_invalid():
    a = numpy.eye(25) + numpy.eye(25, k=1)
    w, v = map(asarray, linalg.eig(a))
    numpy.testing.assert_allclose(a @ v, v * w, atol=1e-14)
    assert v.dtype == a.dtype
    with pytest.raises(linalg.LinAlgError):
        linalg.eig([[1]], [[0]])
    with pytest.raises(ValueError):
        linalg.eig([[1]], numpy.eye(2))
