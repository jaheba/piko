"""Invariant checks for nonunique Schur and Hessenberg bases."""

import numpy
import pytest
from piko.science import linalg
from scipy import linalg as reference


def asarray(a):
    return numpy.array(a.tolist()).reshape(a.shape)


def check_basis(a, t, z):
    t, z = asarray(t), asarray(z)
    tol = 4e-6 if a.dtype.char in "fF" else 1e-12
    numpy.testing.assert_allclose(z.conj().T @ z, numpy.eye(len(a)), atol=tol)
    numpy.testing.assert_allclose(z @ t @ z.conj().T, a, atol=tol, rtol=tol)
    numpy.testing.assert_equal(numpy.tril(t, -2), 0)


@pytest.mark.parametrize("size", [0, 1, 2, 3, 7, 18])
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex64", "complex128"]
)
def test_schur(size, dtype):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(size, size)).astype(dtype)
    if dtype.startswith("complex"):
        a += 1j * rng.normal(size=a.shape)
    h, q = linalg.hessenberg(a, calc_q=True)
    check_basis(a, h, q)
    numpy.testing.assert_equal(asarray(linalg.hessenberg(a)), asarray(h))
    t, z = linalg.schur(a)
    check_basis(a, t, z)
    if dtype.startswith("float"):
        for i in range(1, len(a)):
            if t[i, i - 1]:
                assert t[i, i] == t[i - 1, i - 1]
                assert t[i, i - 1] * t[i - 1, i] < 0
    for u, v in [linalg.rsf2csf(t, z), linalg.schur(a, output="complex")]:
        check_basis(a, u, v)
        numpy.testing.assert_equal(numpy.tril(asarray(u), -1), 0)
        if size:
            expected = list(reference.eigvals(a))
            for x in numpy.diag(asarray(u)):
                y = min(expected, key=lambda y: abs(x - y))
                assert x == pytest.approx(
                    y, abs=1e-5 if a.dtype.char in "fF" else 1e-12
                )
                expected.remove(y)


@pytest.mark.parametrize("size", [3, 5, 8, 13])
def test_schur_cycles(size):
    a = numpy.roll(numpy.eye(size), 1, axis=0)
    check_basis(a, *linalg.schur(a, output="complex"))


def test_schur_errors():
    for a in [[1, 2], [[1, 2]], [[numpy.inf]]]:
        with pytest.raises(ValueError):
            linalg.schur(a)
    with pytest.raises(ValueError):
        linalg.rsf2csf([[0]], [[1, 0], [0, 2]])
    with pytest.raises(ValueError):
        linalg.schur([[1]], output="bad")
    with pytest.raises(NotImplementedError):
        linalg.schur([[1]], sort="lhp")
