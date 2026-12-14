"""Structured matrices and exact integer construction."""

import numpy
import pytest
from piko.science import linalg
from scipy import linalg as reference


def check(actual, target):
    assert actual.shape == target.shape
    assert actual.dtype == str(target.dtype)
    if target.dtype.kind in "iuO":
        assert actual.tolist() == target.tolist()
    elif target.size:
        numpy.testing.assert_allclose(
            actual.tolist(), target, atol=2e-13, rtol=2e-13
        )


@pytest.mark.parametrize("n", [0, 1, 2, 6, 14, 15, 34, 35, 50])
@pytest.mark.parametrize("exact", [True, False])
def test_combinatorial(n, exact):
    check(linalg.hilbert(n), reference.hilbert(n))
    check(linalg.invhilbert(n, exact), reference.invhilbert(n, exact))
    for kind in ("lower", "upper", "symmetric"):
        for name in ("pascal", "invpascal"):
            args = n, kind, exact
            check(
                getattr(linalg, name)(*args), getattr(reference, name)(*args)
            )


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16, 32])
def test_transforms(n):
    for dtype in [int, float, complex, "uint8"]:
        check(linalg.hadamard(n, dtype), reference.hadamard(n, dtype))
    for scale in [None, "n", "sqrtn"]:
        check(linalg.dft(n, scale), reference.dft(n, scale))
    for full in [True, False]:
        check(linalg.helmert(n, full), reference.helmert(n, full))


def test_blocks():
    for args in [
        (),
        ([],),
        ([1, 2], [[3], [4]]),
        (1, numpy.ones((2, 0)), numpy.ones((2, 2), dtype=complex)),
        (numpy.arange(12).reshape(2, 3, 2), [0, 1]),
        (numpy.ones((2, 1, 1, 2)), numpy.ones((3, 2, 1))),
    ]:
        check(linalg.block_diag(*args), reference.block_diag(*args))
    for a in [[1, 3, 6], [1j, 2, 3], numpy.arange(12).reshape(2, 6)]:
        check(linalg.fiedler(a), reference.fiedler(a))
    for fn in [
        lambda: linalg.pascal(3, "bad"),
        lambda: linalg.hadamard(3),
        lambda: linalg.helmert(0),
        lambda: linalg.hilbert(-1),
        lambda: linalg.dft(3, "bad"),
    ]:
        with pytest.raises(ValueError):
            fn()
    with pytest.raises(TypeError):
        linalg.hadamard(2, bool)
