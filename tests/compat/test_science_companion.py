"""Matrix constructors using a final vector axis."""

import numpy
import pytest
from piko.science import linalg
from scipy import linalg as reference


def check(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == str(expected.dtype)
    numpy.testing.assert_allclose(
        numpy.array(actual.tolist()).reshape(actual.shape), expected
    )


@pytest.mark.parametrize("n", range(2, 12))
def test_companions(n):
    for a in [
        list(range(1, n + 1)),
        numpy.arange(1, 2 * n + 1, dtype=numpy.float32).reshape(2, n),
        numpy.arange(n) + 1j,
    ]:
        for name in ["companion", "fiedler_companion"]:
            check(getattr(linalg, name)(a), getattr(reference, name)(a))
    for f, s in [
        (numpy.arange(n), numpy.arange(n - 1)),
        (numpy.ones((2, 1, n)), numpy.ones((3, n - 1))),
    ]:
        check(linalg.leslie(f, s), reference.leslie(f, s))


@pytest.mark.parametrize("mode", ["full", "valid", "same"])
@pytest.mark.parametrize("n,m", [(2, 3), (3, 2), (4, 4), (1, 5), (3, 10)])
def test_convolution_matrix(mode, n, m):
    a = numpy.arange(1, 2 * m + 1).reshape(2, m)
    actual = linalg.convolution_matrix(a, n, mode)
    check(actual, reference.convolution_matrix(a, n, mode))
    vector = numpy.arange(n)
    numpy.testing.assert_array_equal(
        numpy.asarray(actual.tolist())[0] @ vector,
        numpy.convolve(a[0], vector, mode),
    )


def test_invalid_companion():
    for c in [[0, 2], [1], []]:
        with pytest.raises(ValueError):
            linalg.companion(c)
    with pytest.raises(ValueError):
        linalg.convolution_matrix([], 1)
    with pytest.raises(ValueError):
        linalg.convolution_matrix([1], 1, "bad")
    with pytest.raises(ValueError):
        linalg.leslie([1, 2], [1, 2])
