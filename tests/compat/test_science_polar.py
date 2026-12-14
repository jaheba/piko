"""Matrix roots, Procrustes maps and angles between subspaces."""

import numpy
import pytest
from piko.science import linalg
from scipy import linalg as reference


def asarray(a):
    return numpy.array(a.tolist()).reshape(a.shape)


@pytest.mark.parametrize(
    "shape", [(0, 2), (2, 0), (2, 2), (4, 7), (9, 2), (6, 6)]
)
@pytest.mark.parametrize("complex_input", [False, True])
def test_polar(shape, complex_input):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=shape)
    if complex_input:
        a = a + 1j * rng.normal(size=shape)
    for side in ("left", "right"):
        u, p = map(asarray, linalg.polar(a, side))
        ref_u, ref_p = reference.polar(a, side)
        numpy.testing.assert_allclose(u, ref_u, atol=2e-12)
        numpy.testing.assert_allclose(p, ref_p, atol=2e-12)
    b = rng.normal(size=shape)
    r, scale = linalg.orthogonal_procrustes(a, b)
    r = asarray(r)
    target, s = reference.orthogonal_procrustes(a, b)
    assert scale == pytest.approx(s, abs=1e-12)
    numpy.testing.assert_allclose(
        r.T.conj() @ r, numpy.eye(shape[1]), atol=2e-12
    )
    assert numpy.linalg.norm(a @ r - b) == pytest.approx(
        numpy.linalg.norm(a @ target - b), abs=1e-12
    )
    if min(shape) > 0:
        actual = linalg.subspace_angles(a, b)
        numpy.testing.assert_allclose(
            actual.tolist(), reference.subspace_angles(a, b), atol=2e-12
        )


def test_tiny_angles_and_shapes():
    a = [[1], [0]]
    assert linalg.subspace_angles(a, [[1], [1e-12]])[0] == pytest.approx(
        1e-12, abs=1e-27
    )
    assert linalg.subspace_angles(a, [[0], [0]]).size == 0
    with pytest.raises(ValueError):
        linalg.polar(a, "bad")
    with pytest.raises(ValueError):
        linalg.orthogonal_procrustes(a, [[1]])
    with pytest.raises(ValueError):
        linalg.subspace_angles(a, [[1]])


@pytest.mark.parametrize("n", [1, 2, 3, 7, 13])
@pytest.mark.parametrize("complex_input", [False, True])
def test_square_root(n, complex_input):
    rng = numpy.random.default_rng(716)
    a = rng.normal(size=(3, n, n))
    if complex_input:
        a = a + 1j * rng.normal(size=a.shape)
    actual = asarray(linalg.sqrtm(a))
    numpy.testing.assert_allclose(actual @ actual, a, atol=1e-11)
    numpy.testing.assert_allclose(actual, reference.sqrtm(a), atol=1e-11)


def test_singular_roots():
    with pytest.warns(linalg.LinAlgWarning):
        root = asarray(linalg.sqrtm(numpy.diag([0, 2, -1])))
    numpy.testing.assert_allclose(root, numpy.diag([0, numpy.sqrt(2), 1j]))
    with pytest.raises(linalg.LinAlgError):
        linalg.sqrtm([[0, 1], [0, 0]])
    with pytest.raises(ValueError):
        linalg.sqrtm([[1, 2]])
    assert linalg.sqrtm(numpy.empty((4, 0, 0))).shape == (4, 0, 0)
