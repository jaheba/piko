"""Representation and group properties of Euclidean rigid transforms."""

import math

import numpy as np
import pytest
from piko.science.spatial.transform import RigidTransform as T
from piko.science.spatial.transform import Rotation as R
from scipy.spatial.transform import RigidTransform as Ref
from scipy.spatial.transform import Rotation as RefR


def same(a, b):
    assert a.single == b.single and a.shape == b.shape
    np.testing.assert_allclose(
        a.as_matrix().tolist(), b.as_matrix(), atol=2.0e-13, rtol=5.0e-13
    )


@pytest.mark.parametrize("shape", [(), (1,), (10,), (2, 3)])
@pytest.mark.parametrize("scalar_first", [False, True])
def test_rigid(shape, scalar_first):
    rng = np.random.default_rng(42)
    values = rng.normal(size=shape + (6,))
    a = T.from_exp_coords(values.tolist())
    b = Ref.from_exp_coords(values)
    same(a, b)
    same(T.from_matrix(a.as_matrix()), b)
    same(T.from_components(*a.as_components()), b)
    same(
        T.from_translation(a.translation), Ref.from_translation(b.translation)
    )
    same(T.from_rotation(a.rotation), Ref.from_rotation(b.rotation))
    np.testing.assert_allclose(
        a.as_exp_coords().tolist(), b.as_exp_coords(), atol=1.0e-13
    )
    d = a.as_dual_quat(scalar_first=scalar_first)
    same(T.from_dual_quat(d, scalar_first=scalar_first), b)
    same(
        T.from_dual_quat(
            b.as_dual_quat(scalar_first=scalar_first).tolist(),
            scalar_first=scalar_first,
        ),
        b,
    )
    same(a, Ref.from_dual_quat(d.tolist(), scalar_first=scalar_first))
    for n in (-2, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0):
        same(a**n, b**n)


@pytest.mark.parametrize(
    "shape,other",
    [((), ()), ((), (7,)), ((4, 1), (3,)), ((4, 3), (3,)), ((2, 3), ())],
)
def test_compose(shape, other):
    rng = np.random.default_rng(125)
    q = rng.normal(size=shape + (4,))
    t = rng.normal(size=other + (3,))
    x = rng.normal(size=other + (3,))
    r = R.from_quat(q.tolist())
    a = T.from_components(t.tolist(), r)
    b = Ref.from_components(t, RefR.from_quat(q))
    same(a, b)
    same(a.inv(), b.inv())
    same(r * a, RefR.from_quat(q) * b)
    same(a * r, b * RefR.from_quat(q))
    c = T.from_translation(x.tolist())
    matrix = np.array(a.as_matrix().tolist())
    np.testing.assert_allclose(
        (a * c).as_matrix().tolist(),
        matrix @ np.array(c.as_matrix().tolist()),
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        (a * a.inv()).as_matrix().tolist(),
        np.broadcast_to(np.eye(4), matrix.shape),
        atol=2.0e-14,
    )
    for inverse in (False, True):
        np.testing.assert_allclose(
            a.apply(x.tolist(), inverse).tolist(),
            b.apply(x, inverse),
            atol=1.0e-13,
        )


@pytest.mark.parametrize(
    "angle",
    [0.0, 1.0e-18, 1.0e-11, 1.0e-7, 1.0e-4, 0.01, math.pi / 2, math.pi],
)
def test_exp_map(angle):
    w = [angle, 0.0, 0.0, 1.0, -2.0, 3.0]
    t = T.from_exp_coords(w)
    np.testing.assert_allclose(
        t.as_exp_coords().tolist(), w, rtol=1.0e-14, atol=1.0e-15
    )
    half = t**0.5
    np.testing.assert_allclose(
        (half * half).as_matrix().tolist(),
        t.as_matrix().tolist(),
        atol=1.0e-14,
    )
    same(t, Ref.from_exp_coords(w))


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
@pytest.mark.parametrize("weighted", [True, False])
def test_mean(axis, weighted):
    rng = np.random.default_rng(41)
    values = rng.normal(size=(4, 6, 6))
    a, b = T.from_exp_coords(values.tolist()), Ref.from_exp_coords(values)
    w = rng.random((4, 6)).tolist() if weighted else None
    same(a.mean(w, axis), b.mean(np.asarray(w) if weighted else None, axis))


def test_batches_and_errors():
    a = T.identity(3)
    a[1:] = T.from_translation([1, 2, 3])
    assert len(a) == 3 and a[1].single
    assert a.translation.tolist() == [[0, 0, 0], [1, 2, 3], [1, 2, 3]]
    assert T.concatenate([a, a[1]]).shape == (4,)
    assert T.concatenate(iter([a, a])).shape == (6,)
    assert T.identity(shape=(0, 2)).as_matrix().shape == (0, 2, 4, 4)
    for matrix in [
        np.eye(3).tolist(),
        np.zeros((4, 4)).tolist(),
        np.diag([-1, 1, 1, 1]).tolist(),
    ]:
        with pytest.raises(ValueError):
            T.from_matrix(matrix)
    with pytest.raises(TypeError):
        T.from_components([1, 2, 3], [[1]])
    with pytest.raises(ValueError):
        T.from_dual_quat([1, 2])
    same(
        T.from_dual_quat([0, 0, 0, 0, 1, 2, 3, 4]),
        Ref.from_translation([2, 4, 6]),
    )
