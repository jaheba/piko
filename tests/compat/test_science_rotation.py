"""Batched spatial rotations and spherical interpolation against SciPy."""

import math
import warnings
from itertools import product

import numpy as np
import pytest
from piko.science.spatial.transform import Rotation as R
from piko.science.spatial.transform import Slerp
from scipy.spatial.transform import Rotation as Ref
from scipy.spatial.transform import Slerp as RefSlerp

from piko import np as p


def check(a, b, atol=2.0e-14):
    np.testing.assert_allclose(
        a.tolist() if hasattr(a, "tolist") else a, b, atol=atol, rtol=5.0e-13
    )


def same(a, b):
    assert a.single == b.single and a.shape == b.shape
    check(a.as_matrix(), b.as_matrix())


@pytest.mark.parametrize("shape", [(), (1,), (10,), (2, 3), (3, 1, 7)])
@pytest.mark.parametrize("first", [True, False])
def test_representations(shape, first):
    q = np.random.default_rng(42).normal(size=shape + (4,))
    a = R.from_quat(q.tolist(), scalar_first=first)
    b = Ref.from_quat(q, scalar_first=first)
    same(a, b)
    for canonical in [False, True]:
        check(
            a.as_quat(canonical, scalar_first=first),
            b.as_quat(canonical, scalar_first=first),
        )
    for degrees in [False, True]:
        check(a.as_rotvec(degrees), b.as_rotvec(degrees))
        same(R.from_rotvec(a.as_rotvec(degrees), degrees), b)
    check(a.as_mrp(), b.as_mrp())
    same(R.from_mrp(a.as_mrp()), b)
    check(a.magnitude(), b.magnitude())
    same(R.from_matrix(a.as_matrix()), b)
    same(a.inv(), b.inv())
    for n in [-1, 0, 1, -2, 0.5, 2.5]:
        same(a**n, b**n)


SEQUENCES = [
    "".join(t)
    for chars in ["xyz", "XYZ"]
    for t in product(chars, repeat=3)
    if t[0] != t[1] and t[1] != t[2]
]


@pytest.mark.parametrize("seq", SEQUENCES)
@pytest.mark.parametrize("degrees", [False, True])
def test_euler(seq, degrees):
    angles = np.random.default_rng(22).uniform(-4, 4, (3, 6, 3))
    if degrees:
        angles = np.rad2deg(angles)
    a = R.from_euler(seq, angles.tolist(), degrees)
    b = Ref.from_euler(seq, angles, degrees)
    same(a, b)
    check(a.as_euler(seq, degrees), b.as_euler(seq, degrees), atol=1.0e-11)


@pytest.mark.parametrize("seq", SEQUENCES)
def test_gimbal_lock(seq):
    middle = [0.0, 180.0] if seq[0] == seq[2] else [-90.0, 90.0]
    for angle in middle:
        values = [31.0, angle, 27.0]
        a = R.from_euler(seq, values, True)
        b = Ref.from_euler(seq, values, True)
        with pytest.warns(UserWarning, match="Gimbal lock"):
            recovered = a.as_euler(seq, True)
        check(
            recovered, b.as_euler(seq, True, suppress_warnings=True), 1.0e-12
        )
        same(R.from_euler(seq, recovered, True), b)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            a.as_euler(seq, suppress_warnings=True)


@pytest.mark.parametrize(
    "rot,vec",
    [
        ((), ()),
        ((), (2, 7)),
        ((5,), ()),
        ((2, 1), (3,)),
        ((2, 3), (1, 3)),
        ((3, 1, 3), (3, 1, 3)),
    ],
)
def test_broadcast(rot, vec):
    rng = np.random.default_rng(32)
    q = rng.normal(size=rot + (4,))
    vectors = rng.normal(size=vec + (3,))
    a, b = R.from_quat(q.tolist()), Ref.from_quat(q)
    c, d = R.from_rotvec(vectors.tolist()), Ref.from_rotvec(vectors)
    for inverse in (True, False):
        check(a.apply(vectors.tolist(), inverse), b.apply(vectors, inverse))
    same(a * c, b * d)
    check(
        a.approx_equal(c, atol=95, degrees=True),
        b.approx_equal(d, atol=95, degrees=True),
    )


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
@pytest.mark.parametrize("weighted", [True, False])
def test_mean(axis, weighted):
    rng = np.random.default_rng(21)
    q = rng.normal(size=(4, 6, 4))
    a, b = R.from_quat(q.tolist()), Ref.from_quat(q)
    w = rng.random((4, 6)).tolist() if weighted else None
    same(a.mean(w, axis), b.mean(w, axis))


def test_matrix_projection():
    x = Ref.random(30, rng=42).as_matrix()
    x += np.random.default_rng(23).normal(scale=0.1, size=x.shape)
    same(R.from_matrix(x.tolist()), Ref.from_matrix(x))


def test_limits():
    for q in [[1.0e308, 1.0e308, 1.0e308, 1.0e308], [1.0e-320] * 4]:
        check(R.from_quat(q).as_quat(), [0.5] * 4)
    for rv in [[1.0e-180, 0, 0], [1.0e-11, 1.0e-9, 1.0e-10], [0, 0, math.pi]]:
        np.testing.assert_allclose(
            R.from_rotvec(rv).as_rotvec().tolist(), rv, atol=0.0, rtol=1.0e-14
        )
    a = R.from_quat([-1.0, 0.0, 0.0, 0.0])
    check(a.as_quat(True), [1.0, 0.0, 0.0, 0.0])
    check(a.as_mrp(), [-1.0, 0.0, 0.0])
    same(R.from_euler("x", 30, True), Ref.from_euler("x", 30, True))
    assert R.identity(0).as_quat().shape == (0, 4)
    assert R.identity(2).apply([1, 2, 3]).shape == (2, 3)
    assert R.identity().approx_equal(R.from_quat([0, 0, 0, -1]))


def test_indexing():
    q = R.random(10, rng=33)
    same(q, Ref.from_quat(q.as_quat().tolist()))
    assert len(q) == 10
    check(q.as_quat(), R.random(10, random_state=33).as_quat().tolist())
    check(q[::-1].as_matrix(), q.as_matrix()[::-1].tolist())
    assert q[-1].single
    part = q[:4]
    check(part.as_quat(), q.as_quat()[:4].tolist())
    q[:4] = R.identity()
    check(q[:4].as_matrix(), np.tile(np.eye(3), (4, 1, 1)))
    q[0] = part[-1]
    check(q[0].as_matrix(), part[-1].as_matrix().tolist())
    q[1:4] = q[0:3]
    assert q[1].approx_equal(part[-1])
    assert R.concatenate([part, q[0], q]).shape == (15,)
    assert R.concatenate(part).shape == (4,)
    assert R.identity(shape=(4, 3))[:, 0].shape == (4,)
    check(
        q[p.array([2, 4, 7])].as_quat(),
        q.as_quat()[p.array([2, 4, 7])].tolist(),
    )


def test_slerp():
    x = [1.0, 1.25, 1.5, 3.0, 7.0]
    q = np.random.default_rng(32).normal(size=(5, 4))
    a = Slerp(x, R.from_quat(q.tolist()))
    b = RefSlerp(x, Ref.from_quat(q))
    for values in [x, 1.25, 3.0, 1.0, 7.0, [4.0, 1.1, 2.0, 5.0, 4.0]]:
        same(a(values), b(values))
    pair = R.from_euler("z", [[170.0], [-170.0]], True)
    check(Slerp([0.0, 1.0], pair)(0.5).apply([1, 0, 0]), [-1.0, 0.0, 0.0])
    for values in [[-1.0], [[1.0]], np.nan]:
        with pytest.raises(ValueError):
            a(values)


def test_validation():
    for f, arg in [
        (R.from_quat, [0] * 4),
        (R.from_rotvec, [1, 2]),
        (R.from_matrix, [[1]]),
        (R.from_matrix, np.diag([1, 1, -1]).tolist()),
    ]:
        with pytest.raises(ValueError):
            f(arg)
    for seq in ["", "xx", "zY", "a", "xyzx"]:
        with pytest.raises(ValueError):
            R.from_euler(seq, [1, 2, 3])
    with pytest.raises(ValueError):
        R.identity(2, shape=2)
    with pytest.raises(ValueError):
        R.identity(0).mean()
    with pytest.raises(ValueError):
        R.identity(3).mean([1, 0, -1])
    with pytest.raises(ValueError):
        R.identity(3).apply([[1, 2, 3], [2, 3, 4]])
    with pytest.raises(TypeError):
        len(R.identity())
    with pytest.raises(TypeError):
        R.identity()[0]
    with pytest.raises(TypeError):
        R.random(rng=1, random_state=2)
    for times in [[1.0], [1.0, 1.0], [1.0, 2.0, 3.0]]:
        with pytest.raises(ValueError):
            Slerp(times, R.identity(2))


@pytest.mark.parametrize("size", [2, 3, 7, 128])
@pytest.mark.parametrize("weighted", [True, False])
def test_alignment(size, weighted):
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(2, size, 3))
    weights = rng.random(size).tolist() if weighted else None
    rotation, error, sensitivity = R.align_vectors(
        a.tolist(), b.tolist(), weights, True
    )
    expected, cost, matrix = Ref.align_vectors(a, b, weights, True)
    same(rotation, expected)
    assert error == pytest.approx(cost)
    check(sensitivity, matrix, atol=2.0e-12)
    residual = np.array(rotation.apply(b.tolist()).tolist()) - a
    assert error**2 == pytest.approx(
        np.sum(np.sum(residual**2, axis=1) * (weights if weighted else 1.0))
    )


@pytest.mark.parametrize(
    "a,b",
    [
        ([1, 0, 0], [0, 2, 0]),
        ([0, 2, -1], [0, 2, -1]),
        ([0, 1, 1], [0, -2, -2]),
        ([0, 0, 1], [0, 0, -1]),
        ([0, 0, 1], [1.0e-10, 0, -1]),
    ],
)
def test_primary(a, b):
    actual, err = R.align_vectors(a, b)
    expected, referr = Ref.align_vectors(a, b)
    same(actual, expected)
    assert err == pytest.approx(referr)


def test_constraint():
    rng = np.random.default_rng(13)
    for k in range(5):
        a, b = rng.normal(size=(2, 5, 3))
        weights = rng.uniform(size=5).tolist()
        weights[k] = math.inf
        r, d = R.align_vectors(a.tolist(), b.tolist(), weights)
        expected, cost = Ref.align_vectors(a, b, weights)
        same(r, expected)
        assert d == pytest.approx(cost)


def test_alignment_validation():
    a = [[1, 0, 0], [0, 1, 0]]
    for bad in [[[0, 0, 0]], [[1, 2]], [], [[[1, 2, 3]]], [[1, 2, math.nan]]]:
        with pytest.raises(ValueError):
            R.align_vectors(bad, bad)
    for weights in [[1], [1, -1], [math.inf, math.inf]]:
        with pytest.raises(ValueError):
            R.align_vectors(a, a, weights)
    with pytest.raises(ValueError):
        R.align_vectors(a, a, [math.inf, 1], True)
    with pytest.warns(UserWarning):
        R.align_vectors(a, a, [1, 0])


@pytest.mark.parametrize("group", ["C3", "D5", "C8", "D8", "O", "I", "T"])
@pytest.mark.parametrize("axis", ["X", "y", "Z"])
def test_groups(group, axis):
    a = R.create_group(group, axis)
    b = Ref.create_group(group, axis)
    same(a, b)
    # Every product is represented in the group up to quaternion sign.
    q = np.array(a.as_quat().tolist())
    products = np.array((a[:, None] * a).as_quat().tolist())
    np.testing.assert_allclose(
        np.max(abs(products @ q.T), axis=-1), 1.0, atol=1.0e-14
    )


@pytest.mark.parametrize(
    "left,right",
    [(None, None), ("C3", None), (None, "O"), ("C3", "D4"), ("T", "C5")],
)
def test_reduction(left, right):
    x = R.random(10, rng=42)
    ref = Ref.from_quat(x.as_quat().tolist())
    lgroup, rgroup = [R.create_group(g) if g else None for g in (left, right)]
    a, i, j = x.reduce(lgroup, rgroup, True)
    b, u, v = ref.reduce(
        Ref.create_group(left) if left else None,
        Ref.create_group(right) if right else None,
        True,
    )
    same(a, b)
    for actual, expected in [(i, u), (j, v)]:
        if expected is None:
            assert actual is None
        else:
            assert actual.tolist() == expected.tolist()
    same(x.reduce(lgroup, rgroup), b)


def test_invalid_group():
    for g in ["C0", "W2", "Dx"]:
        with pytest.raises(ValueError):
            R.create_group(g)
    with pytest.raises(ValueError):
        R.identity().reduce(R.identity(0))


@pytest.mark.parametrize("order", ["e", "i", "extrinsic", "intrinsic"])
@pytest.mark.parametrize("phi", [-2.5, -1.0, -0.1, 0.0, 0.5, 1.3, 1.9, 3.0])
def test_davenport(order, phi):
    angles = np.random.default_rng(42).uniform(-170, 170, size=(25, 3))
    axes = np.array(
        [[2.0, 0, 0], [0.0, 3, 0], [math.cos(phi), 0, math.sin(phi)]]
    )
    axes = Ref.from_rotvec([1.2, -2.1, 0.3]).apply(axes)
    if not phi:
        # Use identical primary and final axes to fix the sign convention.
        axes = np.eye(3)[[0, 1, 0]]
    a = R.from_davenport(axes.tolist(), order, angles.tolist(), degrees=True)
    b = Ref.from_davenport(axes, order, angles, degrees=True)
    same(a, b)
    actual = a.as_davenport(axes.tolist(), order, True)
    check(actual, b.as_davenport(axes, order, True), atol=2.0e-11)
    same(R.from_davenport(axes.tolist(), order, actual, True), b)


@pytest.mark.parametrize("seq", SEQUENCES)
def test_near_singular_euler(seq):
    middle = math.pi if seq[0] == seq[2] else math.pi / 2
    a = R.from_euler(seq, [1.32, middle - 1.1e-7, -0.6])
    rebuilt = R.from_euler(seq, a.as_euler(seq))
    assert a.approx_equal(rebuilt, atol=2.0e-14)


def test_davenport_batches():
    axes = np.array([np.eye(3), np.eye(3)[[0, 1, 0]]])
    a = R.from_davenport(axes.tolist(), "e", [1.0, 2.0, 3.0])
    b = Ref.from_davenport(axes, "e", [1.0, 2.0, 3.0])
    same(a, b)
    check(a.as_davenport(axes.tolist(), "e"), b.as_davenport(axes, "e"))
    same(R.from_davenport([1, 0, 0], "i", 1.0), Ref.from_euler("x", 1.0))
    for axes, order in [
        ([[1, 0, 0], [1, 1, 0]], "e"),
        ([0, 1], "e"),
        ([0, 1, 0], "other"),
    ]:
        with pytest.raises(ValueError):
            R.from_davenport(axes, order, [1.0, 2.0])
    with pytest.raises(ValueError):
        R.identity().as_davenport([0, 1, 0], "i")
    with pytest.raises(ValueError):
        R.from_davenport([0, 1, 0], "e", [1.0, 2.0])
