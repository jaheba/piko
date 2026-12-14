"""Symmetric tridiagonal eigenproblems with residual and storage checks."""

import math

import numpy as np
import pytest
from piko.science import linalg
from scipy import linalg as ref

from piko import np as pnp


@pytest.mark.parametrize("scale", [1e-230, 1.0, 1e230])
@pytest.mark.parametrize("n", [1, 2, 7, 32, 72])
@pytest.mark.parametrize("case", ["full", "index", "value"])
def test_spectrum(n, scale, case):
    rng = np.random.default_rng(n)
    d = rng.normal(size=n)
    e = rng.normal(size=n - 1)
    args = {}
    if case == "index":
        args = {
            "select": "i",
            "select_range": (n // 3, min(n - 1, n // 3 + 1)),
        }
    elif case == "value":
        args = {"select": "v", "select_range": (-0.2, 0.2)}
    expected = ref.eigvalsh_tridiagonal(d, e, **args)
    if case == "value":
        args["select_range"] = (-0.2 * scale, 0.2 * scale)
    a = pnp.array((d * scale).tolist())
    b = pnp.array((e * scale).tolist())
    w, v = linalg.eigh_tridiagonal(a, b, **args)
    assert w.shape == expected.shape and v.shape == (n, len(expected))
    vals = linalg.eigvalsh_tridiagonal(a, b, **args)
    np.testing.assert_allclose(
        np.array(vals.tolist()) / scale, expected, atol=2e-14
    )
    np.testing.assert_allclose(
        np.array(w.tolist()) / scale, expected, atol=2e-14
    )
    z = np.array(v.tolist())
    matrix = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    np.testing.assert_allclose(
        matrix @ z, z * expected, rtol=3e-13, atol=3e-14
    )
    np.testing.assert_allclose(z.T @ z, np.eye(len(expected)), atol=5e-14)
    assert (
        a.tolist() == (d * scale).tolist()
        and b.tolist() == (e * scale).tolist()
    )


def test_repeated_roots():
    # Four disconnected copies of the same chain give a repeated
    # eigenvalue. Any orthonormal basis for that eigenspace is valid.
    n = 256
    e = np.ones(n - 1)
    e[63::64] = 0
    values, vectors = linalg.eigh_tridiagonal(
        [0.0] * n, e.tolist(), select="i", select_range=(0, 3)
    )
    w = np.array(values.tolist())
    v = np.array(vectors.tolist())
    np.testing.assert_allclose(w, -2 * math.cos(math.pi / 65), rtol=2e-15)
    np.testing.assert_allclose(v.T @ v, np.eye(4), atol=1e-14)
    residual = -w * v
    residual[:-1] += e[:, None] * v[1:]
    residual[1:] += e[:, None] * v[:-1]
    assert np.max(abs(residual)) < 1e-14


def test_selected_low_modes():
    n = 2048
    w, v = linalg.eigh_tridiagonal(
        [2.0] * n, [-1.0] * (n - 1), select="i", select_range=(0, 2)
    )
    t = np.arange(1, 4) * math.pi / (n + 1)
    np.testing.assert_allclose(
        w.tolist(), 4 * np.sin(t / 2) ** 2, rtol=1e-10, atol=5e-16
    )
    exact = np.sin(np.arange(1, n + 1)[:, None] * t) * math.sqrt(2 / (n + 1))
    v = np.array(v.tolist())
    np.testing.assert_allclose(abs(np.sum(v * exact, axis=0)), 1, rtol=1e-13)
    np.testing.assert_allclose(v.T @ v, np.eye(3), atol=2e-14)


@pytest.mark.parametrize("n", [10, 31, 64])
@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_dense_reduction(n, scale):
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, n))
    a = x + x.T
    data = pnp.array((a * scale).tolist())
    w, v = linalg.eigh(data)
    expected = ref.eigvalsh(a)
    values = linalg.eigvalsh(data)
    np.testing.assert_allclose(
        np.array(values.tolist()) / scale, expected, atol=3e-14
    )
    np.testing.assert_allclose(
        np.array(w.tolist()) / scale, expected, atol=3e-14
    )
    v = np.array(v.tolist())
    np.testing.assert_allclose(a @ v, v * expected, atol=5e-14)
    np.testing.assert_allclose(v.T @ v, np.eye(n), atol=2e-14)


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_generalized(kind):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(17, 17))
    a = x + x.T
    b = x @ x.T + np.eye(len(x))
    w, v = linalg.eigh(a.tolist(), b.tolist(), type=kind)
    w, v = np.array(w.tolist()), np.array(v.tolist())
    np.testing.assert_allclose(w, ref.eigvalsh(a, b, type=kind), atol=3e-13)
    lhs = {1: a @ v, 2: a @ b @ v, 3: b @ a @ v}[kind]
    rhs = (b @ v if kind == 1 else v) * w
    np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=3e-12)


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_hermitian_reduction(kind):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 20)) + 1j * rng.normal(size=(20, 20))
    a = x + x.conj().T
    b = x @ x.conj().T + np.eye(len(x))
    w, v = linalg.eigh(a.tolist(), b.tolist(), type=kind)
    w, v = np.array(w.tolist()), np.array(v.tolist())
    np.testing.assert_allclose(w, ref.eigvalsh(a, b, type=kind), atol=2e-12)
    lhs = {1: a @ v, 2: a @ b @ v, 3: b @ a @ v}[kind]
    rhs = (b @ v if kind == 1 else v) * w
    np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=8e-12)
    metric = np.linalg.inv(b) if kind == 3 else b
    np.testing.assert_allclose(
        v.conj().T @ metric @ v, np.eye(len(w)), atol=5e-14
    )
    inverse = np.array(linalg.pinvh(a.tolist()).tolist())
    np.testing.assert_allclose(a @ inverse, np.eye(len(w)), atol=5e-13)


def test_diagonal_and_selection():
    d = [1e-300, 3.0, 1.0, 1.0, 1e300]
    matrix = np.diag(d * 2).tolist()
    assert linalg.eigvalsh(matrix).tolist() == sorted(d * 2)
    assert linalg.eigh(matrix)[0].tolist() == sorted(d * 2)
    e = [0.0] * 4
    assert linalg.eigvalsh_tridiagonal(d, e).tolist() == sorted(d)
    assert linalg.eigvalsh_tridiagonal(d, e, "v", (1.0, 3.0)).tolist() == [3.0]
    assert linalg.eigvalsh_tridiagonal(d, e, "i", (1, 2)).tolist() == [
        1.0,
        1.0,
    ]
    x = pnp.ones(8, dtype="float32")
    assert linalg.eigvalsh_tridiagonal(x, x[:-1]).dtype == "float32"
    w = linalg.eigvalsh_tridiagonal([2, 2], [-1], "i", (0, 0), tol=1e-5)
    assert abs(w[0] - 1) < 1e-5


def test_errors():
    for d, e in [([], []), ([1, 2], [1, 1]), ([[1]], []), ([math.nan], [])]:
        with pytest.raises(ValueError):
            linalg.eigh_tridiagonal(d, e)
    with pytest.raises(TypeError):
        linalg.eigh_tridiagonal([1j, 1.0], [2.0])
    for key, bounds in [
        ("i", (0, 2)),
        ("v", (1, 0)),
        ("v", None),
        ("i", (0.0, 1.0)),
        ("x", (1, 2)),
    ]:
        with pytest.raises(ValueError):
            linalg.eigh_tridiagonal(
                [0.0, 1.0], [2.0], select=key, select_range=bounds
            )
    with pytest.raises(NotImplementedError):
        linalg.eigvalsh_tridiagonal([1.0], [], lapack_driver="stev")
