"""Linear maps and iterative solutions checked against SciPy."""

import numpy as np
import pytest
from piko.science import sparse
from piko.science.sparse import linalg as la
from scipy.sparse import linalg as ref

from piko import np as pnp


@pytest.mark.parametrize(
    "fmt", ["dense", "coo", "csr", "csc", "dia", "callback"]
)
def test_operator(fmt):
    A = np.array([[1 + 2j, 0, 3 - 4j], [0, 2j, 1]])
    x = pnp.array(A.tolist())
    if fmt == "callback":
        h = pnp.array(A.conj().T.tolist())
        op = la.LinearOperator(A.shape, lambda v: x @ v, lambda v: h @ v)
    else:
        op = la.aslinearoperator(
            x if fmt == "dense" else sparse.coo_array(x).asformat(fmt)
        )
    assert la.aslinearoperator(op) is op
    assert op.shape == A.shape and op.dtype == "complex128"
    for m, b in [
        (op, A),
        (op.T, A.T),
        (op.H, A.conj().T),
        (op.H @ op, A.conj().T @ A),
        (op * 3 + op - (2j * op), (4 - 2j) * A),
        ((op * 2j).H, (A * 2j).conj().T),
    ]:
        v = np.arange(b.shape[1]) + 1j
        z = np.arange(b.shape[0]) - 2j
        np.testing.assert_allclose((m @ pnp.array(v.tolist())).tolist(), b @ v)
        np.testing.assert_allclose(
            m.rmatvec(z.tolist()).tolist(), b.conj().T @ z
        )
        for k in (1, 3):
            y = np.arange(v.size * k).reshape(v.size, k)
            np.testing.assert_allclose(m.matmat(y.tolist()).tolist(), b @ y)
            np.testing.assert_allclose(
                m.rmatmat((b @ y).tolist()).tolist(), b.conj().T @ (b @ y)
            )


def test_operator_errors():
    op = la.LinearOperator((3, 3), lambda x: x, dtype=float)
    twice = 2 * op
    assert (twice**3)([1, 2, 3]).tolist() == [8, 16, 24]
    with pytest.raises(ValueError):
        op**-1
    with pytest.raises(NotImplementedError):
        op.rmatvec([1, 2, 3])
    with pytest.raises(ValueError):
        op.matvec([1, 2])
    with pytest.raises(ValueError):
        op @ 3
    with pytest.raises(ValueError):
        op @ la.aslinearoperator(pnp.eye(4))
    with pytest.raises(ValueError):
        la.LinearOperator((3, 3), lambda x: 1)


@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "complex64", "complex128", "int32"]
)
@pytest.mark.parametrize(
    "fmt", ["dense", "csr", "coo", "csc", "dia", "callback"]
)
def test_solvers(method, dtype, fmt):
    rng = np.random.default_rng(42)
    a = rng.integers(-4, 5, (12, 12))
    if dtype.startswith("complex"):
        a = a + 1j * rng.integers(-4, 5, a.shape)
    a = (a @ a.conj().T + 80 * np.eye(12)).astype(dtype)
    if method == "bicgstab":
        a[0, 2] += 20
    b = rng.integers(-3, 4, (12, 1)).astype(dtype)
    x = pnp.array(a.tolist(), dtype=dtype)
    y = pnp.array(b.tolist(), dtype=dtype)
    if fmt == "callback":
        op = la.LinearOperator(a.shape, lambda v: x @ v, dtype=dtype)
    elif fmt == "dense":
        op = x
    else:
        op = sparse.coo_array(x).asformat(fmt)
    tol = 2e-5 if dtype in ("complex64", "float32") else 1e-10
    history = []
    actual, info = getattr(la, method)(
        op,
        y,
        rtol=tol,
        callback=history.append,
        **({"callback_type": "pr_norm"} if method == "gmres" else {}),
    )
    expected, status = getattr(ref, method)(a, b, rtol=tol)
    assert info == status == 0
    assert len(history) > 1 and history[0] is not history[-1]
    assert actual.shape == (12,) and actual.dtype == str(expected.dtype)
    np.testing.assert_allclose(
        actual.tolist(), expected, atol=tol / 5, rtol=tol * 10
    )
    assert (
        np.linalg.norm(a @ actual.tolist() - b.ravel())
        <= tol * np.linalg.norm(b) * 1.02
    )


@pytest.mark.parametrize("method", ["cg", "bicgstab"])
def test_preconditioned(method):
    f = getattr(la, method)
    values = [1.0, 10.0, 100.0, 1000.0]
    a = sparse.diags_array(values)
    inverse = sparse.diags_array([1 / v for v in values])
    b = pnp.ones(4)
    for x0 in [None, "Mb", [1, 0, 0, 0]]:
        x, info = f(a, b, x0=x0, M=inverse, maxiter=2)
        assert info == 0
        np.testing.assert_allclose(x.tolist(), [1 / v for v in values])
    assert f(a, b, maxiter=1)[1] == 1
    assert f(a, pnp.zeros(4), x0=b)[0].tolist() == [0] * 4
    for bad in [{"M": pnp.eye(3)}, {"x0": pnp.ones(5)}, {"atol": -1}]:
        with pytest.raises(ValueError):
            f(a, b, **bad)
    for factor in [1e-200, 1e200]:
        x, info = f(a, b * factor, M=inverse)
        assert info == 0
        np.testing.assert_allclose(
            (x / factor).tolist(), [1 / v for v in values]
        )


@pytest.mark.parametrize("solve", [la.cg, la.bicgstab])
def test_unattainable_residual(solve):
    # The second component of A @ x cannot resolve 0.3 to this tolerance.
    a = sparse.csr_array([[1.0, 1.0], [1.0, 1.0 + 1e-12]])
    b = pnp.array([1.0, 0.3])
    x, info = solve(a, b, rtol=1e-12, maxiter=20)
    assert np.linalg.norm((a @ x - b).tolist()) > 1e-10
    assert info != 0

    # An exact internal solution can also round on return.
    a = pnp.array([[3.0]], dtype="float32")
    b = pnp.ones(1, dtype="float32")
    x, info = solve(a, b, rtol=1e-12, maxiter=5)
    assert abs(3 * x.item() - 1) > 1e-12
    assert info != 0


def test_matrix_free():
    n = 10000
    calls = []

    def action(x):
        calls.append(x.shape)
        y = 4 * x
        y[1:] -= x[:-1]
        y[:-1] -= x[1:]
        return y

    a = la.LinearOperator((n, n), action, dtype=float)
    x, info = la.cg(a, pnp.ones(n), rtol=1e-9)
    assert info == 0
    assert 5 < len(calls) < 20
    assert set(calls) == {(n,)}
    assert np.linalg.norm((action(x) - 1).tolist()) < 1.0e-7


@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("restart", [1, 4, None])
@pytest.mark.parametrize("mode", ["pr_norm", "legacy", "x"])
def test_gmres_restarts(complex_data, restart, mode):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(12, 12)) + 10 * np.eye(12)
    b = rng.normal(size=12)
    if complex_data:
        a = a + 1j * rng.normal(size=a.shape)
        b = b + 1j * rng.normal(size=b.shape)
    m = np.linspace(0.05, 0.2, 12)
    options = {
        "rtol": 1e-10,
        "restart": restart,
        "maxiter": 100,
        "callback_type": mode,
    }
    p_history = []
    s_history = []
    x, info = la.gmres(
        sparse.csr_array(a.tolist()),
        b.tolist(),
        M=sparse.diags_array(m.tolist()),
        callback=p_history.append,
        **options,
    )
    y, status = ref.gmres(
        a,
        b,
        M=np.diag(m),
        callback=lambda v: s_history.append(v.copy()),
        **options,
    )
    assert info == status == 0
    assert np.linalg.norm(a @ x.tolist() - b) <= options[
        "rtol"
    ] * np.linalg.norm(b)
    np.testing.assert_allclose(x.tolist(), y, atol=2e-10)
    if mode != "x":
        n = min(8, len(s_history))
        np.testing.assert_allclose(p_history[:n], s_history[:n], atol=1e-12)
    else:
        np.testing.assert_allclose(p_history[-1].tolist(), x.tolist())


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
@pytest.mark.parametrize("initial", [None, [1 / 3]])
def test_gmres_output_precision(dtype, initial):
    a = pnp.array([[3.0]], dtype=dtype)
    b = pnp.ones(1, dtype=dtype)
    x, status = la.gmres(a, b, x0=initial, rtol=1e-12, maxiter=5)
    assert abs(3 * x.item() - 1) > 1e-12
    assert status > 0
    assert la.gmres(a, b, x0=initial, rtol=1e-6)[1] == 0


def test_gmres_breakdown():
    x, status = la.gmres(pnp.zeros((2, 2)), [1.0, 2.0], maxiter=5)
    assert status == 5 and x.tolist() == [0.0, 0.0]
    x, status = la.gmres(sparse.eye_array(3), [1.0, 2.0, 3.0], maxiter=1)
    assert status == 0
    np.testing.assert_allclose(x.tolist(), [1.0, 2.0, 3.0])
    history = []
    a = sparse.diags_array([1.0, 2.0, 3.0, 5.0])
    with pytest.warns(DeprecationWarning):
        x, status = la.gmres(
            a, pnp.ones(4), maxiter=2, callback=history.append
        )
    assert status == 2 and len(history) == 2
    for kw in [{"restart": 0}, {"callback_type": "residual"}]:
        with pytest.raises(ValueError):
            la.gmres(a, pnp.ones(4), **kw)


@pytest.mark.parametrize("shape", [(16, 6), (6, 16), (10, 10)])
@pytest.mark.parametrize("damp", [0.0, 0.75])
@pytest.mark.parametrize("complex_data", [False, True])
@pytest.mark.parametrize("fmt", ["csr", "csc", "callback", "dense"])
def test_lsqr(shape, damp, complex_data, fmt):
    rng = np.random.default_rng(42)
    a = rng.normal(size=shape)
    if complex_data:
        a = a + 1j * rng.normal(size=shape)
    b = rng.normal(size=shape[0])
    x0 = rng.normal(size=shape[1])
    matrix = pnp.array(a.tolist())
    if fmt == "callback":
        h = pnp.array(a.conj().T.tolist())
        op = la.LinearOperator(
            a.shape, lambda v: matrix @ v, lambda v: h @ v, dtype=matrix.dtype
        )
    else:
        op = (
            matrix
            if fmt == "dense"
            else sparse.csr_array(matrix).asformat(fmt)
        )
    kw = {"atol": 1.0e-11, "btol": 1.0e-11, "damp": damp, "calc_var": True}
    result = la.lsqr(op, b.tolist(), x0=x0.tolist(), **kw)
    expected = ref.lsqr(a, b, x0=x0, **kw)
    x, status, iters, rnorm, augmented, anorm, acond, arnorm, xnorm, var = (
        result
    )
    assert status == expected[1]
    assert 0 < iters <= 2 * shape[1]
    dense = (
        np.linalg.lstsq(
            np.vstack([a, damp * np.eye(shape[1])]),
            np.concatenate([b - a @ x0, np.zeros(shape[1])]),
            rcond=None,
        )[0]
        + x0
    )
    np.testing.assert_allclose(x.tolist(), dense, rtol=1.0e-8, atol=1.0e-9)
    np.testing.assert_allclose(
        x.tolist(), expected[0], rtol=1.0e-8, atol=1.0e-9
    )
    residual = a @ x.tolist() - b
    assert rnorm == pytest.approx(np.linalg.norm(residual), abs=1.0e-8)
    assert xnorm == pytest.approx(np.linalg.norm(dense - x0), rel=1.0e-8)
    assert augmented == pytest.approx(
        np.hypot(rnorm, damp * xnorm), abs=1.0e-9
    )
    assert anorm > 0 and acond >= 1
    assert arnorm < 1.0e-7
    if iters == expected[2] and shape[0] != shape[1]:
        np.testing.assert_allclose(var.tolist(), expected[-1], atol=1.0e-7)
        np.testing.assert_allclose([anorm, acond], expected[5:7], rtol=1.0e-7)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
@pytest.mark.parametrize("damp", [0.0, 0.5])
def test_lsqr_common_scale(scale, damp):
    a = sparse.diags_array([scale, 2 * scale])
    x, status, steps, *_ = la.lsqr(a, [scale, 2 * scale], damp=damp * scale)
    expected = ref.lsqr(np.diag([1.0, 2.0]), [1.0, 2.0], damp=damp)
    assert (status, steps) == expected[1:3]
    np.testing.assert_allclose(x.tolist(), expected[0], rtol=1e-13)


def test_lsqr_stopping():
    a = sparse.diags_array([1.0, 2.0, 3.0, 5.0])
    assert la.lsqr(a, [0, 0, 0, 0])[1:3] == (0, 0)
    assert la.lsqr(a, [1, 2, 3, 5], x0=[1] * 4)[1:3] == (0, 0)
    assert la.lsqr(a, [1] * 4, iter_lim=1)[1:3] == (7, 1)
    assert la.lsqr(a, [1] * 4, conlim=1.5)[1] == 3
    zero = sparse.csr_array((8, 5))
    assert la.lsqr(zero, [1] * 8)[1:3] == (0, 0)
    x = la.lsqr(sparse.csr_array([[1.0, 2.0], [2.0, 4.0]]), [3, 6])[0]
    np.testing.assert_allclose(x.tolist(), [0.6, 1.2])


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "dia"])
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex128", "int32"]
)
def test_sparse_triangular(fmt, lower, unit, dtype):
    from scipy import sparse as sp

    rng = np.random.default_rng(42)
    a = rng.integers(-2, 3, (12, 12))
    if dtype.startswith("complex"):
        a = a + 1j * rng.integers(-2, 3, a.shape)
    a = np.tril(a, -1) if lower else np.triu(a, 1)
    if not unit:
        a = a + 5 * np.eye(12)
    a = a.astype(dtype)
    x = sparse.csr_array(a.tolist(), dtype=dtype).asformat(fmt)
    y = sp.csr_array(a)
    assert la.is_sptriangular(x) == ref.is_sptriangular(y)
    assert la.spbandwidth(x) == ref.spbandwidth(y)
    for shape in [(12,), (12, 3)]:
        b = rng.integers(-3, 4, shape).astype(dtype)
        rhs = pnp.array(b.tolist(), dtype=dtype)
        actual = la.spsolve_triangular(x, rhs, lower=lower, unit_diagonal=unit)
        expected = ref.spsolve_triangular(
            y, b, lower=lower, unit_diagonal=unit
        )
        assert actual.dtype == str(expected.dtype)
        np.testing.assert_allclose(
            actual.tolist(), expected, atol=2e-6, rtol=1e-5
        )
        np.testing.assert_array_equal(rhs.tolist(), b)


def test_triangular_invalid():
    from piko.science.linalg import LinAlgError

    with pytest.raises(LinAlgError):
        la.spsolve_triangular(
            sparse.csr_array([[1.0, 0.0], [2.0, 0.0]]), [3, 4]
        )
    with pytest.raises(ValueError):
        la.spsolve_triangular(sparse.eye_array(3), [3, 4])
    with pytest.raises(ValueError):
        la.spsolve_triangular(sparse.csr_array([[1, 2], [0, 2]]), [1, 2])
    a = sparse.coo_array(([0.0, 1.0], ([1, 0], [0, 0])))
    assert la.spbandwidth(a) == (1, 0)
    assert la.is_sptriangular(a) == (True, False)


@pytest.mark.parametrize("axis", [None, (1, 0), 0, 1, -1])
@pytest.mark.parametrize("order", [None, 1, -1, np.inf, -np.inf])
def test_sparse_norm(axis, order):
    from scipy import sparse as sp

    a = np.array([[2 + 3j, 4.0, 1.0], [0, 5j, 0], [3j, 0, 1], [0, 0, 0]])
    x = sparse.csr_array(a.tolist())
    actual = la.norm(x, order, axis=axis)
    with np.errstate(divide="ignore"):
        expected = ref.norm(sp.csr_array(a), order, axis=axis)
    np.testing.assert_allclose(
        actual.tolist() if isinstance(actual, pnp.ndarray) else actual,
        expected,
    )


def test_norm_large_shape_and_duplicates():
    a = sparse.coo_array(([4.0, 3.0, -4.0], ([0, 2, 0], [3, 2**34, 3])))
    assert la.norm(a) == 3.0
    assert la.norm(a, 1) == 3.0
    assert la.norm(a, -1) == 0.0
    assert la.norm(a, axis=1).tolist() == [0.0, 0.0, 3.0]
    b = sparse.csr_array([0.0, 3.0, 4.0])
    assert la.norm(b) == 5.0
    assert la.norm(b, 1).tolist() == [7.0]
    assert la.norm(b, 0) == 2


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "complex64", "complex128"]
)
@pytest.mark.parametrize("permc", [None, "NATURAL"])
def test_sparse_lu(fmt, dtype, permc):
    from scipy import sparse as sp

    rng = np.random.default_rng(42)
    n = 36
    a = rng.normal(size=(n, n))
    if dtype.startswith("complex"):
        a = a + 1j * rng.normal(size=a.shape)
    a[rng.uniform(size=a.shape) < 0.9] = 0
    a = (a + np.eye(n) * 5)[rng.permutation(n)].astype(dtype)
    x = sparse.csr_array(a.tolist(), dtype=dtype).asformat(fmt)
    y = sp.csc_array(a)
    factors = la.splu(x, permc_spec=permc)
    assert factors.shape == a.shape and factors.nnz >= 2 * n
    lower = np.array(factors.L.toarray().tolist())
    upper = np.array(factors.U.toarray().tolist())
    assert np.all(np.diag(lower) == 1.0)
    assert np.all(np.triu(lower, 1) == 0.0) and np.all(
        np.tril(upper, -1) == 0.0
    )
    restored = (lower @ upper)[
        np.ix_(factors.perm_r.tolist(), factors.perm_c.tolist())
    ]
    tol = 3e-6 if dtype in ("float32", "complex64") else 1e-12
    np.testing.assert_allclose(restored, a, rtol=tol, atol=tol)
    for shape in [(n,), (n, 1), (n, 3)]:
        b = rng.normal(size=shape).astype(dtype)
        rhs = pnp.array(b.tolist(), dtype=dtype)
        actual = la.spsolve(x, rhs, permc_spec=permc)
        expected = ref.spsolve(y, b)
        assert actual.dtype == str(expected.dtype)
        np.testing.assert_allclose(
            actual.tolist(), expected, rtol=tol, atol=tol
        )
        for trans, mat in [("N", a), ("T", a.T), ("H", a.conj().T)]:
            answer = factors.solve(rhs, trans=trans)
            assert answer.shape == shape
            np.testing.assert_allclose(
                mat @ answer.tolist(), b, rtol=tol, atol=tol
            )
    b = rng.normal(size=(n, 4)).astype(dtype)
    b[rng.random(size=b.shape) < 0.9] = 0
    solution = la.spsolve(x, sparse.csc_array(b.tolist(), dtype=dtype))
    assert solution.format == ("csr" if fmt == "csr" else "csc")
    np.testing.assert_allclose(
        a @ solution.toarray().tolist(), b, atol=tol, rtol=tol
    )
    inverse = la.inv(x)
    np.testing.assert_allclose(
        a @ inverse.toarray().tolist(), np.eye(n), atol=tol, rtol=tol
    )


def test_lu_singular_and_reuse():
    a = sparse.csr_array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(RuntimeError):
        la.splu(a)
    with pytest.warns(la.MatrixRankWarning):
        x = la.spsolve(a, [1.0, 2.0])
    assert np.isnan(x.tolist()).all()
    a = sparse.csc_array([[0.0, 2.0], [3.0, 1.0]])
    solve = la.factorized(a)
    a.data[0] = 0.0
    assert solve([2.0, 4.0]).tolist() == [1.0, 1.0]
    assert solve([0.0, 6.0]).tolist() == [2.0, 0.0]
    with pytest.raises(ValueError):
        solve([1, 2, 3])
    with pytest.raises(TypeError):
        solve([1, 1j])
    with pytest.raises(ValueError):
        la.splu(a, diag_pivot_thresh=2)
    with pytest.raises(NotImplementedError):
        la.splu(a, permc_spec="COLAMD")


def test_lu_diagonal_sparse_rhs():
    n = 10000
    a = sparse.eye_array(n, format="csc") * 4
    x = la.inv(a)
    assert x.nnz == n and x.data.tolist() == [0.25] * n
    b = sparse.csr_array(([2.0, 3.0], ([1, n - 1],)), shape=(n,))
    y = la.spsolve(a, b)
    assert y.shape == (n,) and y[1] == 0.5 and y[-1] == 0.75
