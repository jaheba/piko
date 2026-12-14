"""Dense factorizations, permutations, structured solves and residuals."""

import math

import numpy
import pytest
from piko.science import linalg
from scipy import linalg as reference

from piko import np


def check(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    assert str(actual.dtype) == str(expected.dtype)
    tol = 4e-5 if expected.dtype.char in "fF" else 3e-12
    if expected.size:
        numpy.testing.assert_allclose(
            actual.tolist(), expected, rtol=tol, atol=tol
        )


@pytest.mark.parametrize("trans", [0, 1, 2])
def test_strided_factor_views(trans):
    storage = samples((9, 10), "complex128")
    a = storage[1::2, 8:0:-2]
    view = np.asarray(storage.tolist())[1::2, 8:0:-2]
    b = samples((4, 2), "complex128")
    pivots = np.arange(4)
    check(
        linalg.lu_solve((view, pivots), b, trans=trans),
        reference.lu_solve((a, numpy.arange(4)), b, trans=trans),
    )
    for lower in (True, False):
        check(
            linalg.cho_solve((view, lower), b),
            reference.cho_solve((a, lower), b),
        )
        check(
            linalg.solve_triangular(view, b, lower=lower, trans=trans),
            reference.solve_triangular(a, b, lower=lower, trans=trans),
        )


def samples(shape, dtype, seed=42):
    rng = numpy.random.default_rng(seed)
    x = rng.normal(size=shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.normal(size=shape)
    return x.astype(dtype)


TYPES = ["float32", "float64", "complex64", "complex128"]


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("shape", [(3,), (3, 1), (3, 4), (3, 0)])
def test_dense(dtype, shape):
    a = samples((3, 3), dtype)
    b = samples(shape, dtype, seed=123)
    x = np.array(a)[:, ::-1]
    y = np.array(b)
    expected = reference.solve(a[:, ::-1], b)
    check(linalg.solve(x, y), expected)
    check(linalg.inv(x), reference.inv(a[:, ::-1]))
    assert linalg.det(x) == pytest.approx(reference.det(a[:, ::-1]), rel=1e-5)
    check(x, a[:, ::-1])
    check(y, b)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize(
    "shape", [(3, 3), (7, 4), (2, 5), (1, 4), (5, 1), (0, 0)]
)
def test_lu(dtype, shape):
    x = samples(shape, dtype)
    for kwargs in ({}, {"p_indices": True}, {"permute_l": True}):
        for part, expected in zip(
            linalg.lu(x, **kwargs), reference.lu(x, **kwargs), strict=True
        ):
            check(part, expected)
    packed, piv = linalg.lu_factor(x)
    factors, indices = reference.lu_factor(x)
    check(packed, factors)
    check(piv, indices)
    if x.size:
        p, l, u = linalg.lu(x)
        check(p @ l @ u, x)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("trans", [0, 1, 2])
@pytest.mark.parametrize("lower", [False, True])
def test_substitution(dtype, trans, lower):
    a = samples((5, 5), dtype) + numpy.eye(5, dtype=dtype) * 3
    b = samples((5, 4), dtype, seed=120)
    data = linalg.lu_factor(a)
    check(
        linalg.lu_solve(data, b, trans=trans),
        reference.lu_solve(reference.lu_factor(a), b, trans=trans),
    )
    for unit in (False, True):
        kwargs = {"unit_diagonal": unit, "lower": lower, "trans": "NTC"[trans]}
        check(
            linalg.solve_triangular(a, b, **kwargs),
            reference.solve_triangular(a, b, **kwargs),
        )


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("lower", [False, True])
def test_cholesky(dtype, lower):
    x = samples((6, 6), dtype)
    a = x @ x.conj().T + numpy.eye(6, dtype=dtype)
    b = samples((6, 2), dtype)
    kwargs = {"lower": lower}
    check(linalg.cholesky(a, **kwargs), reference.cholesky(a, **kwargs))
    c = linalg.cho_factor(a, **kwargs)
    check(
        linalg.cho_solve(c, b),
        reference.cho_solve(reference.cho_factor(a, **kwargs), b),
    )
    for kind in ("pos", "her", "sym"):
        check(
            linalg.solve(a, b, assume_a=kind, **kwargs),
            reference.solve(a, b, assume_a=kind, **kwargs),
        )
        check(
            linalg.inv(a, assume_a=kind, **kwargs),
            reference.inv(a, assume_a=kind, **kwargs),
        )


@pytest.mark.parametrize(
    "kind",
    ["gen", "diagonal", "lower triangular", "upper triangular", "sym", "pos"],
)
@pytest.mark.parametrize("lower", [False, True])
def test_selected_triangle(kind, lower):
    a = [[4.0, 2.0, 0.5], [1.0, 6.0, 0.25], [0.5, 1.0, 3.0]]
    if kind == "diagonal":
        a = numpy.diag(numpy.diag(a))
    b = [2.0, 4.0, 5.0]
    args = {"assume_a": kind, "lower": lower}
    check(linalg.solve(a, b, **args), reference.solve(a, b, **args))
    check(linalg.inv(a, **args), reference.inv(a, **args))
    check(
        linalg.solve(a, b, transposed=True),
        reference.solve(a, b, transposed=True),
    )


@pytest.mark.parametrize("shape", [(36, 36), (32, 47), (45, 32)])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_dense_pivots(shape, dtype):
    x = samples(shape, dtype)
    p, l, u = linalg.lu(x)
    check(p @ l @ u, x)
    if shape[0] == shape[1]:
        b = samples((shape[0], 2), dtype)
        check(linalg.solve(x, b), reference.solve(x, b))


def test_determinant_range():
    a = numpy.diag([1e250, 1e250, 1e-250, 1e-250])
    assert linalg.det(a) == pytest.approx(1.0)
    assert linalg.det(a[:2, :2]) == math.inf
    assert linalg.det(a[2:, 2:]) == 0.0
    assert linalg.det(numpy.empty((0, 0))) == 1.0
    assert linalg.det([[1, 2], [2, 4]]) == 0.0


def test_residuals():
    a = np.asarray([[0.0, 2.0, 3.0], [4.0, 0.0, 1.0], [2.0, 1.0, 1.0]])
    b = np.asarray([1.0, 2.0, 3.0])
    solution = linalg.solve(a, b)
    assert (a @ solution).tolist() == pytest.approx(b.tolist(), abs=1e-13)
    for row, expected in zip(
        (a @ linalg.inv(a)).tolist(), np.eye(3).tolist(), strict=True
    ):
        assert row == pytest.approx(expected, abs=1e-13)


def test_errors():
    singular = [[1.0, 2.0], [2.0, 4.0]]
    b = [1.0, 2.0]
    with pytest.warns(linalg.LinAlgWarning):
        lu = linalg.lu_factor(singular)
    with pytest.raises(linalg.LinAlgError):
        linalg.lu_solve(lu, b)
    with pytest.raises(linalg.LinAlgError):
        linalg.solve(singular, b)
    with pytest.raises(linalg.LinAlgError):
        linalg.cholesky([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError):
        linalg.inv([1, 2])
    with pytest.raises(ValueError):
        linalg.inv([[1, 2]])
    with pytest.raises(ValueError):
        linalg.solve(singular, [1])
    with pytest.raises(ValueError):
        linalg.solve([[numpy.nan]], [1])
    with pytest.raises(ValueError):
        linalg.solve(singular, b, assume_a="other")
    with pytest.raises(ValueError):
        linalg.solve_triangular(singular, b, trans="X")
    with pytest.raises(ValueError):
        linalg.lu_solve((singular, [2, 3]), b)
    with pytest.raises(ValueError):
        linalg.lu_solve((singular, [1]), b)
    with pytest.raises(ValueError):
        linalg.lu_solve(lu, b, trans=3)
    with pytest.raises(NotImplementedError):
        linalg.solve([[1j]], [1], transposed=True)


@pytest.mark.parametrize(
    "shape", [(1, 1), (2, 6), (7, 3), (8, 8), (3, 0), (0, 5)]
)
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("pivoting", [False, True])
def test_qr(shape, dtype, pivoting):
    a = samples(shape, dtype)
    for mode in ("full", "economic", "raw", "r"):
        actual = linalg.qr(a, mode=mode, pivoting=pivoting)
        expected = reference.qr(a, mode=mode, pivoting=pivoting)
        for part, target in zip(actual, expected, strict=True):
            if isinstance(target, tuple):
                for x, y in zip(part, target, strict=True):
                    check(x, y)
            else:
                check(part, target)
        if mode in ("full", "economic") and a.size:
            q, r = actual[:2]
            check(q @ r, a[:, actual[2].tolist()] if pivoting else a)
            basis = numpy.asarray(q.tolist())
            numpy.testing.assert_allclose(
                basis.conj().T @ basis,
                numpy.eye(q.shape[1]),
                atol=2e-6 if a.dtype.char in "fF" else 1e-13,
            )


@pytest.mark.parametrize("phase", [1.0, 1j, 0.8 + 0.6j])
def test_reflection_with_unrepresentable_update(phase):
    # The first reflection changes a coefficient from +1 to about -0.97.
    # Both endpoints fit at this scale, but their difference overflows.
    a = numpy.zeros((9, 3), dtype=numpy.result_type(phase))
    a[:3] = [[1, phase, 0], [0.25, 0, 0], [0, 0, 1]]
    scale = 1e308
    q, r = linalg.qr(a * scale, mode="economic")
    numpy.testing.assert_allclose(
        numpy.asarray(q.tolist()) @ (numpy.asarray(r.tolist()) / scale),
        a,
        atol=1e-14,
    )
    x, residual, rank, singular = linalg.lstsq(a * scale, a[:, 1] * scale)
    assert rank == 3 and residual == 0
    numpy.testing.assert_allclose(x.tolist(), [0, 1, 0], atol=1e-14)
    numpy.testing.assert_allclose(
        numpy.asarray(singular.tolist()) / scale, reference.svdvals(a)
    )


def test_qr_rank_deficient_and_scaled():
    for scale in (1e-250, 1.0, 1e250):
        data = (
            numpy.array([[0.0, 2.0, 2.0], [1.0, 1.0, 1.0], [0.0, 2.0, 2.0]])
            * scale
        )
        q, r, p = linalg.qr(data, pivoting=True)
        numpy.testing.assert_allclose(
            numpy.asarray((q @ r).tolist()) / scale,
            data[:, p.tolist()] / scale,
            atol=1e-13,
        )
        assert abs(r[-1, -1] / scale) < 1e-13
    with pytest.raises(ValueError):
        linalg.qr([[1.0]], mode="reduced")
    with pytest.raises(NotImplementedError):
        linalg.qr([[1.0]], lwork=12)


@pytest.mark.parametrize(
    "shape", [(1, 1), (3, 7), (8, 4), (8, 8), (0, 3), (4, 0)]
)
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("full", [True, False])
def test_svd(shape, dtype, full):
    a = samples(shape, dtype)
    u, s, vh = linalg.svd(a, full_matrices=full)
    eu, es, evh = reference.svd(a, full_matrices=full)
    assert u.shape == eu.shape
    assert vh.shape == evh.shape
    check(s, es)
    check(linalg.svdvals(a), es)
    if a.size:
        diagonal = linalg.diagsvd(s, u.shape[1], vh.shape[0])
        check(u @ diagonal @ vh, a)
        for basis in (
            numpy.array(u.tolist()),
            numpy.array(vh.tolist()).conj().T,
        ):
            tol = 2e-6 if a.dtype.char in "fF" else 1e-13
            numpy.testing.assert_allclose(
                basis.conj().T @ basis, numpy.eye(basis.shape[1]), atol=tol
            )


@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (5, 5), (0, 2), (4, 0)])
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("cond", [None, 0.5])
def test_least_squares(shape, dtype, cond):
    a = samples(shape, dtype)
    for rhs_shape in ((shape[0],), (shape[0], 2)):
        b = samples(rhs_shape, dtype, seed=8)
        x, r, rank, s = linalg.lstsq(a, b, cond=cond)
        ex, er, ek, es = reference.lstsq(a, b, cond=cond)
        check(x, ex)
        assert rank == ek
        check(s, es)
        if er.shape:
            check(r, er)
        else:
            numpy.testing.assert_allclose(r, er, rtol=1e-5, atol=1e-10)
    p, k = linalg.pinv(a, rtol=cond, return_rank=True)
    ep, ek = reference.pinv(a, rtol=cond, return_rank=True)
    check(p, ep)
    assert k == ek


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("shape", [(4, 9), (10, 6), (4, 4), (5, 40), (40, 5)])
def test_subspaces(shape, dtype):
    a = samples(shape, dtype)
    a[:, 0] = a[:, 1] * 3
    a[:, 2] = 0
    a[0] = 0
    q = linalg.orth(a)
    null = linalg.null_space(a)
    eq = reference.orth(a)
    en = reference.null_space(a)
    for basis, expected in ((q, eq), (null, en)):
        assert basis.shape == expected.shape
        if basis.size:
            u = numpy.array(basis.tolist())
            numpy.testing.assert_allclose(
                u @ u.conj().T, expected @ expected.conj().T, atol=1e-12
            )
    check(linalg.pinv(a), reference.pinv(a))
    b = samples((shape[0],), dtype, seed=12)
    check(
        linalg.lstsq(a, b, cond=1e-12)[0], reference.lstsq(a, b, cond=1e-12)[0]
    )


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("shape", [(90, 5), (5, 90)])
def test_compressed_svd(dtype, shape):
    a = samples(shape, dtype)
    b = samples((shape[0], 3), dtype, seed=13)
    u, s, vh = linalg.svd(a, full_matrices=False)
    check(u @ linalg.diagsvd(s, len(s), len(s)) @ vh, a)
    check(linalg.svdvals(a), reference.svdvals(a))
    check(linalg.svd(a, compute_uv=False), reference.svdvals(a))
    check(linalg.pinv(a), reference.pinv(a))
    x, r, k, s = linalg.lstsq(a, b)
    ex, er, ek, es = reference.lstsq(a, b)
    check(x, ex)
    check(r, er)
    assert k == ek
    check(s, es)


@pytest.mark.parametrize("scale", [1e-245, 1.0, 1e119, 1e210])
@pytest.mark.parametrize("full", [True, False])
def test_svd_repeated_directions(scale, full):
    for a in (numpy.ones((12, 16), dtype=complex), samples((7, 9), "float64")):
        a[:, 1::2] = a[:, :1]
        u, s, vh = [
            numpy.array(x.tolist())
            for x in linalg.svd(a * scale, full_matrices=full)
        ]
        k = len(s)
        numpy.testing.assert_allclose(
            (u[:, :k] * (s / scale)) @ vh[:k], a, atol=2e-13
        )
        for basis in (u, vh.conj().T):
            numpy.testing.assert_allclose(
                basis.conj().T @ basis, numpy.eye(basis.shape[1]), atol=2e-13
            )


def test_tiny_independent_direction():
    for a in (
        [[1e300, 1e-300], [0.0, 1e-300]],
        [[1e-300, 1e300], [1e-300, 0.0]],
    ):
        s = linalg.svdvals(a)
        numpy.testing.assert_allclose(
            s.tolist(), [1e300, 1e-300], rtol=1e-13, atol=0.0
        )


def test_svd_edge_cases():
    for scale in (1e-230, 1e230):
        a = numpy.array([[1.0, -2.0], [3.0, 5.0], [-2.0, 4.0]]) * scale
        numpy.testing.assert_allclose(
            linalg.svdvals(a).tolist(),
            reference.svdvals(a),
            rtol=1e-13,
            atol=0.0,
        )
    check(linalg.pinv(numpy.zeros((5, 3))), numpy.zeros((3, 5)))
    with pytest.raises(ValueError):
        linalg.diagsvd([1, 2], 4, 3)
    with pytest.raises(ValueError):
        linalg.pinv([[1]], atol=-1.0)
    with pytest.raises(NotImplementedError):
        linalg.svd([[1]], lapack_driver="gesvd")
    with pytest.raises(NotImplementedError):
        linalg.lstsq([[1]], [1], lapack_driver="gelsy")


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("kind", [None, 1, 2, 3])
def test_hermitian_eigenproblem(dtype, lower, kind):
    x = samples((6, 6), dtype)
    a = x + x.conj().T
    b = x @ x.conj().T + numpy.eye(6, dtype=dtype) if kind else None
    args = {"type": kind or 1, "lower": lower}
    values, vectors = linalg.eigh(a, b, **args)
    expected = reference.eigvalsh(a, b, **args)
    check(values, expected)
    check(linalg.eigvalsh(a, b, **args), expected)
    w, v = numpy.asarray(values.tolist()), numpy.asarray(vectors.tolist())
    tol = 3e-5 if a.dtype.char in "fF" else 1e-12
    if b is None:
        b = numpy.eye(6)
    if kind == 2:
        lhs, rhs = a @ b @ v, v * w
    elif kind == 3:
        lhs, rhs = b @ a @ v, v * w
    else:
        lhs, rhs = a @ v, (b @ v) * w
    numpy.testing.assert_allclose(lhs, rhs, rtol=tol, atol=tol)
    metric = numpy.linalg.inv(b) if kind == 3 else b
    numpy.testing.assert_allclose(
        v.conj().T @ metric @ v, numpy.eye(6), rtol=tol, atol=tol
    )


@pytest.mark.parametrize("lower", [False, True])
def test_hermitian_selection(lower):
    a = samples((5, 5), "complex128")
    for args in (
        {"subset_by_index": [1, 3]},
        {"subset_by_value": (-0.5, 2.0)},
        {"subset_by_value": (100.0, 101.0)},
    ):
        w, v = linalg.eigh(a, lower=lower, **args)
        expected = reference.eigvalsh(a, lower=lower, **args)
        check(w, expected)
        assert v.shape == (5, len(expected))
    for tol in (None, 0.4, 2.0):
        x, r = linalg.pinvh(a, rtol=tol, lower=lower, return_rank=True)
        ex, er = reference.pinvh(a, rtol=tol, lower=lower, return_rank=True)
        assert r == er
        check(x, ex)


def test_hermitian_limits():
    for scale in (1e-240, 1e240):
        w = linalg.eigvalsh([[0.0, scale], [scale, 0.0]])
        numpy.testing.assert_allclose(
            w.tolist(), [-scale, scale], atol=0.0, rtol=1e-13
        )
    a = numpy.diag([-2.0, 0.0, 1.0, 1.0, 3.0])
    check(
        linalg.eigvalsh(a, subset_by_value=(0.0, 1.0)), numpy.array([1.0, 1.0])
    )
    check(linalg.pinvh(a), reference.pinvh(a))
    for args in (
        {"type": 4},
        {"subset_by_index": (-1, 4)},
        {"subset_by_value": (1.0, 0.0)},
        {"subset_by_value": (0.0, 1.0), "subset_by_index": (1, 2)},
    ):
        with pytest.raises(ValueError):
            linalg.eigh(a, **args)
    with pytest.raises(ValueError):
        linalg.eigh(a, numpy.eye(2))
    with pytest.raises(linalg.LinAlgError):
        linalg.eigvalsh(a, -numpy.eye(5))
    with pytest.raises(ValueError):
        linalg.pinvh(a, rtol=-1)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("keepdims", [True, False])
@pytest.mark.parametrize("axis", [None, 0, -1, (1,), (0, 1), (2, 0)])
def test_norm(dtype, axis, keepdims):
    x = samples((3, 4, 5), dtype)
    if axis is None:
        orders = [None]
    elif isinstance(axis, tuple) and len(axis) == 2:
        orders = [None, 1, -1, 2, -2, "nuc", "fro", math.inf, -math.inf]
    else:
        orders = [None, 1, 0, 2, 3.5, -1.5, math.inf, -math.inf]
    for order in orders:
        actual = linalg.norm(x, order, axis, keepdims)
        expected = reference.norm(x, order, axis, keepdims)
        if expected.shape:
            check(actual, expected)
        else:
            assert actual == pytest.approx(expected)


@pytest.mark.parametrize("name", ["issymmetric", "ishermitian"])
def test_symmetry(name):
    for a in (
        [[1.0, 2.0], [2.0, 4.0]],
        [[1, 1j], [-1j, 3]],
        [[1, 1j], [1j, 2]],
        [[1.0, 1.001], [1.0, 2.0]],
        [[math.nan, 0], [0, 2]],
        [[math.inf, 1], [1, 3]],
        [[1j]],
    ):
        for kwargs in ({}, {"atol": 0.01}, {"rtol": 0.01}):
            assert getattr(linalg, name)(a, **kwargs) == getattr(
                reference, name
            )(a, **kwargs)


def test_norm_extremes():
    for scale in (1e-250, 1e250):
        assert linalg.norm([3 * scale, 4 * scale]) / scale == pytest.approx(
            5.0
        )
    with pytest.raises(ValueError):
        linalg.norm([1, 2], "fro")
    with pytest.raises(ValueError):
        linalg.norm([[1, 2]], 0)
    with pytest.raises(ValueError):
        linalg.norm([[1, 2]], axis=(0, 0))
    with pytest.raises(ValueError):
        linalg.norm([numpy.nan])


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize(
    "band", [(0, 0), (1, 0), (0, 2), (1, 1), (3, 2), (2, 5)]
)
@pytest.mark.parametrize("rhs", [(21,), (21, 4)])
def test_banded(dtype, band, rhs):
    lower, upper = band
    ab = samples((lower + upper + 1, 21), dtype)
    ab[upper] += 4
    if lower and upper:
        ab[upper, 0] = 0
        ab[upper + 1, 0] = 2
        ab[upper - 1, 1] = 1
    b = samples(rhs, dtype, 12)
    actual = linalg.solve_banded(band, np.array(ab)[:, ::-1][:, ::-1], b)
    check(actual, reference.solve_banded(band, ab, b))


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("width", [0, 1, 3, 7])
@pytest.mark.parametrize("lower", [True, False])
def test_positive_banded(dtype, width, lower):
    ab = samples((width + 1, 24), dtype)
    ab[0 if lower else -1] = 32
    b = samples((24, 3), dtype, 12)
    factor = linalg.cholesky_banded(ab, lower=lower)
    check(factor, reference.cholesky_banded(ab, lower=lower))
    target = reference.solveh_banded(ab, b, lower=lower)
    check(linalg.solveh_banded(ab, b, lower=lower), target)
    check(linalg.cho_solve_banded((factor, lower), b), target)


def test_banded_invalid():
    with pytest.raises(linalg.LinAlgError):
        linalg.solve_banded((1, 1), np.zeros((3, 4)), np.ones(4))
    with pytest.raises(linalg.LinAlgError):
        linalg.solve_banded((0, 1), np.zeros((2, 4)), np.ones(4))
    with pytest.raises(linalg.LinAlgError):
        linalg.cholesky_banded([[-2, 1]])
    with pytest.raises(ValueError):
        linalg.solve_banded((1, 2), np.zeros((2, 4)), np.ones(4))
    with pytest.raises(ValueError):
        linalg.solveh_banded([[1, 2, 3]], [1, numpy.inf, 3])


@pytest.mark.parametrize("dtype", [*TYPES, "int64"])
@pytest.mark.parametrize("n", [1, 5, 50])
def test_structured_matrices(dtype, n):
    c = samples((n,), dtype)
    r = samples((n + 3,), dtype, 22)
    check(linalg.circulant(c), reference.circulant(c))
    for name in ("toeplitz", "hankel"):
        for row in (None, r):
            check(
                getattr(linalg, name)(c, row), getattr(reference, name)(c, row)
            )


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize(
    "m,n", [(3, 7), (100, 100), (257, 110), (128, 32), (103, 301), (512, 512)]
)
def test_toeplitz_product(dtype, m, n):
    c = samples((m,), dtype)
    r = samples((n,), dtype, 22)
    for shape in [(n,), (n, 3)]:
        x = samples(shape, dtype, 10)
        check(
            linalg.matmul_toeplitz((c, r), x),
            reference.matmul_toeplitz((c, r), x),
        )


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("n", [1, 3, 16, 75])
def test_toeplitz_solve(dtype, n):
    c = samples((n,), dtype)
    c[0] = 4 * n
    r = samples((n,), dtype, 22)
    for shape in [(n,), (n, 3)]:
        b = samples(shape, dtype, 10)
        for coeffs in (c, (c, r)):
            check(
                linalg.solve_toeplitz(coeffs, b),
                reference.solve_toeplitz(coeffs, b),
            )


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("n", [1, 3, 8, 31])
def test_solve_circulant(dtype, n):
    c = samples((n,), dtype)
    c[0] = 10 * n
    b = samples((n, 3), dtype, 10)
    check(linalg.solve_circulant(c, b), reference.solve_circulant(c, b))
    c = samples((2, 1, n), dtype)
    c[:, :, 0] = 10 * n
    for axis in (0, -1, 1):
        check(
            linalg.solve_circulant(c, b, outaxis=axis),
            reference.solve_circulant(c, b, outaxis=axis),
        )


def test_structured_errors():
    with pytest.raises(linalg.LinAlgError):
        linalg.solve_toeplitz([0, 2], [1, 2])
    with pytest.raises(linalg.LinAlgError):
        linalg.solve_toeplitz([1, 1], [1, 2])
    with pytest.raises(linalg.LinAlgError):
        linalg.solve_circulant([1, 1], [1, 2])
    check(
        linalg.solve_circulant([1, 1], [1, 2], singular="lstsq"),
        reference.solve_circulant([1, 1], [1, 2], singular="lstsq"),
    )
    with pytest.raises(ValueError):
        linalg.solve_toeplitz(([1, 2], [1, 2, 3]), [1, 2, 3])
    with pytest.raises(ValueError):
        linalg.solve_circulant([1, 2], [1, 2, 3])


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("n", [1, 2, 4, 10, 26])
@pytest.mark.parametrize("scale", [1e-6, 1.0, 4.0])
def test_exponential(dtype, n, scale):
    a = samples((n, n), dtype) * scale / numpy.sqrt(n).astype(dtype)
    check(linalg.expm(a), reference.expm(a))


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("method", ["SPS", "blockEnlarge"])
@pytest.mark.parametrize("n", [1, 3, 7])
def test_exponential_derivative(dtype, method, n):
    a = samples((n, n), dtype)
    e = samples((n, n), dtype, 123)
    x, dx = linalg.expm_frechet(a, e, method=method)
    # The derivative is returned in double precision. Compute the oracle
    # with double intermediates too, including for single-precision input.
    wide = numpy.result_type(a.dtype, numpy.float64)
    expected, derivative = reference.expm_frechet(
        a.astype(wide), e.astype(wide)
    )
    check(x, expected)
    check(dx, derivative)
    check(linalg.expm_frechet(a, e, compute_expm=False), derivative)


@pytest.mark.parametrize(
    "name", ["expm", "sinm", "cosm", "tanm", "sinhm", "coshm", "tanhm"]
)
@pytest.mark.parametrize("dtype", TYPES)
def test_matrix_functions(name, dtype):
    values = samples((2, 3, 4, 4), dtype) / 4
    a = np.asarray(values)[:, :, ::-1, :]
    check(
        getattr(linalg, name)(a),
        getattr(reference, name)(values[:, :, ::-1, :]),
    )


def test_triangular_exponential():
    a = numpy.array([[3.0, 1e12, 0], [0.0, 3.5, -1e9], [0.0, 0.0, 3.0]])
    check(linalg.expm(a), reference.expm(a))
    check(linalg.expm(a.T), reference.expm(a.T))
    with pytest.raises(ValueError):
        linalg.expm([[1.0, 2.0]])
    with pytest.raises(ValueError):
        linalg.expm_frechet([[1.0]], np.eye(2))


def check_qr_update(result, expected, original):
    q, r = result
    ref_q, ref_r = expected
    assert q.shape == ref_q.shape and r.shape == ref_r.shape
    check(q @ r, original)
    basis = numpy.asarray(q.tolist())
    tol = 2.0e-5 if q.dtype.name in ("float32", "complex64") else 3.0e-13
    numpy.testing.assert_allclose(
        basis.T.conj() @ basis, numpy.eye(q.shape[1]), atol=tol
    )
    numpy.testing.assert_array_equal(numpy.tril(r.tolist(), -1), 0.0)


@pytest.mark.parametrize("shape", [(7, 4), (3, 3), (4, 7)])
@pytest.mark.parametrize("mode", ["economic", "full"])
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("rank", [1, 2])
def test_qr_update(shape, mode, dtype, rank):
    a = samples(shape, dtype)
    q, r = reference.qr(a, mode=mode)
    u = samples((shape[0], rank), dtype, seed=11)
    v = samples((shape[1], rank), dtype, seed=21)
    if rank == 1:
        u, v = u[:, 0], v[:, 0]
    change = numpy.outer(u, v.conj()) if rank == 1 else u @ v.conj().T
    actual = linalg.qr_update(
        np.array(q), np.array(r), np.array(u), np.array(v)
    )
    check_qr_update(actual, reference.qr_update(q, r, u, v), a + change)


@pytest.mark.parametrize("shape", [(7, 4), (3, 3), (4, 7)])
@pytest.mark.parametrize("mode", ["economic", "full"])
@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("which", ["row", "col"])
@pytest.mark.parametrize("count", [1, 2])
def test_qr_edits(shape, mode, dtype, which, count):
    a = samples(shape, dtype)
    q, r = reference.qr(a, mode=mode)
    axis = int(which == "col")
    new_shape = list(shape)
    new_shape[axis] = count
    u = samples(tuple(new_shape), dtype, seed=11)
    left, right = numpy.split(a, [1], axis=axis)
    new = numpy.concatenate([left, u, right], axis=axis)
    if count == 1:
        u = u.ravel()
    actual = linalg.qr_insert(np.array(q), np.array(r), np.array(u), 1, which)
    check_qr_update(actual, reference.qr_insert(q, r, u, 1, which), new)
    actual = linalg.qr_delete(np.array(q), np.array(r), 1, count, which)
    check_qr_update(
        actual,
        reference.qr_delete(q, r, 1, count, which),
        numpy.delete(a, slice(1, 1 + count), axis=axis),
    )


def test_qr_dependence():
    q, r = np.eye(5)[:, :3], np.eye(3)
    with pytest.raises(linalg.LinAlgError):
        linalg.qr_insert(q, r, [1, 0, 0, 0, 0], 0, "col")
    updated, triangular = linalg.qr_update(q, r, [1, 0, 0, 0, 0], [1, 1, 1])
    check(
        updated @ triangular,
        numpy.eye(5, 3) + numpy.outer([1, 0, 0, 0, 0], [1, 1, 1]),
    )
    q2, r2 = linalg.qr_delete(q, r, 1)
    check(q2 @ r2, numpy.delete(numpy.eye(5, 3), 1, axis=0))
    check(q2.T @ q2, numpy.eye(3))
    with pytest.raises(ValueError):
        linalg.qr_delete(q, r, -6)
    with pytest.raises(ValueError):
        linalg.qr_update(q, r, [1, 0, 0], [1, 1, 1])
