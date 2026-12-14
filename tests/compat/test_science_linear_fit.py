"""Constrained dense linear fits and optimality conditions."""

import math

import numpy
import pytest
from piko.science import optimize
from scipy import optimize as reference

from piko import np


@pytest.mark.parametrize(
    "m,n", [(1, 1), (3, 7), (8, 8), (10, 4), (70, 10), (32, 64)]
)
@pytest.mark.parametrize("column", [False, True])
def test_nnls(m, n, column):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(m, n))
    b = rng.normal(size=(m, 1) if column else (m,))
    x, norm = optimize.nnls(np.array(a.T.tolist()).T, b.tolist())
    expected, error = reference.nnls(a, b)
    assert x.dtype == "float64"
    assert x.shape == (n,)
    assert min(x.tolist()) >= 0
    assert norm == pytest.approx(error, abs=1e-12)
    residual = a @ x.tolist() - b.ravel()
    assert numpy.linalg.norm(residual) == pytest.approx(norm, abs=1e-12)
    if m >= n:
        numpy.testing.assert_allclose(x.tolist(), expected, atol=1e-12)
    grad = a.T @ residual
    assert grad.min() > -1e-11
    numpy.testing.assert_allclose(grad * x.tolist(), 0, atol=1e-11)


@pytest.mark.parametrize("scale", [1e-250, 1.0, 1e250])
def test_nnls_dependent(scale):
    a = numpy.array(
        [[1.0, 2.0, 3.0, 1.0], [2.0, 4.0, 6.0, -1.0], [3.0, 6.0, 9.0, 0.0]]
    )
    b = numpy.array([1.0, 2.0, 5.0])
    x, norm = optimize.nnls((a * scale).tolist(), (b * scale).tolist())
    _, expected = reference.nnls(a, b)
    assert norm / scale == pytest.approx(expected)
    assert numpy.linalg.norm(a @ x.tolist() - b) == pytest.approx(expected)


def test_nnls_zeros():
    x, norm = optimize.nnls([[0, 1], [0, 2]], [-1, -2])
    assert x.tolist() == [0, 0]
    assert norm == pytest.approx(math.sqrt(5))
    assert optimize.nnls(np.zeros((3, 0)), [1, 2, 2])[1] == 3


def test_nnls_errors():
    for a, b in [
        ([1], [1]),
        ([[1]], [1, 2]),
        ([[math.inf]], [0]),
        ([[0]], [math.nan]),
    ]:
        with pytest.raises(ValueError):
            optimize.nnls(a, b)
    with pytest.raises(RuntimeError, match="iterations"):
        optimize.nnls([[1, 0], [0, 1]], [1, 1], maxiter=2)


@pytest.mark.parametrize("method", ["trf", "bvls"])
@pytest.mark.parametrize("m,n", [(3, 6), (10, 10), (30, 8), (80, 20)])
@pytest.mark.parametrize(
    "bounds",
    [(0, math.inf), (-0.2, 0.3), (-math.inf, -0.25), (-math.inf, math.inf)],
)
def test_bounded_linear(m, n, method, bounds):
    rng = numpy.random.default_rng(m + n)
    a = rng.normal(size=(m, n))
    b = rng.normal(size=m)
    result = optimize.lsq_linear(a.tolist(), b.tolist(), bounds, method)
    expected = reference.lsq_linear(a, b, bounds, method)
    assert result.success
    assert min(result.x.tolist()) >= bounds[0]
    assert max(result.x.tolist()) <= bounds[1]
    assert result.cost == pytest.approx(expected.cost, rel=1e-8, abs=1e-9)
    numpy.testing.assert_allclose(
        result.fun.tolist(), a @ result.x.tolist() - b, atol=1e-12
    )
    if m >= n:
        numpy.testing.assert_allclose(result.x.tolist(), expected.x, atol=2e-5)
    assert result.unbounded_sol[2] == expected.unbounded_sol[2]
    for index in (0, 1, 3):
        numpy.testing.assert_allclose(
            result.unbounded_sol[index].tolist(),
            expected.unbounded_sol[index],
            atol=1e-11,
        )
    assert result.nit >= 0
    assert result.optimality < 1e-6


@pytest.mark.parametrize("method", ["trf", "bvls"])
def test_mixed_bounds_linear(method):
    rng = numpy.random.default_rng(515)
    for _ in range(10):
        a = rng.normal(size=(40, 6))
        a[:, 1] = a[:, 2]
        b = rng.normal(size=40)
        bounds = ([-1, 0, 1, -1, -math.inf, -0.5], [1, 1, 2, math.inf, 0, 0.5])
        fit = optimize.lsq_linear(a.tolist(), b.tolist(), bounds, method)
        expected = reference.lsq_linear(a, b, bounds, method)
        assert fit.success
        assert fit.cost == pytest.approx(expected.cost, rel=1e-9)


def test_dependent_free_columns():
    rng = numpy.random.default_rng(0)
    a = rng.normal(size=(5, 3))
    a[:, 1] = a[:, 0] * 3
    b = rng.normal(size=5)
    bounds = ([-math.inf, -math.inf, 1], math.inf)
    fit = optimize.lsq_linear(a.tolist(), b.tolist(), bounds, method="bvls")
    expected = reference.lsq_linear(a, b, bounds, method="bvls")
    assert fit.success
    assert fit.optimality < 1e-12
    assert fit.cost == pytest.approx(expected.cost, rel=1e-12)


def test_projected_step_across_scales():
    # The last coefficient hits its bound long before the first has
    # traveled far enough to offset the third column.
    a = [[0.003, 5, -3000], [-0.003, 3, 4000], [0, -4, 4000], [0, -4, -4000]]
    b = [0.84, 0.86, 0.48, -0.45]
    bounds = ([0.0, 0.0, 1.0], math.inf)
    fit = optimize.lsq_linear(a, b, bounds)
    expected = reference.lsq_linear(a, b, bounds, method="bvls")
    assert fit.success
    assert fit.cost == pytest.approx(expected.cost, rel=1e-10)
    numpy.testing.assert_allclose(
        fit.x.tolist(), expected.x, rtol=1e-5, atol=1e-6
    )


def test_lsq_linear_limits():
    result = optimize.lsq_linear([[1.0]], [2.0], (0, 1), max_iter=1)
    assert result.status == 0
    assert not result.success and result.nit == 1
    for kwargs in (
        {"bounds": (0, 0)},
        {"method": "unknown"},
        {"max_iter": 0},
        {"tol": -1},
    ):
        with pytest.raises(ValueError):
            optimize.lsq_linear([[1.0]], [1.0], **kwargs)
    with pytest.raises(NotImplementedError):
        optimize.lsq_linear([[1.0]], [1.0], lsq_solver="lsmr")
