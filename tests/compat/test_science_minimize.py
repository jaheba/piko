"""Multivariable minimization with analytic and numerical gradients."""

import math

import numpy
import pytest
from piko.science import optimize
from scipy import optimize as reference

from piko import np


@pytest.mark.parametrize("start", [0.0, 1.0, -1.0])
def test_three_point_single_neighbor(start):
    end = math.nextafter(start, math.inf)
    result = optimize.minimize(
        lambda x: x[0] - start, [start], bounds=[(start, end)], jac="3-point"
    )
    assert result.jac.tolist() == [1.0]
    assert result.nfev == 2


@pytest.mark.parametrize("method", ["BFGS", "CG"])
@pytest.mark.parametrize("jac", [None, True, "2-point", "3-point", "analytic"])
def test_rosenbrock(method, jac):
    calls = []

    def evaluate(x):
        calls.append(x)
        if jac is True:
            return optimize.rosen(x), optimize.rosen_der(x)
        return optimize.rosen(x)

    initial = [-1.2, 1.0]
    result = optimize.minimize(
        evaluate,
        initial,
        method=method,
        jac=optimize.rosen_der if jac == "analytic" else jac,
        options={"return_all": True},
    )
    expected = reference.minimize(
        reference.rosen, initial, method=method, jac=reference.rosen_der
    )
    assert result.success, result.message
    assert result.nfev == len(calls)
    assert (
        result.njev == result.nfev
        if jac is True
        else result.njev <= result.nfev
    )
    assert result.fun < 1e-8
    assert len(result.allvecs) == result.nit + 1
    assert result.allvecs[0].tolist() == initial
    assert result.allvecs[-1].tolist() == result.x.tolist()
    numpy.testing.assert_allclose(result.x.tolist(), expected.x, atol=5e-5)
    assert max(map(abs, result.jac.tolist())) < 1e-5
    if method == "BFGS":
        inv = numpy.array(result.hess_inv.tolist())
        numpy.testing.assert_allclose(inv, inv.T)
        assert numpy.linalg.eigvalsh(inv).min() > 0


@pytest.mark.parametrize("method", ["CG", "BFGS", "Nelder-Mead"])
@pytest.mark.parametrize("dim", [1, 2, 4])
def test_shifted_quadratic(method, dim):
    def cost(x, target):
        return sum(
            (i + 1) * (v - t) ** 2
            for i, (v, t) in enumerate(zip(x.tolist(), target))
        )

    start = [2.0] * dim
    target = [float(i) - 1.0 for i in range(dim)]
    result = optimize.minimize(
        cost, start, args=(target,), method=method, tol=1e-6
    )
    assert result.success
    numpy.testing.assert_allclose(result.x.tolist(), target, atol=2e-6)


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_simplex(adaptive, bounded):
    start = [-1.2, 1.0, 2.0]
    opts = {
        "adaptive": adaptive,
        "maxiter": 2000,
        "xatol": 1e-8,
        "fatol": 1e-8,
    }
    kwargs = {"method": "Nelder-Mead", "options": opts}
    if bounded:
        kwargs["bounds"] = [(None, 0.5), (0, None), (0.5, 2)]
    actual = optimize.minimize(optimize.rosen, start, **kwargs)
    expected = reference.minimize(reference.rosen, start, **kwargs)
    assert actual.success
    assert actual.fun == pytest.approx(expected.fun, abs=1e-9)
    numpy.testing.assert_allclose(actual.x.tolist(), expected.x, atol=1e-6)
    vertices, values = actual.final_simplex
    assert vertices.shape == (4, 3)
    numpy.testing.assert_allclose(
        values.tolist(), [optimize.rosen(v) for v in vertices], atol=1e-13
    )


@pytest.mark.parametrize("method", ["CG", "BFGS", "Nelder-Mead"])
def test_callback(method):
    calls = []

    def stop(*, intermediate_result):
        assert intermediate_result.fun == optimize.rosen(intermediate_result.x)
        calls.append(intermediate_result.x)
        if len(calls) == 2:
            raise StopIteration

    result = optimize.minimize(
        optimize.rosen, [-1.0, 2.0], method=method, callback=stop
    )
    assert result.status == 99 and not result.success
    assert result.x.tolist() == calls[-1].tolist()
    assert len(calls) == 2

    def change(x):
        x[0] = 100

    result = optimize.minimize(
        optimize.rosen,
        [-1.0, 2.0],
        method=method,
        callback=change,
        options={"maxiter": 2},
    )
    assert not result.success
    assert result.x[0] != 100


def test_inverse_hessian():
    h = np.array([[0.5, 0.0], [0.0, 0.25]])
    result = optimize.minimize(
        lambda x: x[0] ** 2 + 2 * x[1] ** 2,
        [0.05, 0.05],
        jac=lambda x: [2 * x[0], 4 * x[1]],
        options={"hess_inv0": h},
    )
    assert result.nit == 1
    assert result.fun == 0.0
    assert h.tolist() == [[0.5, 0], [0, 0.25]]


def test_simplex_limit():
    initial = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    result = optimize.minimize(
        optimize.rosen,
        [0, 0],
        method="Nelder-Mead",
        options={"maxfev": 4, "initial_simplex": initial},
    )
    assert result.status == 1
    assert result.nfev == 4
    with pytest.warns(optimize.OptimizeWarning):
        result = optimize.minimize(
            optimize.rosen,
            [2.0, 1.0],
            method="Nelder-Mead",
            bounds=[(0, 1), (None, None)],
        )
    assert result.x.tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unknown"},
        {"options": {"bad": 1}},
        {"jac": "complex"},
        {"options": {"c2": 1.0}},
        {"options": {"hess_inv0": [[-1.0, 0.0], [0.0, 1.0]]}},
        {"method": "Nelder-Mead", "options": {"initial_simplex": [[1, 2]]}},
        {"method": "Nelder-Mead", "bounds": [(0, 1)]},
    ],
)
def test_errors(kwargs):
    with pytest.raises(ValueError):
        optimize.minimize(optimize.rosen, [1.0, 2.0], **kwargs)


def test_nonfinite():
    result = optimize.minimize(lambda x: math.nan, [1.0, 2.0])
    assert not result.success and result.status == 3
    with pytest.raises(ValueError):
        optimize.minimize(lambda x: x, [1.0, 2.0])


@pytest.mark.parametrize("jac", [None, "2-point", "3-point", "analytic"])
@pytest.mark.parametrize("memory", [2, 5, 10])
def test_box_fit(jac, memory):
    rng = numpy.random.default_rng(42)
    a = rng.normal(size=(25, 12))
    b = rng.normal(size=25)
    lo = rng.uniform(-0.2, 0.2, size=12)
    high = lo + rng.uniform(0.1, 0.5, size=12)

    def residual(x):
        values = x.tolist()
        assert numpy.all(lo <= values) and numpy.all(high >= values)
        return a @ values - b

    def objective(x):
        r = residual(x)
        return 0.5 * (r @ r)

    def gradient(x):
        return (a.T @ residual(x)).tolist()

    result = optimize.minimize(
        objective,
        [0.0] * 12,
        bounds=list(zip(lo, high)),
        jac=gradient if jac == "analytic" else jac,
        options={"maxcor": memory, "ftol": 1e-13, "gtol": 1e-7},
    )
    expected = reference.lsq_linear(a, b, (lo, high), method="bvls")
    assert result.success, result.message
    assert result.fun == pytest.approx(expected.cost, rel=1e-10)
    numpy.testing.assert_allclose(result.x.tolist(), expected.x, atol=2e-6)
    # A line-search restart can clear the history on the final step.
    inverse = result.hess_inv
    assert 0 <= inverse.n_corrs <= memory
    if not inverse.n_corrs:
        numpy.testing.assert_array_equal(
            inverse.todense().tolist(), numpy.eye(12)
        )


def test_lbfgsb_retains_curvature():
    result = optimize.minimize(
        lambda x: (x[0] ** 2, [2 * x[0]]),
        [3.0],
        jac=True,
        bounds=[(-5.0, 5.0)],
    )
    assert result.success
    assert result.hess_inv.n_corrs > 0
    assert result.hess_inv.matvec([1.0])[0] == pytest.approx(0.5)


def test_reduced_space_step_with_flat_directions():
    # More parameters than observations. Clipping a long step in a
    # low-curvature direction independently can destroy its decrease.
    rng = numpy.random.default_rng(410)
    for _ in range(10):
        a = numpy.round(rng.normal(size=(5, 14)))
        b = rng.normal(size=5)
        lo = rng.uniform(-1, 1, size=14)
        hi = lo + 10 ** rng.uniform(-2, 1, size=14)
        lo[rng.random(size=14) < 0.25] = -math.inf
        hi[rng.random(size=14) < 0.25] = math.inf

        def combined(x, matrix=a, target=b):
            r = matrix @ x.tolist() - target
            return 0.5 * (r @ r), (matrix.T @ r).tolist()

        result = optimize.minimize(
            combined,
            [0.0] * 14,
            jac=True,
            bounds=list(zip(lo, hi)),
            options={"ftol": 1e-13, "gtol": 1e-7},
        )
        expected = reference.lsq_linear(a, b, (lo, hi), method="bvls")
        assert result.fun == pytest.approx(expected.cost, rel=1e-8, abs=1e-9)
        assert result.nfev == result.njev


def test_inverse_product():
    steps = numpy.array([[1.0, 2.0, 3.0], [2.0, 3.0, 1.0]])
    changes = numpy.array([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]])
    actual = optimize.LbfgsInvHessProduct(steps.tolist(), changes.tolist())
    expected = reference.LbfgsInvHessProduct(steps, changes)
    assert actual.shape == expected.shape
    assert actual.n_corrs == 2
    assert actual.dtype == "float64"
    numpy.testing.assert_allclose(
        actual.todense().tolist(), expected.todense()
    )
    for data in ([1, 2, 3], [[1], [2], [3]], [[1, 2], [3, 4], [5, 6]]):
        numpy.testing.assert_allclose(
            (actual @ data).tolist(), expected @ numpy.asarray(data)
        )
    with pytest.raises(ValueError):
        actual.matvec([1, 2])


def test_fixed_bounds():
    def objective(x):
        assert x[1] == 2.0
        return (x[0] - 1.0) ** 2 + x[1] ** 2

    result = optimize.minimize(
        objective, [0.0, 0.0], bounds=[(None, None), (2.0, 2.0)]
    )
    assert result.success
    assert result.x.tolist() == pytest.approx([1.0, 2.0])
    fixed = optimize.minimize(
        objective, [0.0, 0.0], bounds=[(3.0, 3.0), (2.0, 2.0)]
    )
    assert fixed.success and fixed.nfev == 1 and fixed.fun == 8.0


def test_unbounded_limited_memory():
    result = optimize.minimize(
        optimize.rosen, [-1.2, 1.0], method="L-BFGS-B", jac=optimize.rosen_der
    )
    assert result.success and result.fun < 1e-9
    numpy.testing.assert_allclose(result.x.tolist(), [1.0, 1.0], atol=1e-5)
    limited = optimize.minimize(
        optimize.rosen, [-1.2, 1.0], method="L-BFGS-B", options={"maxfun": 3}
    )
    assert not limited.success and limited.status == 1
    with pytest.raises(ValueError):
        optimize.minimize(
            optimize.rosen,
            [0.0, 1.0],
            method="L-BFGS-B",
            options={"maxcor": 0},
        )


@pytest.mark.parametrize("method", ["BFGS", "CG", "L-BFGS-B"])
def test_stop_conditions(method):
    def stop(x):
        raise StopIteration

    for solver in (reference, optimize):
        kwargs = {
            "fun": solver.rosen,
            "x0": [-1.2, 1.0],
            "jac": solver.rosen_der,
            "method": method,
        }
        stopped = solver.minimize(**kwargs, callback=stop)
        assert not stopped.success and stopped.status == 99
        limited = solver.minimize(**kwargs, options={"maxiter": 1})
        assert not limited.success and limited.nit == 1 and limited.status == 1
    bad = optimize.minimize(
        lambda x: (math.nan, [math.nan]), [0.0], method=method, jac=True
    )
    assert not bad.success
    # Inconsistent derivatives prevent any positive step from decreasing f.
    stuck = optimize.minimize(
        lambda x: (x[0] ** 2, [-2 * x[0]]), [1.0], method=method, jac=True
    )
    assert not stuck.success and stuck.status == 2
    assert stuck.x.tolist() == [1.0]


@pytest.mark.parametrize("norm", [1, 2, -math.inf, math.inf])
def test_gradient_norm(norm):
    result = optimize.minimize(
        lambda x: (x[0] ** 2 + x[1] ** 2, 2 * x),
        [1.0, 2.0],
        jac=True,
        options={"norm": norm},
    )
    assert result.success and result.fun < 1.0e-22


@pytest.mark.parametrize(
    "options",
    [
        {"hess_inv0": [[1, 2], [3, 4]]},
        {"hess_inv0": [[1.0]]},
        {"hess_inv0": [[1, 0], [0, math.inf]]},
        {"norm": "bad"},
    ],
)
def test_invalid_bfgs_options(options):
    with pytest.raises(ValueError):
        optimize.minimize(
            optimize.rosen, [0.0, 0.0], jac=optimize.rosen_der, options=options
        )


def test_step_tolerance():
    result = optimize.minimize(
        optimize.rosen,
        [-1.2, 1.0],
        jac=optimize.rosen_der,
        options={"xrtol": 1.0},
    )
    assert result.success and result.nit == 1
