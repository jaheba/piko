"""Nonlinear least squares with bounds, scaling and robust losses."""

import math

import numpy
import pytest
from piko.science import optimize
from scipy import optimize as reference

from piko import np


def rosenbrock(x):
    return [10 * (x[1] - x[0] ** 2), 1 - x[0]]


def jacobian(x):
    return [[-20 * x[0], 10], [-1, 0]]


@pytest.mark.parametrize("method", ["lm", "trf"])
@pytest.mark.parametrize("jac", ["2-point", "3-point", jacobian])
@pytest.mark.parametrize("scale", [None, "jac", [0.5, 2.0]])
def test_valley(method, jac, scale):
    start = np.array([-1.2, 1.0])
    result = optimize.least_squares(
        rosenbrock, start, jac=jac, method=method, x_scale=scale
    )
    assert start.tolist() == [-1.2, 1.0]
    assert result.success
    assert result.x.tolist() == pytest.approx([1.0, 1.0], abs=1e-8)
    assert result.cost < 1e-15
    assert result.jac.shape == (2, 2)
    assert result.grad.shape == (2,)
    assert result.fun.shape == (2,)
    assert result.active_mask.tolist() == [0, 0]
    assert result.nfev > 1
    assert isinstance(result, optimize.OptimizeResult)


@pytest.mark.parametrize("jac", ["2-point", "3-point", jacobian])
def test_bounds(jac):
    calls = []

    def f(x):
        assert -5.0 <= x[0] <= 0.5 and -5.0 <= x[1] <= 1.0
        calls.append(x.tolist())
        return rosenbrock(x)

    args = {"bounds": ([-5, -5], [0.5, 1.0]), "jac": jac}
    result = optimize.least_squares(f, [-1.2, 1.0], **args)
    expected = reference.least_squares(rosenbrock, [-1.2, 1.0], **args)
    assert result.success
    numpy.testing.assert_allclose(result.x.tolist(), expected.x, atol=2e-7)
    assert result.active_mask.tolist() == expected.active_mask.tolist()
    assert result.cost == pytest.approx(expected.cost)
    assert (
        result.nfev == len(calls)
        if callable(jac)
        else result.nfev < len(calls)
    )


@pytest.mark.parametrize(
    "loss", ["linear", "soft_l1", "huber", "cauchy", "arctan"]
)
@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_outlier_loss(loss, scale):
    def residual(x, *args, **kwargs):
        return [x[0] - v for v in [*args, kwargs["last"]]]

    options = {
        "loss": loss,
        "f_scale": scale,
        "args": (1.0, 2.0, 3.0),
        "kwargs": {"last": 20.0},
    }
    r = optimize.least_squares(residual, [1.0], **options)
    q = reference.least_squares(residual, [1.0], **options)
    assert r.success == q.success
    assert r.cost == pytest.approx(q.cost, rel=1e-8)
    numpy.testing.assert_allclose(r.x.tolist(), q.x, atol=2e-5)


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy"])
def test_large_robust_residual(loss):
    # The initial cost and gradient are finite, even though squaring
    # the residual would overflow. The exact minimizer is one step away.
    def fit(limit):
        return optimize.least_squares(
            lambda x: [1e200 * (x[0] - 1)],
            [0.0],
            jac=lambda x: [[1e200]],
            loss=loss,
            max_nfev=limit,
        )

    initial = fit(1)
    assert not initial.success
    assert initial.cost == pytest.approx(
        math.log(1e200) if loss == "cauchy" else 1e200
    )
    assert initial.grad[0] == pytest.approx(
        -1.0 if loss == "cauchy" else -1e200
    )
    result = fit(10)
    assert result.success and result.x[0] == 1
    assert result.cost == 0


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy", "arctan"])
def test_large_loss_scale_preserves_quadratic_limit(loss):
    result = optimize.least_squares(
        lambda x: [x[0] - 2], [0.0], loss=loss, f_scale=1e200, max_nfev=1
    )
    assert result.cost == 2 and result.grad[0] == pytest.approx(-2)


def test_linear_loss_overflow():
    fit = optimize.least_squares(lambda x: [1.5e154], [0.0])
    assert fit.cost == pytest.approx(1.125e308)
    unrepresentable = optimize.least_squares(lambda x: [1e200], [0.0])
    assert not unrepresentable.success


@pytest.mark.parametrize("width", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("sign", [-1, 1])
def test_three_point_spacing_near_bounds(width, sign):
    unit = math.ulp(1.0)
    lo, hi = sorted((sign * 1.0, sign * (1.0 + width * unit)))
    start = sign * (1.0 + unit)
    seen = []

    def residual(x):
        assert lo <= x[0] <= hi
        seen.append(x[0])
        delta = x[0] - start
        return [delta, delta + delta**2 / unit]

    result = optimize.least_squares(
        residual, [start], bounds=(lo, hi), jac="3-point", max_nfev=1
    )
    assert len(set(seen)) == 3
    numpy.testing.assert_allclose(
        result.jac.tolist(), [[1.0], [1.0]], atol=1e-14
    )


def test_under_and_overdetermined():
    for shape in ((3, 7), (7, 3), (4, 4)):
        rng = numpy.random.default_rng(42)
        a = rng.normal(size=shape)
        b = rng.normal(size=shape[0])

        def residual(x, a=a, b=b):
            return a @ numpy.asarray(x.tolist()) - b

        result = optimize.least_squares(
            residual, [0.0] * shape[1], jac=lambda x, a=a: a
        )
        expected = numpy.linalg.lstsq(a, b, rcond=None)[0]
        numpy.testing.assert_allclose(result.x.tolist(), expected, atol=1e-9)
        assert result.optimality < 1e-8


def test_variable_scales_with_active_bound():
    def residual(x):
        return [5 * x[0] + 1, x[1] - 3]

    r = optimize.least_squares(
        residual, [0.0, 1.0], bounds=(0.0, math.inf), x_scale="jac"
    )
    assert r.success
    assert r.x.tolist() == pytest.approx([0.0, 3.0], abs=1e-8)
    assert r.active_mask.tolist() == [-1, 0]


def test_robust_scale_update():
    # The first step moves several observations into the quadratic part
    # of the loss, dramatically increasing the effective Jacobian norms.
    a = numpy.array(
        [
            [0.99, -2.0, -0.76],
            [0.98, -0.63, -0.83],
            [1.31, 1.34, 0.52],
            [-0.46, -0.24, -0.80],
            [-0.99, -1.04, -0.62],
        ]
    )
    b = numpy.array([-1.03, -1.56, 0.22, 0.23, 1.70])

    def f(x):
        return a @ numpy.asarray(x.tolist()) - b

    options = {"jac": lambda x: a, "loss": "huber", "x_scale": "jac"}
    r = optimize.least_squares(f, [0.91, 0.18, 0.39], **options)
    q = reference.least_squares(f, [0.91, 0.18, 0.39], **options)
    assert r.cost == pytest.approx(q.cost, rel=1e-9)
    assert r.optimality < 1e-6


def test_callback_and_limit():
    seen = []

    def callback(x):
        seen.append(x.copy())
        x[0] = 100.0
        raise StopIteration

    r = optimize.least_squares(rosenbrock, [-1.2, 1.0], callback=callback)
    assert r.status == -2 and not r.success
    assert len(seen) == 1 and seen[0].tolist() == r.x.tolist()
    r = optimize.least_squares(rosenbrock, [-1.2, 1.0], max_nfev=1)
    assert r.status == 0 and not r.success
    assert r.nfev == 1 and r.njev == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unknown"},
        {"jac": "fake"},
        {"bounds": (0, 0)},
        {"bounds": (1, 2)},
        {"method": "lm", "bounds": (-1, 1)},
        {"method": "lm", "loss": "soft_l1"},
        {"max_nfev": 0},
        {"x_scale": 0},
        {"x_scale": "bad"},
        {"f_scale": 0},
        {"gtol": None, "xtol": None, "ftol": None},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        optimize.least_squares(rosenbrock, [0.0, 0.0], **kwargs)


def test_invalid_shapes():
    with pytest.raises(ValueError):
        optimize.least_squares(lambda x: [math.nan], [1.0])
    with pytest.raises(ValueError):
        optimize.least_squares(lambda x: [x[0]], [1.0, 2.0], method="lm")
    with pytest.raises(ValueError):
        optimize.least_squares(
            rosenbrock, [0.0, 0.0], jac=lambda x: [[1.0, 2.0]]
        )
    with pytest.raises(ValueError):
        optimize.least_squares(lambda x: [[x[0]]], [1.0])
    with pytest.raises(NotImplementedError):
        optimize.least_squares(rosenbrock, [0.0, 0.0], tr_solver="lsmr")


def line(x, m, b):
    return m * x + b


def line_derivative(x, m, b):
    return [[v, 1.0] for v in x]


@pytest.mark.parametrize("method", ["lm", "trf"])
@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("jac", [None, line_derivative])
@pytest.mark.parametrize(
    "kind", ["unweighted", "scalar", "diagonal", "covariance"]
)
def test_curve_uncertainty(method, absolute, jac, kind):
    x = numpy.linspace(-1.0, 2.0, 11)
    y = line(x, 1.3, -2.5) + numpy.random.default_rng(42).normal(size=len(x))
    sigma = {
        "unweighted": None,
        "scalar": 1.5,
        "diagonal": numpy.linspace(1.0, 2.0, len(x)),
        "covariance": numpy.eye(len(x)) * 2 + 0.125,
    }[kind]
    opts = {
        "sigma": sigma,
        "absolute_sigma": absolute,
        "jac": jac,
        "method": method,
        "full_output": True,
    }
    if kind == "scalar" and jac is not None:
        # A scalar standard deviation and the corresponding constant
        # vector have the same meaning for a model Jacobian.
        opts["sigma"] = numpy.full(len(x), sigma)
    expected = reference.curve_fit(line, x, y, **opts)
    opts["sigma"] = sigma
    fit, cov, info, _, status = optimize.curve_fit(line, x, y, **opts)
    assert status in (1, 2, 3, 4)
    numpy.testing.assert_allclose(
        fit.tolist(), expected[0], rtol=2e-6, atol=1e-7
    )
    numpy.testing.assert_allclose(
        cov.tolist(), expected[1], rtol=2e-6, atol=1e-7
    )
    assert info.keys() == expected[2].keys()
    numpy.testing.assert_allclose(
        info["fvec"].tolist(), expected[2]["fvec"], atol=2e-7
    )
    if method == "lm":
        assert info["fjac"].shape == (2, len(x))
        assert sorted(info["ipvt"].tolist()) == [0, 1]


def test_nonlinear_curve_fit():
    x = numpy.linspace(0, 4, 50)

    def model(t, a, b, c):
        return (
            a
            * (
                np.exp(-b * t)
                if isinstance(t, np.ndarray)
                else numpy.exp(-b * t)
            )
            + c
        )

    y = model(x, 2.5, 1.3, 0.5) + 0.1 * numpy.random.default_rng(42).normal(
        size=len(x)
    )
    for options in (
        {"p0": [1.0, 1.0, 1.0]},
        {"bounds": (0.0, [3.0, 1.0, 0.75])},
    ):
        p, cov = optimize.curve_fit(model, x, y, **options)
        expected, c = reference.curve_fit(model, x, y, **options)
        numpy.testing.assert_allclose(
            p.tolist(), expected, rtol=1e-5, atol=1e-7
        )
        numpy.testing.assert_allclose(cov.tolist(), c, rtol=2e-4, atol=1e-7)


def test_missing_observations():
    x = numpy.array([1.0, 2.0, numpy.nan, 4.0, 5.0, 6.0])
    y = numpy.array([3.0, 4.0, 5.0, numpy.nan, 9.0, 12.0])
    for sigma in (None, numpy.arange(1.0, 7.0), numpy.eye(len(x)) + 0.05):
        opts = {"sigma": sigma, "nan_policy": "omit"}
        fit, cov = optimize.curve_fit(line, x, y, **opts)
        expected, c = reference.curve_fit(line, x, y, **opts)
        numpy.testing.assert_allclose(fit.tolist(), expected, atol=1e-6)
        numpy.testing.assert_allclose(cov.tolist(), c, atol=1e-6)
    with pytest.raises(ValueError):
        optimize.curve_fit(line, x, y)
    with pytest.raises(ValueError):
        optimize.curve_fit(line, x, y, nan_policy="raise")


def test_curve_errors():
    args = line, [0.0, 1.0, 2.0], [2.0, 4.0, 6.0]
    for kwargs in (
        {"sigma": [1.0, 1.0]},
        {"sigma": [0.0, 1.0, 2.0]},
        {"sigma": numpy.zeros((3, 3))},
        {"p0": [1.0, 1.0], "bounds": (0.0, 0.5)},
    ):
        with pytest.raises(ValueError):
            optimize.curve_fit(*args, **kwargs)
    with pytest.raises(RuntimeError):
        optimize.curve_fit(*args, maxfev=1)
    with pytest.warns(optimize.OptimizeWarning):
        _, cov = optimize.curve_fit(line, [1.0, 2.0], [1.0, 2.0])
    assert math.isinf(cov[0, 0])
    with pytest.raises(TypeError):
        optimize.curve_fit(line, [1.0], [1.0])
