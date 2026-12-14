"""Line-search and trust-region minimization with curvature information."""

import math

import numpy as np
import pytest
from piko.science import optimize as opt
from scipy import optimize as ref

METHODS = ["Newton-CG", "dogleg", "trust-ncg", "trust-exact"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "start", [[-1.2, 1.0], [2.0, 2.0], [1.2, 0.7, 0.5], [1.0, 1.0]]
)
def test_valley(method, start):
    a = opt.minimize(
        opt.rosen,
        start,
        method=method,
        jac=opt.rosen_der,
        hess=opt.rosen_hess,
        tol=1.0e-8,
    )
    b = ref.minimize(
        ref.rosen,
        start,
        method=method,
        jac=ref.rosen_der,
        hess=ref.rosen_hess,
        tol=1.0e-8,
    )
    assert a.success and b.success
    np.testing.assert_allclose(a.x.tolist(), b.x, rtol=2.0e-6, atol=2.0e-7)
    assert a.fun < 1.0e-12
    np.testing.assert_allclose(
        a.jac.tolist(), ref.rosen_der(a.x.tolist()), atol=1.0e-12
    )


@pytest.mark.parametrize("method", METHODS)
def test_budget(method):
    result = opt.minimize(
        opt.rosen,
        [-1.2, 1.0],
        method=method,
        jac=opt.rosen_der,
        hess=opt.rosen_hess,
        options={"maxiter": 1},
    )
    assert result.nit == 1 and not result.success and result.status == 1
    if method != "trust-exact":
        b = ref.minimize(
            ref.rosen,
            [-1.2, 1.0],
            method=method,
            jac=ref.rosen_der,
            hess=ref.rosen_hess,
            options={"maxiter": 1},
        )
        np.testing.assert_allclose(result.x.tolist(), b.x, atol=1.0e-13)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("joint", [True, False])
def test_quadratic(method, joint):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(11, 11))
    a = a @ a.T + np.eye(11)
    b = rng.normal(size=11)
    calls = [0, 0, 0]

    def gradient(x, target):
        calls[1] += 1
        return (a @ x.tolist() - target).tolist()

    def f(x, target):
        calls[0] += 1
        x0 = np.asarray(x.tolist())
        value = float(0.5 * x0 @ a @ x0 - target @ x0)
        return (value, gradient(x, target)) if joint else value

    def hessian(x, target):
        calls[2] += 1
        return a.tolist()

    fit = opt.minimize(
        f,
        [1.0] * 11,
        args=(b,),
        method=method,
        jac=True if joint else gradient,
        hess=hessian,
        tol=1.0e-8,
        options={"return_all": True},
    )
    assert fit.success
    assert [fit.nfev, fit.njev, fit.nhev] == calls
    assert len(fit.allvecs) == fit.nit + 1
    np.testing.assert_allclose(
        fit.x.tolist(), np.linalg.solve(a, b), atol=1.0e-7
    )


@pytest.mark.parametrize("method", ["Newton-CG", "trust-ncg"])
def test_products(method):
    calls = []

    def product(x, p):
        calls.append(p.tolist())
        return opt.rosen_hess_prod(x, p)

    fit = opt.minimize(
        opt.rosen,
        [-1.2, 1.0],
        method=method,
        jac=opt.rosen_der,
        hessp=product,
        tol=1.0e-9,
    )
    assert fit.success and fit.nhev == len(calls)
    assert fit.fun < 1.0e-12
    assert "hess" not in fit


@pytest.mark.parametrize("joint", [False, True])
def test_gradient_differences(joint):
    def f(x):
        return (opt.rosen(x), opt.rosen_der(x)) if joint else opt.rosen(x)

    fit = opt.minimize(
        f,
        [-1.2, 1.0],
        method="Newton-CG",
        jac=True if joint else opt.rosen_der,
        tol=1.0e-8,
    )
    assert fit.success and fit.fun < 1.0e-10
    assert fit.nhev == 0


def test_indefinite():
    def f(x):
        return (x[0] ** 2 - 1) ** 2 + (x[1] - 1) ** 2

    def g(x):
        return [4 * x[0] * (x[0] ** 2 - 1), 2 * (x[1] - 1)]

    def h(x):
        return [[12 * x[0] ** 2 - 4, 0], [0, 2]]

    for method in METHODS:
        x0 = [0.0, 0.0] if method == "trust-exact" else [0.2, 0.9]
        fit = opt.minimize(f, x0, method=method, jac=g, hess=h, tol=1.0e-9)
        if method == "dogleg":
            assert not fit.success and fit.status == 3
        else:
            assert fit.success and fit.fun < 1.0e-12
            assert math.isclose(abs(fit.x[0]), 1.0, abs_tol=1.0e-8)


@pytest.mark.parametrize("method", METHODS)
def test_validation(method):
    with pytest.raises(ValueError):
        opt.minimize(opt.rosen, [0, 0], method=method)
    with pytest.raises(ValueError):
        opt.minimize(
            opt.rosen,
            [0, 0],
            method=method,
            jac=opt.rosen_der,
            hess=lambda x: [1.0, 2.0],
        )
    if method != "Newton-CG":
        with pytest.raises(ValueError):
            opt.minimize(opt.rosen, [0, 0], method=method, jac=opt.rosen_der)

    def stop(x):
        raise StopIteration

    fit = opt.minimize(
        opt.rosen,
        [-1.2, 1.0],
        method=method,
        jac=opt.rosen_der,
        hess=opt.rosen_hess,
        callback=stop,
    )
    assert not fit.success and fit.status == 99
