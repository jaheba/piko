"""Levenberg-Marquardt wrappers, pivoting and covariance."""

import math

import numpy as np
import pytest
from piko.science import optimize as opt
from scipy import optimize as ref


@pytest.mark.parametrize("analytic", [True, False])
@pytest.mark.parametrize("col", [True, False])
@pytest.mark.parametrize("diag", [None, [1.0, 1.0, 1.0], [0.5, 2.0, 4.0]])
def test_fit(analytic, col, diag):
    t = np.linspace(0, 5, 50)
    y = 2 * np.exp(-0.4 * t) + 0.25 + 0.01 * np.sin(10 * t)

    def f(x, t, y):
        a, b, c = x.tolist()
        return (a * np.exp(-b * t) + c - y).tolist()

    def jac(x, t, y):
        a, b, _ = x.tolist()
        z = np.exp(-b * t)
        cols = np.array([z, -a * t * z, np.ones_like(t)])
        return (cols if col else cols.T).tolist()

    args = {
        "args": (t, y),
        "Dfun": jac if analytic else None,
        "col_deriv": col,
        "diag": diag,
        "full_output": True,
    }
    x, cov, info, _, status = opt.leastsq(f, [1, 0.7, 0.5], **args)
    expected, c, diagnostics, _, _ = ref.leastsq(f, [1, 0.7, 0.5], **args)
    assert status in (1, 2, 3, 4)
    np.testing.assert_allclose(x.tolist(), expected, atol=2.0e-8)
    np.testing.assert_allclose(cov.tolist(), c, atol=2.0e-6, rtol=1.0e-5)
    np.testing.assert_allclose(
        info["fvec"].tolist(), diagnostics["fvec"], atol=2.0e-8
    )
    assert info["fjac"].shape == (3, 50)
    assert sorted(info["ipvt"].tolist()) == [0, 1, 2]
    assert ("njev" in info) == analytic


@pytest.mark.parametrize("kind", ["joint", "callable", "numeric"])
def test_root_lm(kind):
    calls = []

    def jac(x):
        return [[-20 * x[0], 10], [-1.0, 0.0]]

    def f(x):
        calls.append(x.tolist())
        values = [10 * (x[1] - x[0] ** 2), 1.0 - x[0]]
        return (values, jac(x)) if kind == "joint" else values

    result = opt.root(
        f,
        [-1.2, 1.0],
        method="lm",
        jac={"joint": True, "callable": jac, "numeric": None}[kind],
        tol=1.0e-10,
    )
    assert result.nfev == len(calls)
    assert result.success and result.method == "lm"
    np.testing.assert_allclose(result.x.tolist(), 1.0, atol=1.0e-10)
    np.testing.assert_allclose(
        result.cov_x.tolist(), [[1.0, 2.0], [2.0, 4.01]], rtol=1.0e-6
    )


def test_rank_deficient():
    def f(x):
        return [x[0] + x[1] - 1, 0.0, 0.0]

    x, cov, _, _, status = opt.leastsq(
        f,
        [0.0, 0.0],
        Dfun=lambda x: [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        full_output=True,
    )
    assert status in (1, 2, 3, 4) and cov is None
    assert sum(x.tolist()) == pytest.approx(1.0)


def test_limits():
    def f(x):
        return [x[0] ** 2 - 2.0]

    x, status = opt.leastsq(f, 1.0)
    assert status in (1, 2, 3, 4)
    assert x.item() == pytest.approx(math.sqrt(2.0))
    with pytest.warns(RuntimeWarning):
        x, status = opt.leastsq(f, 1.0, maxfev=1)
    assert status == 5 and x.item() == 1.0
    result = opt.root(f, 1.0, method="lm", options={"maxiter": 3})
    assert result.status == 5 and not result.success and result.nfev == 3
    with pytest.raises(ValueError):
        opt.leastsq(f, [1.0, 1.0])
