"""Square nonlinear systems and QR-based hybrid steps."""

import math

import numpy as np
import pytest
from piko.science import optimize as opt
from scipy import optimize as ref


def equations(x, a=4.0):
    return [x[0] * np.cos(x[1]) - a, x[1] * x[0] - x[1] - 5.0]


def derivative(x, a=4.0):
    return [[math.cos(x[1]), -x[0] * math.sin(x[1])], [x[1], x[0] - 1.0]]


@pytest.mark.parametrize("kind", ["diff", "analytic", "joint", "col"])
@pytest.mark.parametrize("scale", [None, [1.0, 1.0], [5.0, 0.3]])
def test_hybrid(kind, scale):
    calls = []

    def f(x, a):
        calls.append(x.tolist())
        return (
            (equations(x, a), derivative(x, a))
            if kind == "joint"
            else equations(x, a)
        )

    def jac(x, a):
        values = derivative(x, a)
        return np.array(values).T.tolist() if kind == "col" else values

    options = {"diag": scale, "col_deriv": kind == "col"}
    result = opt.root(
        f,
        [1.0, 1.0],
        args=(4.0,),
        jac={"diff": None, "joint": True}.get(kind, jac),
        tol=1.0e-10,
        options=options,
    )
    expected = ref.root(
        equations, [1.0, 1.0], args=(4.0,), tol=1.0e-10, options=options
    )
    assert result.nfev == len(calls)
    assert result.success and result.status == 1
    assert result.method == "hybr"
    np.testing.assert_allclose(result.x.tolist(), expected.x, atol=1.0e-10)
    np.testing.assert_allclose(result.fun.tolist(), [0, 0], atol=1.0e-10)
    q = np.asarray(result.fjac.tolist())
    np.testing.assert_allclose(q @ q.T, np.eye(2), atol=1.0e-13)


@pytest.mark.parametrize("n", [1, 2, 7, 30])
def test_banded(n):
    def residual(x):
        values = x.tolist()
        return [
            (3 - 2 * v) * v
            + 1
            - (values[i - 1] if i else 0)
            - (2 * values[i + 1] if i + 1 < n else 0)
            for i, v in enumerate(values)
        ]

    x = [-1.0] * n
    result = opt.root(residual, x, options={"band": (1, 1)})
    expected = ref.root(residual, x, options={"band": (1, 1)})
    assert result.success
    np.testing.assert_allclose(result.x.tolist(), expected.x, atol=1.0e-8)
    np.testing.assert_allclose(result.fun.tolist(), 0.0, atol=1.0e-7)
    if n == 30:
        assert result.nfev < 30


def test_fsolve():
    x, info, status, message = opt.fsolve(
        equations, [1.0, 1.0], fprime=derivative, full_output=True
    )
    assert status == 1 and message
    assert info["njev"] > 0
    assert set(info) == {"njev", "nfev", "fvec", "fjac", "r", "qtf"}
    np.testing.assert_allclose(
        x.tolist(), ref.fsolve(equations, [1.0, 1.0]), atol=1.0e-8
    )
    assert opt.fsolve(lambda x: x[0] * x[0] - 2, 1.0).item() == pytest.approx(
        math.sqrt(2)
    )


@pytest.mark.parametrize("kind", ["tanh", "exp"])
def test_saturation(kind):
    rng = np.random.default_rng(42)
    for _ in range(12):
        n = 5
        a = rng.normal(size=(n, n)) + 2 * np.eye(n)
        b = rng.normal(size=n)

        def f(x, a=a, b=b):
            v = x.tolist() - b
            return (
                a @ (np.tanh(v) if kind == "tanh" else np.expm1(v))
            ).tolist()

        root = opt.root(f, rng.normal(size=n).tolist())
        assert root.success
        np.testing.assert_allclose(root.x.tolist(), b, atol=2.0e-8)
        np.testing.assert_allclose(root.fun.tolist(), 0.0, atol=2.0e-8)


def test_large_displacement():
    root = opt.root(lambda x: x[0] - 1.0e8, [0.0], jac=lambda x: [[1.0]])
    assert root.success and root.x.item() == pytest.approx(1.0e8)


def test_validation():
    with pytest.warns(RuntimeWarning):
        opt.fsolve(lambda x: x[0] ** 2 + 1, [1.0])
    assert not opt.root(lambda x: [1.0], 0.0).success
    for options in (
        {"band": (-1, 1)},
        {"diag": [0.0]},
        {"factor": 0},
        {"xtol": -1},
    ):
        with pytest.raises(ValueError):
            opt.root(lambda x: x, 1.0, options=options)
    with pytest.raises(ValueError):
        opt.root(lambda x: [1.0, 2.0], 1.0)
    with pytest.raises(ValueError):
        opt.root(equations, [1.0, 1.0], jac=lambda x: [1.0, 1.0])
    with pytest.raises(NotImplementedError):
        opt.root(equations, [1.0, 1.0], callback=print)
    limited = opt.root(equations, [1.0, 1.0], options={"maxfev": 2})
    assert not limited.success and limited.status == 2 and limited.nfev == 2
