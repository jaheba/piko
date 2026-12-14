"""Check convergence, results and evaluation costs against SciPy."""

import math

import pytest
from piko.science import optimize
from scipy import optimize as reference


@pytest.mark.parametrize("name", ["bisect", "brentq"])
@pytest.mark.parametrize(
    "f,a,b",
    [
        (lambda x: x * x - 2, 0, 2),
        (lambda x: math.exp(x) - 2, -10, 5),
        (lambda x: math.cos(x) - x, 0, 1),
        (lambda x: x - 3, 1, 6),
        (lambda x: x * x - 2, 2, 0),
    ],
)
def test_bracketed(name, f, a, b):
    actual, info = getattr(optimize, name)(f, a, b, full_output=True)
    root, oracle = getattr(reference, name)(f, a, b, full_output=True)
    assert info.converged
    assert info.root == actual
    assert actual == pytest.approx(root, abs=3e-12)
    assert info.function_calls == oracle.function_calls
    assert info.iterations == oracle.iterations
    assert info.method == oracle.method
    assert optimize.root_scalar(f, bracket=(a, b), method=name).root == actual


@pytest.mark.parametrize("name", ["bisect", "brentq"])
def test_failed_bracket(name):
    solve = getattr(optimize, name)
    with pytest.raises(ValueError):
        solve(math.cos, 0, 1)
    with pytest.raises(ValueError):
        solve(lambda x: math.nan, 0, 1)
    with pytest.raises(RuntimeError):
        solve(math.cos, 0, 3, maxiter=1)
    _, info = solve(math.cos, 0, 3, maxiter=1, disp=False, full_output=True)
    assert not info.converged
    assert info.function_calls == 3
    assert info.flag == "convergence error"
    assert solve(lambda x: x, 0, 3) == 0


@pytest.mark.parametrize("method", ["newton", "halley", "secant"])
def test_newton(method):
    def f(x, k):
        return x * x - k

    def first(x, k):
        return 2 * x

    def second(x, k):
        return 2

    kwargs = {"x0": 1.0, "args": (2,), "method": method}
    if method != "secant":
        kwargs["fprime"] = first
    if method == "halley":
        kwargs["fprime2"] = second
    result = optimize.root_scalar(f, **kwargs)
    expected = reference.root_scalar(f, **kwargs)
    assert result.root == pytest.approx(expected.root, abs=1e-14)
    assert result.function_calls == expected.function_calls
    assert result.iterations == expected.iterations
    assert result.method == expected.method


@pytest.mark.parametrize(
    "fun", [lambda x: (x - 2) ** 2, math.exp, math.cos, lambda x: abs(x + 1.5)]
)
@pytest.mark.parametrize("maxiter", [5, 100])
def test_minimize(fun, maxiter):
    options = {
        "bounds": (-2, 4),
        "method": "bounded",
        "options": {"maxiter": maxiter},
    }
    result = optimize.minimize_scalar(fun, **options)
    expected = reference.minimize_scalar(fun, **options)
    assert result.success == expected.success
    assert result.nfev == expected.nfev
    assert result.x == pytest.approx(expected.x, abs=1e-6)
    assert result.fun == pytest.approx(expected.fun, abs=1e-6)
    assert result.status == expected.status


@pytest.mark.parametrize(
    "kwargs",
    (
        {"x0": 1},
        {"x0": 1, "x1": 2},
        {"x0": 1, "fprime": True},
        {"x0": 1, "fprime2": True},
    ),
)
def test_defaults_and_combined_derivatives(kwargs):
    def objective(x):
        if kwargs.get("fprime") or kwargs.get("fprime2"):
            return x * x - 2, 2 * x, 2
        return x * x - 2

    a = optimize.root_scalar(objective, **kwargs)
    b = reference.root_scalar(objective, **kwargs)
    assert a.method == b.method
    assert a.function_calls == b.function_calls
    assert a.root == pytest.approx(b.root, abs=1e-14)
    assert a.converged


@pytest.mark.parametrize("factor", [1.0, 1e-200, 1e200])
def test_ridder(factor):
    def f(x):
        return (x * x - 2) * factor

    for a, b in [(0, 2), (2, 0), (-2, 0)]:
        result = optimize.root_scalar(f, method="ridder", bracket=(a, b))
        assert result.converged
        assert result.root == pytest.approx(
            math.copysign(math.sqrt(2), a + b), abs=3e-12
        )
        assert result.function_calls <= 20


def test_nonconvergence():
    with pytest.warns(RuntimeWarning):
        root, info = optimize.newton(
            lambda x: 1, 1, fprime=lambda x: 0, full_output=True, disp=False
        )
    assert root == 1 and not info.converged
    with pytest.warns(RuntimeWarning):
        result = optimize.root_scalar(lambda x: 1, x0=1, x1=2)
    assert not result.converged
    assert result.root == 1.5
    info = optimize.root_scalar(lambda x: math.nan, bracket=(0, 1))
    assert not info.converged and info.function_calls == 1
    assert math.isnan(info.iterations)
    with pytest.raises(ValueError):
        optimize.newton(math.sin, 1, x1=1)
    with pytest.raises(ValueError):
        optimize.brentq(math.sin, -1, 1, xtol=0)


@pytest.mark.parametrize("method", ["golden", "brent"])
@pytest.mark.parametrize("bracket", [None, (-2, 1), (-1, 2, 7), (7, 2, -1)])
def test_minimum(method, bracket):
    calls = []

    def objective(x, center):
        calls.append(x)
        return (x - center) ** 2

    kwargs = {"args": (2.5,), "bracket": bracket, "method": method}
    actual = optimize.minimize_scalar(objective, **kwargs)
    assert actual.nfev == len(calls)
    expected = reference.minimize_scalar(objective, **kwargs)
    assert actual.success
    assert actual.x == pytest.approx(expected.x, abs=1e-7)
    assert actual.fun == pytest.approx(expected.fun, abs=1e-14)
    direct = getattr(optimize, method)(
        objective, args=(2.5,), brack=bracket, full_output=True
    )
    assert direct[0] == actual.x
    assert direct[-1] == actual.nfev


def test_bracket_and_result_fields():
    def objective(x):
        return (x - 500) ** 2

    a, b, c, fa, fb, fc, calls = optimize.bracket(objective)
    assert a < b < c and fa > fb < fc
    assert calls < 10
    result = optimize.minimize_scalar(lambda x: 1.0)
    assert not result.success and result.nfev == 3
    assert result.x == 0 and result.fun == 1.0
    result.note = "flat"
    assert result["note"] == "flat"
    del result.note
    with pytest.raises(AttributeError):
        _ = result.note
    with pytest.raises(AttributeError):
        del result.note
    x, _, status, calls = optimize.fminbound(
        objective, 0, 1000, full_output=True
    )
    assert status == 0 and x == pytest.approx(500)
    with pytest.raises(ValueError):
        optimize.minimize_scalar(objective, bracket=(0, 1, 2))
    with pytest.raises(ValueError):
        optimize.minimize_scalar(objective, bounds=(2, 1))


@pytest.mark.parametrize(
    "lo,hi,center",
    [
        (8e307, 1.5e308, 1.1),
        (1.2e308, 1.2e308, 1.2),
        (-1.6e308, 1.6e308, 0.4),
        (-1.7e308, 1.7e308, -1.3),
    ],
)
def test_extreme_bounds(lo, hi, center):
    calls = []

    def objective(x):
        assert lo <= x <= hi
        calls.append(x)
        return (x / 1e308 - center) ** 2

    result = optimize.minimize_scalar(objective, bounds=(lo, hi))
    assert result.success
    assert result.x / 1e308 == pytest.approx(center, rel=1e-7)
    assert result.nfev == len(calls)
    if lo == hi:
        assert result.nfev == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bracket": (2,)},
        {"bracket": (0, 2, 1)},
        {"bounds": (0, math.inf)},
        {"method": "bounded"},
        {"method": "newton"},
        {"tol": -1},
        {"options": {"maxiter": 0}},
        {"bounds": (0, 2), "bracket": (1, 2)},
    ],
)
def test_invalid_scalar_options(kwargs):
    with pytest.raises(ValueError):
        optimize.minimize_scalar(lambda x: x * x, **kwargs)


def test_scalar_diagnostics():
    with pytest.raises(ValueError):
        optimize.bracket(math.sin, grow_limit=1)
    with pytest.raises(NotImplementedError):
        optimize.minimize_scalar(math.sin, options={"disp": True})
    with pytest.raises(NotImplementedError):
        optimize.fminbound(math.sin, 0, 1, disp=3)
    with pytest.warns(RuntimeWarning):
        _, fun, code, calls = optimize.fminbound(
            lambda x: math.nan, -1, 1, full_output=True
        )
    assert code == 2 and calls > 1 and math.isnan(fun)
    result = optimize.minimize_scalar(lambda x: math.nan)
    assert not result.success and math.isnan(result.x)
    assert optimize.brent(lambda x: (x + 3) ** 2) == pytest.approx(-3)
    assert optimize.golden(
        lambda x, a: (x - a) ** 2, args=1.5
    ) == pytest.approx(1.5)
    assert optimize.fminbound(lambda x: (x + 3) ** 2, -4, 4) == pytest.approx(
        -3
    )
    result = optimize.minimize_scalar(
        lambda x: (x - 0.1) ** 2, method="golden", bracket=(-10, 0, 1)
    )
    assert result.success and result.x == pytest.approx(0.1)
