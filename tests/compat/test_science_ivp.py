"""Adaptive Runge-Kutta stepping, dense interpolation and event handling."""

import math

import numpy
import pytest
from piko.science import integrate
from scipy import integrate as reference

from piko import np


def check(actual, expected, tol=2e-10):
    assert isinstance(actual, np.ndarray)
    assert actual.shape == expected.shape
    assert str(actual.dtype) == str(expected.dtype)
    if actual.size:
        numpy.testing.assert_allclose(
            actual.tolist(), expected, rtol=tol, atol=tol
        )


def oscillation(t, y, freq):
    return [freq * y[1], -freq * y[0]]


@pytest.mark.parametrize("method", ["RK23", "RK45"])
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("first", [None, 0.5])
def test_solution(method, direction, first):
    grid = numpy.linspace(0.0, 3 * direction, 17)
    args = (oscillation, (0.0, 3 * direction), [0.0, 1.0])
    options = {
        "args": (1.25,),
        "t_eval": grid,
        "rtol": 1e-6,
        "atol": [1e-8, 1e-8],
        "dense_output": True,
        "method": method,
        "first_step": first,
        "max_step": 0.3,
    }
    actual = integrate.solve_ivp(*args, **options)
    expected = reference.solve_ivp(*args, **options)
    assert actual.success and actual.status == 0
    assert actual.nfev == expected.nfev
    assert actual.njev == actual.nlu == 0
    assert actual.t_events is actual.y_events is None
    check(actual.t, expected.t)
    check(actual.y, expected.y)
    query = grid[::-1] + 0.01
    check(actual.sol(query), expected.sol(query))
    check(actual.sol(0.75 * direction), expected.sol(0.75 * direction))
    assert actual.sol.t_min == min(grid)
    assert actual.sol.t_max == max(grid)
    assert actual.sol.n_segments == expected.sol.n_segments
    assert actual.sol([]).shape == (2, 0)


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("method", ["RK23", "RK45"])
def test_complex(vectorized, method):
    calls = []

    def f(t, y):
        assert y.shape == ((1, 1) if vectorized else (1,))
        calls.append(t)
        return 1j * y

    times = numpy.linspace(0.0, 2 * math.pi, 19)
    result = integrate.solve_ivp(
        f,
        (0, 2 * math.pi),
        [1 + 0j],
        method=method,
        vectorized=vectorized,
        t_eval=times,
        rtol=1e-7,
        atol=1e-9,
    )
    assert len(calls) == result.nfev
    check(result.y, numpy.exp(1j * times)[None, :], tol=2e-6)


@pytest.mark.parametrize("direction", [1, -1])
def test_events(direction):
    def maximum(t, y, freq):
        return y[1]

    def zero(t, y, freq):
        return y[0]

    def missed(t, y, freq):
        return y[0] - 2

    maximum.direction = -1
    maximum.terminal = 2
    zero.direction = direction
    opts = {
        "args": (1.0,),
        "events": [maximum, zero, missed],
        "rtol": 1e-8,
        "dense_output": True,
        "max_step": 0.25,
    }
    args = (oscillation, (0, 20 * direction), [0.0, 1.0])
    actual = integrate.solve_ivp(*args, **opts)
    expected = reference.solve_ivp(*args, **opts)
    assert actual.success and actual.status == 1
    assert actual.message == expected.message
    assert actual.t[-1] == pytest.approx(expected.t[-1], abs=1e-10)
    for name in ("t_events", "y_events"):
        for values, target in zip(actual[name], expected[name], strict=True):
            check(values, target)
    check(actual.sol(actual.t[-1]), expected.sol(expected.t[-1]))
    assert len(actual.t_events[0]) == 2


@pytest.mark.parametrize("direction", [1, -1])
def test_multiple_roots_in_one_step(direction):
    def early(t, y):
        return t - 0.25

    def middle(t, y):
        return t - 0.5

    def late(t, y):
        return t - 0.75

    middle.terminal = True
    interval = (0, 1) if direction > 0 else (1, 0)
    args = (lambda t, y: [1.0], interval, [0.0])
    opts = {
        "events": [late, early, middle],
        "first_step": 1.0,
        "dense_output": True,
    }
    actual = integrate.solve_ivp(*args, **opts)
    expected = reference.solve_ivp(*args, **opts)
    check(actual.t, expected.t)
    check(actual.y, expected.y)
    for values, target in zip(actual.t_events, expected.t_events, strict=True):
        check(values, target)


@pytest.mark.parametrize("name", ["RK23", "RK45"])
def test_stepper(name):
    args = (lambda t, y: -y, 0.0, [1.0], 1.5)
    solver = getattr(integrate, name)(*args)
    expected = getattr(reference, name)(*args)
    assert solver.step_size is None
    with pytest.raises(RuntimeError):
        solver.dense_output()
    assert solver.step() is None
    expected.step()
    first = solver.dense_output()
    target = expected.dense_output()
    while solver.status == "running":
        solver.step()
        expected.step()
        assert solver.step_size == pytest.approx(expected.step_size)
        check(solver.y, expected.y)
        assert solver.nfev == expected.nfev
    check(first([0.0, 0.01]), target([0.0, 0.01]))
    with pytest.raises(RuntimeError):
        solver.step()


def test_no_samples():
    def event(t, y):
        return t - 0.25

    event.terminal = True
    sol = integrate.solve_ivp(
        lambda t, y: y, (0.0, 1.0), [1.0], events=event, t_eval=[0.5, 1.0]
    )
    assert sol.t == sol.y == []
    constant = integrate.solve_ivp(
        lambda t, y: y, (2.0, 2.0), [1.0, 2.0], dense_output=True
    )
    assert constant.sol(2.0).tolist() == [1.0, 2.0]
    assert constant.y.tolist() == [[1.0, 1.0], [2.0, 2.0]]


def test_failure_at_singularity():
    result = integrate.solve_ivp(
        lambda t, y: y * y, (0.0, 2.0), [1.0], rtol=1e-7
    )
    assert result.status == -1 and not result.success
    assert result.t[-1] == pytest.approx(1.0, abs=1e-5)
    assert "step size" in result.message


@pytest.mark.parametrize(
    "options",
    [
        {"method": "BDF"},
        {"max_step": 0},
        {"first_step": -1},
        {"first_step": 3},
        {"t_eval": [1.0, 0.0]},
        {"t_eval": [-0.1, 0.5]},
        {"t_eval": [[0.5]]},
        {"atol": [1.0, 2.0]},
        {"rtol": -1.0},
    ],
)
def test_options(options):
    with pytest.raises(ValueError):
        integrate.solve_ivp(lambda t, y: y, (0.0, 1.0), [1.0], **options)


def test_invalid_input():
    with pytest.raises(ValueError):
        integrate.solve_ivp(lambda t, y: y, (0.0, 1.0), [math.nan])
    with pytest.raises(ValueError):
        integrate.solve_ivp(lambda t, y: [1j], (0.0, 1.0), [0.0])
    with pytest.raises(ValueError):
        integrate.solve_ivp(lambda t, y: [1.0, 2.0], (0.0, 1.0), [1.0])
    with pytest.raises(TypeError):
        integrate.solve_ivp(lambda t, y: y, (0.0, 1.0), [1.0], unknown=True)
