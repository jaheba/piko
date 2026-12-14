"""Function evaluation, gradient reuse and finite-difference diagnostics."""

import math
import sys

from piko.science._axis import floats, real_array
from piko.science.optimize._differences import differences, parameters, vector

_DEFAULT_STEP = math.sqrt(sys.float_info.epsilon)


def point(x):
    return floats(x.copy(), (len(x),))


def _gradient(values, n):
    gradient = vector(values, "gradient")
    if len(gradient) != n:
        raise ValueError("Gradient length must match the number of variables")
    return gradient


class Objective:
    """Count evaluations and retain a gradient supplied with a function value."""

    def __init__(self, fun, args, jac, low, high, eps=None, relative=None):
        self.fun = fun
        self.args = args
        self.jac = jac
        self.low = low
        self.high = high
        self.nfev = self.njev = 0
        self.absolute = self.relative = None
        if not callable(jac) and jac is not True:
            if jac is None or jac is False:
                self.absolute = parameters(
                    eps if eps is not None else _DEFAULT_STEP,
                    len(low),
                    "step",
                )
            elif jac not in ("2-point", "3-point"):
                raise ValueError(
                    "Expected a callable or a real finite-difference method"
                )
            elif relative is not None:
                self.relative = parameters(relative, len(low), "relative step")

    def value(self, x):
        self.nfev += 1
        value = self.fun(point(x), *self.args)
        if self.jac is True:
            value, derivative = value
            self.njev += 1
            self.last_gradient = _gradient(derivative, len(x))
        if not isinstance(value, (int, float)):
            value = real_array(value)
            if value.size != 1:
                raise ValueError("The objective function must return a scalar")
            value = value.item()
        return float(value)

    def gradient(self, x, value):
        if self.jac is True:
            return self.last_gradient
        self.njev += 1
        if callable(self.jac):
            return _gradient(self.jac(point(x), *self.args), len(x))
        cols = differences(
            lambda trial: [self.value(trial)],
            x,
            [value],
            self.jac,
            self.relative,
            self.low,
            self.high,
            absolute=self.absolute,
        )
        return [col[0] for col in cols]


def approx_fprime(xk, f, epsilon=_DEFAULT_STEP, *args):
    """Estimate a real scalar gradient or vector Jacobian by forward differences."""
    x = vector(xk, "xk")
    n = len(x)
    steps = parameters(epsilon, n, "step")

    def evaluate(trial):
        return vector(f(point(trial), *args), "function value")

    values = evaluate(x)
    cols = differences(
        evaluate,
        x,
        values,
        "2-point",
        None,
        [-math.inf] * n,
        [math.inf] * n,
        absolute=steps,
    )
    m = len(values)
    if m == 1:
        return floats([col[0] for col in cols], (n,))
    return floats([v for col in cols for v in col], (n, m)).T


def check_grad(
    func,
    grad,
    x0,
    *args,
    epsilon=_DEFAULT_STEP,
    direction="all",
    rng=None,
    seed=None,
):
    """Return the norm of the discrepancy from a forward-difference derivative."""
    if direction != "all" or rng is not None or seed is not None:
        raise NotImplementedError(
            "Only checks along all coordinate directions are supported"
        )
    x = vector(x0, "x0")
    actual = real_array(grad(point(x), *args))
    expected = approx_fprime(x, func, epsilon, *args)
    if actual.shape != expected.shape:
        raise ValueError("Gradient shape must match the numerical derivative")
    return math.dist(tuple(actual._flat()), tuple(expected._flat()))
