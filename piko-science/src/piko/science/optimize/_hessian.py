"""Hessian evaluations and matrix-free products for second-order solvers."""

import math

from piko.science._axis import real_array
from piko.science.linalg._matrix import rows
from piko.science.optimize._objective import _gradient, point


class Hessian:
    """Cache a dense Hessian only when the caller supplied one."""

    def __init__(self, problem, hess, hessp, method, eps):
        if not (callable(problem.jac) or problem.jac is True):
            raise ValueError(f"{method} requires a gradient")
        self.problem = problem
        if hess is not None and not callable(hess):
            raise ValueError("Expected a callable Hessian")
        if hessp is not None and not callable(hessp):
            raise ValueError("Expected a callable Hessian-vector product")
        if method in ("dogleg", "trust-exact") and hess is None:
            raise ValueError(f"{method} requires a dense Hessian")
        if method == "trust-ncg" and hess is None and hessp is None:
            raise ValueError("trust-ncg requires hess or hessp")
        self.hess = hess
        self.hessp = hessp
        self.eps = float(eps)
        if not self.eps > 0 or not math.isfinite(self.eps):
            raise ValueError("Expected a positive finite differencing step")
        self.calls = 0
        self.matrix = None

    def update(self, x, gradient):
        self.x = x
        self.gradient = gradient
        self.newton = None
        self.spectral = None
        if self.hess is not None:
            a = real_array(self.hess(point(x), *self.problem.args))
            self.calls += 1
            if a.shape != (len(x), len(x)):
                raise ValueError(
                    "Expected a square Hessian matching the number of variables"
                )
            if not all(map(math.isfinite, a._flat())):
                raise ValueError("Expected a finite Hessian")
            self.matrix = rows(a)

    def product(self, v):
        if self.matrix is not None:
            return [math.sumprod(row, v) for row in self.matrix]
        if self.hessp is not None:
            self.calls += 1
            values = self.hessp(point(self.x), point(v), *self.problem.args)
            return _gradient(values, len(v))
        # Scale the perturbation to avoid a vanishing displacement when
        # the CG vector becomes small close to the solution.
        step = self.eps * max(1.0, math.hypot(*self.x)) / math.hypot(*v)
        trial = [x + step * p for x, p in zip(self.x, v)]
        value = self.problem.value(trial) if self.problem.jac is True else None
        derivative = self.problem.gradient(trial, value)
        return [(a - b) / step for a, b in zip(derivative, self.gradient)]
