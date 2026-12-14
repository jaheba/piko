"""Adaptive explicit Runge-Kutta pairs and local continuous extensions."""

import cmath
import math
import sys
import warnings

from piko.np._array import _view
from piko.science._axis import numeric_array, real_array


def _state(values, dtype):
    return _view(list(values), (len(values),), dtype)


def _solution(values, n, dtype):
    return _view([x for row in values for x in row], (len(values), n), dtype).T


def _evaluate(t, n, dtype, at):
    points = real_array(t)
    if points.ndim == 0:
        return _state(at(float(points.item())), dtype)
    if points.ndim != 1:
        raise ValueError("Expected a time or vector of times")
    return _solution([at(float(v)) for v in points._flat()], n, dtype)


class _DenseStep:
    """One local interpolant, independent of subsequent solver steps."""

    def __init__(self, t0, t1, y0, y1, stages, quartic):
        self.t_old, self.t = t0, t1
        self.t_min, self.t_max = sorted((t0, t1))
        self._start, self._end = y0.tolist(), y1.tolist()
        self._dtype = y0.dtype
        h = t1 - t0
        self._coeffs = []
        if h:
            for a, b, slopes in zip(
                self._start, self._end, zip(*stages), strict=True
            ):
                # Cubic Hermite interpolation plus a quartic correction
                # that preserves both values and endpoint derivatives.
                d = b - a
                left, right = h * slopes[0], h * slopes[-1]
                extra = h * math.sumprod(quartic, slopes) if quartic else 0.0
                self._coeffs.append(
                    (
                        left,
                        3 * d - 2 * left - right,
                        left + right - 2 * d,
                        extra,
                    )
                )

    def at(self, t):
        if t == self.t_old or self.t == self.t_old:
            return self._start
        if t == self.t:
            return self._end
        x = (t - self.t_old) / (self.t - self.t_old)
        weight = (x * (1 - x)) ** 2
        return [
            v + x * (a + x * (b + x * c)) + weight * d
            for v, (a, b, c, d) in zip(self._start, self._coeffs)
        ]

    def __call__(self, t):
        """Interpolate at one time or a vector of times."""
        return _evaluate(t, len(self._start), self._dtype, self.at)


def _tolerance(value, n):
    values = real_array(value)
    if values.shape not in ((), (n,)):
        raise ValueError("Expected a scalar tolerance or one per variable")
    result = list(map(float, values._flat()))
    if any(v < 0 or not math.isfinite(v) for v in result):
        raise ValueError("Tolerances must be finite and nonnegative")
    return result if values.ndim else result * n


def _rms(values, scale):
    return math.hypot(
        *(abs(v) / s for v, s in zip(values, scale))
    ) / math.sqrt(len(scale))


class _RungeKutta:
    def __init__(
        self,
        fun,
        t0,
        y0,
        t_bound,
        max_step=math.inf,
        rtol=1e-3,
        atol=1e-6,
        vectorized=False,
        first_step=None,
        **extraneous,
    ):
        """Initialize an explicit adaptive solver at a finite state."""
        if extraneous:
            raise TypeError(
                f"Unknown solver option {next(iter(extraneous))!r}"
            )
        self.t, self.t_bound = float(t0), float(t_bound)
        if not math.isfinite(self.t) or not math.isfinite(self.t_bound):
            raise ValueError("Expected finite time bounds")
        self.t_old = self.y_old = None
        self.direction = 1 if self.t_bound >= self.t else -1
        self.max_step = float(max_step)
        if not self.max_step > 0:
            raise ValueError("max_step must be positive")
        span = abs(self.t_bound - self.t)
        if first_step is not None and not 0 < first_step <= span:
            raise ValueError(
                "first_step must be positive and within the interval"
            )
        y = numeric_array(y0)
        if y.ndim != 1 or not all(map(cmath.isfinite, y._flat())):
            raise ValueError("Expected a finite initial state vector")
        self._dtype = "complex128" if y.dtype.kind == "c" else "float64"
        self.y = y.astype(self._dtype)
        self.n = y.size
        self._atol = _tolerance(atol, self.n)
        self._rtol = _tolerance(rtol, self.n)
        floor = 100 * sys.float_info.epsilon
        if any(v < floor for v in self._rtol):
            warnings.warn(
                "rtol raised to the precision limit",
                RuntimeWarning,
                stacklevel=2,
            )
            self._rtol = [max(v, floor) for v in self._rtol]
        self.vectorized = vectorized
        self._fun = fun
        self.status = "running"
        self.nfev = self.njev = self.nlu = 0
        self._stages = []
        self.f = _state(self._call(self.t, self.y.tolist()), self._dtype)
        if first_step is None:
            self.h_abs = self._initial_step(span) if self.n and span else span
        else:
            self.h_abs = float(first_step)

    def _call(self, t, y):
        self.nfev += 1
        shape = (self.n, 1) if self.vectorized else (self.n,)
        value = self._fun(t, _view(list(y), shape, self._dtype))
        # A Python derivative often returns a flat list. Avoid nested
        # shape and dtype inference on every stage for that common case.
        cast = complex if self._dtype == "complex128" else float
        if (
            not self.vectorized
            and isinstance(value, (list, tuple))
            and len(value) == self.n
        ):
            types = (float, int, complex) if cast is complex else (float, int)
            if all(isinstance(v, types) for v in value):
                return list(map(cast, value))
        result = numeric_array(value)
        if result.shape != shape and not (self.n == 1 and result.ndim == 0):
            raise ValueError("The derivative must match the state shape")
        if result.dtype.kind == "c" and self._dtype != "complex128":
            raise ValueError(
                "Complex derivatives require complex initial data"
            )
        return list(map(cast, result._flat()))

    def _scale(self, y, z):
        scale = [
            a + r * max(abs(v), abs(w))
            for a, r, v, w in zip(self._atol, self._rtol, y, z)
        ]
        if not all(scale):
            raise ValueError(
                "A zero state component needs a positive absolute tolerance"
            )
        return scale

    def _initial_step(self, span):
        # Estimate curvature with a short Euler trial, then choose a
        # first step consistent with the lower-order error estimator.
        y, f = self.y.tolist(), self.f.tolist()
        scale = self._scale(y, y)
        d0, d1 = _rms(y, scale), _rms(f, scale)
        trial = 1e-6 if min(d0, d1) < 1e-5 else 0.01 * d0 / d1
        trial = min(trial, span)
        if not trial > 0:
            return min(span, self.max_step, 1e-6)
        step = trial * self.direction
        probe = self._call(self.t + step, [v + step * s for v, s in zip(y, f)])
        d2 = _rms([u - v for u, v in zip(probe, f)], scale) / trial
        bound = max(d1, d2)
        estimate = (
            max(1e-6, trial * 1e-3)
            if bound <= 1e-15
            else (0.01 / bound) ** self._exponent
        )
        return min(100 * trial, estimate, span, self.max_step)

    @property
    def step_size(self):
        """Return the magnitude of the last accepted step."""
        return None if self.t_old is None else abs(self.t - self.t_old)

    def _trial(self, t, y, f, stop):
        h = stop - t
        stages = [f]
        for fraction, weights in self._stages_spec:
            point = [
                v + h * math.sumprod(weights, slopes)
                for v, slopes in zip(y, zip(*stages))
            ]
            stages.append(self._call(t + fraction * h, point))
        final = [
            v + h * math.sumprod(self._weights, slopes)
            for v, slopes in zip(y, zip(*stages))
        ]
        stages.append(self._call(stop, final))
        errors = [
            h * math.sumprod(self._error, slopes) for slopes in zip(*stages)
        ]
        return final, stages, _rms(errors, self._scale(y, final))

    def step(self):
        """Advance one accepted step and return a message only on failure."""
        if self.status != "running":
            raise RuntimeError("The solver is no longer running")
        if not self.n or self.t == self.t_bound:
            self.t_old, self.y_old = self.t, self.y
            self.t = self.t_bound
            self.status = "finished"
            return None
        t = self.t
        minimum = 10 * abs(math.nextafter(t, self.t_bound) - t)
        size = min(self.max_step, max(minimum, self.h_abs))
        y, f = self.y.tolist(), self.f.tolist()
        rejected = False
        while size >= minimum:
            stop = t + self.direction * size
            if (stop - self.t_bound) * self.direction >= 0:
                stop = self.t_bound
            size = abs(stop - t)
            final, stages, error = self._trial(t, y, f, stop)
            if error < 1 and all(map(cmath.isfinite, final)):
                growth = (
                    min(10.0, 0.9 * error ** (-self._exponent))
                    if error
                    else 10.0
                )
                self.h_abs = size * (min(1.0, growth) if rejected else growth)
                self.t_old, self.y_old = t, self.y
                self.t, self.y = stop, _state(final, self._dtype)
                # Reuse the last stage as the first derivative for the
                # following step. Rejected trials never update solver state.
                self._stages = stages
                self.f = _state(stages[-1], self._dtype)
                if stop == self.t_bound:
                    self.status = "finished"
                return None
            size *= (
                max(0.2, 0.9 * error ** (-self._exponent))
                if error >= 1
                else 0.2
            )
            rejected = True
        self.status = "failed"
        return "Required step size is less than spacing between numbers."

    def dense_output(self):
        """Build a continuous interpolant for the last accepted step."""
        if self.t_old is None:
            raise RuntimeError("No step has been taken")
        return _DenseStep(
            self.t_old, self.t, self.y_old, self.y, self._stages, self._quartic
        )


class RK23(_RungeKutta):
    """Bogacki-Shampine 3(2) solver with cubic Hermite interpolation."""

    _exponent = 1 / 3
    _stages_spec = ((1 / 2, (1 / 2,)), (3 / 4, (0.0, 3 / 4)))
    _weights = (2 / 9, 1 / 3, 4 / 9)
    _error = (5 / 72, -1 / 12, -1 / 9, 1 / 8)
    _quartic = None


class RK45(_RungeKutta):
    """Dormand-Prince 5(4) solver with quartic interpolation."""

    _exponent = 1 / 5
    _stages_spec = (
        (1 / 5, (1 / 5,)),
        (3 / 10, (3 / 40, 9 / 40)),
        (4 / 5, (44 / 45, -56 / 15, 32 / 9)),
        (8 / 9, (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729)),
        (1.0, (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656)),
    )
    _weights = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84)
    _error = (
        -71 / 57600,
        0.0,
        71 / 16695,
        -71 / 1920,
        17253 / 339200,
        -22 / 525,
        1 / 40,
    )
    # Fourth-degree terms from Shampine's continuous extension of DP5.
    _quartic = (
        -12715105075 / 11282082432,
        0.0,
        87487479700 / 32700410799,
        -10690763975 / 1880347072,
        701980252875 / 199316789632,
        -1453857185 / 822651844,
        69997945 / 29380423,
    )
