"""Cubic rotation vectors with matching body rates and accelerations."""

import math
from bisect import bisect_right
from itertools import batched

from piko.science._axis import floats, real_array
from piko.science.spatial import _quaternion as quat
from piko.science.spatial._alignment import _cross
from piko.science.spatial._angular import AngularSystem, multiply, sub
from piko.science.spatial._jacobian import jacobian
from piko.science.spatial._rotation import Rotation
from piko.science.spatial._slerp import _times


def _negative(v):
    return -v[0], -v[1], -v[2]


def _matrix(v, inverse):
    # Body angular rates use the right Jacobian J_r(v) = J_l(-v).
    columns = [
        jacobian(_negative(v), e, inverse=inverse)
        for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    return tuple(x for row in zip(*columns) for x in row)


def _nonlinear(v, rate):
    # Differentiate J_r(v) rate with respect to v along rate, holding
    # rate fixed. The remaining linear term in acceleration is J_r v''.
    theta = math.hypot(*v)
    t2 = theta * theta
    if theta < 0.05:
        b = 1 / 6 - t2 * (1 / 120 - t2 / 5040)
        da = -1 / 12 + t2 * (1 / 180 - t2 / 6720)
        db = -1 / 60 + t2 * (1 / 1260 - t2 / 60480)
    else:
        sinc = math.sin(theta) / theta
        a = 2 * (math.sin(theta / 2) / theta) ** 2
        b = (1 - sinc) / t2
        da = (sinc - 2 * a) / t2
        db = (a - 3 * b) / t2
    dot = math.sumprod(v, rate)
    cross = _cross(v, rate)
    return tuple(
        dot * (-da * x + db * y) + b * z
        for x, y, z in zip(cross, _cross(v, cross), _cross(rate, cross))
    )


def _solve(h, v, iterations, tol):
    # Each interval has r(0)=0, r(h)=v and endpoint derivatives
    # omega_i, J_r(v)^(-1) omega_{i+1}. Fix the outermost rates to
    # the respective secants. Match angular acceleration at each knot.
    avg = [tuple(x / d for x in row) for row, d in zip(v, h)]
    if len(h) == 1:
        return avg, avg
    inverse = [_matrix(x, True) for x in v]
    lower, upper, constant, scales = [], [], [], []
    for i in range(len(h) - 1):
        a, b = h[i], h[i + 1]
        l, r = 0.5 * b / (a + b), 0.5 * a / (a + b)
        lower.append(tuple(l * x for x in _matrix(v[i], False)))
        upper.append(tuple(r * x for x in inverse[i + 1]))
        scales.append(0.5 * l * a)
        constant.append(
            tuple(3 * (l * x + r * y) for x, y in zip(avg[i], avg[i + 1]))
        )
    constant[0] = sub(constant[0], multiply(lower[0], avg[0]))
    constant[-1] = sub(constant[-1], multiply(upper[-1], avg[-1]))
    system = AngularSystem(lower, upper)
    # The initial endpoint derivatives are parallel to v. Their
    # nonlinear acceleration vanishes on the first iteration.
    interior = avg[:-1]
    rhs = constant
    for step in range(iterations):
        update = system.solve(rhs)
        converged = all(
            abs(x - y) <= tol * (1 + abs(y))
            for u, w in zip(update, interior)
            for x, y in zip(u, w)
        )
        interior = update
        if converged or step == iterations - 1:
            break
        rhs = []
        for i, w in enumerate(interior):
            error = _nonlinear(v[i], multiply(inverse[i], w))
            rhs.append(
                tuple(x - scales[i] * e for x, e in zip(constant[i], error))
            )
    end = [
        multiply(matrix, w) for matrix, w in zip(inverse, interior + [avg[-1]])
    ]
    return [avg[0]] + interior, end


class RotationSpline:
    """Piecewise cubic orientation interpolation with smooth angular rates."""

    MAX_ITER = 10
    TOL = 1.0e-9

    def __init__(self, times, rotations):
        """Fit one polynomial in local exponential coordinates per interval."""
        from piko.science.interpolate import PPoly

        t, h = _times(times, rotations)
        self.times = floats(t, (len(t),))
        self.rotations = Rotation.concatenate(rotations)
        relative = (rotations[:-1].inv() * rotations[1:]).as_rotvec()
        v = list(batched(relative._flat(), 3))
        start, end = _solve(h, v, self.MAX_ITER, self.TOL)
        cubic, quadratic, linear = [], [], []
        for d, row, a, b in zip(h, v, start, end):
            for x, u, w in zip(row, a, b):
                cubic.append((u + w - 2 * x / d) / d / d)
                quadratic.append((3 * x / d - 2 * u - w) / d)
                linear.append(u)
        coefficients = cubic + quadratic + linear + [0.0] * len(linear)
        self.interpolator = PPoly(
            floats(coefficients, (4, len(h), 3)), self.times
        )

    def __call__(self, times, order=0):
        """Evaluate orientations or body angular velocity (1) or acceleration (2)."""
        if order not in (0, 1, 2):
            raise ValueError("Expected order zero, one or two")
        t = real_array(times)
        if t.ndim > 1:
            raise ValueError("Expected scalar or one-dimensional times")
        knots = self.times._data
        last = len(knots) - 2
        # Evaluate all needed derivatives together, locating each query
        # once and retaining polynomial extrapolation at either end.
        data = self.interpolator.c._data
        stride = 3 * (len(knots) - 1)
        result = []
        for x in t._flat():
            i = bisect_right(knots, x, 1, last + 1) - 1
            dt = x - knots[i]
            offset = 3 * i
            a = data[offset : offset + 3]
            offset += stride
            b = data[offset : offset + 3]
            offset += stride
            c = data[offset : offset + 3]
            v = tuple(dt * ((u * dt + w) * dt + z) for u, w, z in zip(a, b, c))
            if not order:
                q = self.rotations._data._data[i]
                result.append(quat.unit(quat.product(q, quat.from_vector(v))))
                continue
            rate = tuple(
                (3 * u * dt + 2 * w) * dt + z for u, w, z in zip(a, b, c)
            )
            if order == 1:
                result.extend(jacobian(_negative(v), rate))
            else:
                accel = tuple(6 * u * dt + 2 * w for u, w in zip(a, b))
                linear = jacobian(_negative(v), accel)
                result.extend(
                    x + y for x, y in zip(linear, _nonlinear(v, rate))
                )
        if not order:
            return Rotation._new(result, t.shape)
        return floats(result, t.shape + (3,))
