"""Reusable block tridiagonal solve for angular velocities."""

import math


def multiply(m, v):
    x, y, z = v
    a, b, c, d, e, f, g, h, i = m
    return a * x + b * y + c * z, d * x + e * y + f * z, g * x + h * y + i * z


def sub(x, y):
    return x[0] - y[0], x[1] - y[1], x[2] - y[2]


def _matmul(a, b):
    cols = (b[::3], b[1::3], b[2::3])
    return tuple(
        math.sumprod(row, col)
        for row in (a[:3], a[3:6], a[6:])
        for col in cols
    )


def _inverse(m):
    # All diagonal blocks start at I. The off-diagonal Jacobians
    # have combined norm < 1 (relative rotation angle at most pi).
    a, b, c, d, e, f, g, h, i = m
    first = e * i - f * h
    second = f * g - d * i
    third = d * h - e * g
    det = a * first + b * second + c * third
    return tuple(
        v / det
        for v in (
            first,
            c * h - b * i,
            b * f - c * e,
            second,
            a * i - c * g,
            c * d - a * f,
            third,
            b * g - a * h,
            a * e - b * d,
        )
    )


class AngularSystem:
    """Factor block rows L_i w_{i-1} + w_i + U_i w_{i+1} once."""

    def __init__(self, lower, upper):
        self.lower = lower
        self.upper = []
        self.inverse = []
        identity = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        for i, u in enumerate(upper):
            if i:
                product = _matmul(lower[i], self.upper[-1])
                inv = _inverse(tuple(a - b for a, b in zip(identity, product)))
            else:
                inv = identity
            self.inverse.append(inv)
            self.upper.append(_matmul(inv, u))

    def solve(self, rhs):
        values = [rhs[0]]
        for i in range(1, len(rhs)):
            v = sub(rhs[i], multiply(self.lower[i], values[-1]))
            values.append(multiply(self.inverse[i], v))
        for i in range(len(values) - 2, -1, -1):
            values[i] = sub(values[i], multiply(self.upper[i], values[i + 1]))
        return values
