"""SO(3) differential of the exponential map applied to a vector."""

import math

from piko.science.spatial._alignment import _cross


def jacobian(w, u, *, inverse=False):
    """Apply the left Jacobian or its inverse at rotation vector w."""
    theta = math.hypot(*w)
    t2 = theta * theta
    # J = I + a [w] + b [w]^2 for the cross product matrix [w].
    # Series avoid cancellation in 1-cos(theta) and theta-sin(theta).
    if inverse:
        a = -0.5
        b = (
            1 / 12 + t2 * (1 / 720 + t2 / 30240)
            if theta < 0.01
            else (1 - 0.5 * theta / math.tan(0.5 * theta)) / t2
        )
    elif theta < 0.01:
        a = 0.5 - t2 * (1 / 24 - t2 / 720)
        b = 1 / 6 - t2 * (1 / 120 - t2 / 5040)
    else:
        a = 2 * (math.sin(theta / 2) / theta) ** 2
        b = (1 - math.sin(theta) / theta) / t2
    cross = _cross(w, u)
    double = _cross(w, cross)
    return tuple(x + a * y + b * z for x, y, z in zip(u, cross, double))
