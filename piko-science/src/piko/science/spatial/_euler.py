"""Intrinsic and extrinsic Euler sequences in a right-handed local frame."""

import math
import warnings
from itertools import pairwise

from piko.science.spatial import _quaternion as quat


def sequence(seq, complete):
    if (
        not isinstance(seq, str)
        or not 1 <= len(seq) <= 3
        or (complete and len(seq) != 3)
    ):
        raise ValueError(
            "Expected three axes" if complete else "Expected one to three axes"
        )
    if not (set(seq) <= set("xyz") or set(seq) <= set("XYZ")):
        raise ValueError("Use lowercase extrinsic or uppercase intrinsic axes")
    if any(a == b for a, b in pairwise(seq)):
        raise ValueError("Adjacent axes must be different")
    return tuple("xyz".index(v) for v in seq.lower()), seq.isupper()


def compose(axes, intrinsic, angles):
    result = quat.IDENTITY
    for axis, theta in zip(axes, angles):
        q = [0.0, 0.0, 0.0, math.cos(theta / 2)]
        q[axis] = math.sin(theta / 2)
        result = (
            quat.product(result, q) if intrinsic else quat.product(q, result)
        )
    return quat.unit(result)


def _xyx(q, intrinsic, suppress):
    # For Rx(c) Ry(b) Rx(a), the (w,x) and (y,z) planes encode the
    # half-sum and half-difference of a and c. Recovering these directly
    # avoids cancellation in matrix entries close to gimbal lock.
    x, y, z, w = q
    total = math.atan2(x, w)
    difference = math.atan2(z, y)
    middle = 2 * math.atan2(math.hypot(y, z), math.hypot(x, w))
    first, last = total - difference, total + difference
    if min(middle, math.pi - middle) < 1.0e-7:
        if not suppress:
            warnings.warn(
                "Gimbal lock detected. Setting the third angle to zero.",
                UserWarning,
                stacklevel=4,
            )
        if intrinsic:
            first, last = (
                0.0,
                2 * (total if middle < math.pi / 2 else difference),
            )
        else:
            first, last = (
                2 * (total if middle < math.pi / 2 else -difference),
                0.0,
            )
    return (
        math.remainder(first, math.tau),
        middle,
        math.remainder(last, math.tau),
    )


def extract(q, axes, intrinsic, suppress):
    # Reverse an intrinsic sequence to make it extrinsic. Work in the
    # frame (first axis, second axis, their cross product).
    i, j, k = axes[::-1] if intrinsic else axes
    sign = 1 if (j - i) % 3 == 1 else -1
    x, y, z, w = q[i], q[j], sign * q[3 - i - j], q[3]
    if i == k:
        first, middle, last = _xyx((x, y, z, w), intrinsic, suppress)
    else:
        # Prepending Ry(pi/2) turns Rz(c) Ry(b) into Rx(c) Ry(b+pi/2).
        # The common quaternion scale cancels in atan2.
        first, middle, last = _xyx(
            (x + z, y + w, z - x, w - y), intrinsic, suppress
        )
        middle -= math.pi / 2
        last *= sign
    return (last, middle, first) if intrinsic else (first, middle, last)
