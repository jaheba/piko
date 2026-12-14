"""Davenport rotations about consecutive perpendicular axes."""

import math
from itertools import batched, pairwise

from piko.np._array import _broadcast_shape, _view
from piko.science._axis import floats, real_array
from piko.science.spatial import _quaternion as quat
from piko.science.spatial._alignment import _cross, _direction
from piko.science.spatial._euler import _xyx


def _frames(axes, order):
    if order not in ("e", "i", "extrinsic", "intrinsic"):
        raise ValueError("Expected an intrinsic or extrinsic order")
    a = real_array(axes)
    if a.ndim == 1:
        a = a.reshape((1, a.size))
    if a.ndim < 2 or a.shape[-1] != 3 or not 1 <= a.shape[-2] <= 3:
        raise ValueError("Expected one to three axes in three dimensions")
    n = a.shape[-2]
    frames = []
    for frame in batched(
        (_direction(row) for row in batched(a._flat(), 3)), n
    ):
        if any(abs(math.sumprod(u, v)) > 1.0e-7 for u, v in pairwise(frame)):
            raise ValueError("Consecutive axes must be orthogonal")
        frames.append(frame)
    return _view(frames, a.shape[:-2], "object"), n, order.startswith("i")


def compose(cls, axes, order, angles, degrees):
    frames, n, intrinsic = _frames(axes, order)
    a = real_array(angles)
    if not a.ndim:
        a = a.reshape(1)
    if a.shape[-1] != n:
        raise ValueError("Expected one angle per axis")
    rows = _view(list(batched(a._flat(), n)), a.shape[:-1], "object")
    shape = _broadcast_shape(frames, rows)
    values = []
    for frame, row in zip(frames._broadcast(shape), rows._broadcast(shape)):
        result = quat.IDENTITY
        for direction, angle in zip(frame, row):
            theta = math.radians(angle) if degrees else angle
            step = quat.from_vector([x * theta for x in direction])
            result = (
                quat.product(result, step)
                if intrinsic
                else quat.product(step, result)
            )
        values.append(quat.unit(result))
    return cls._new(values, shape)


def _basis(frame, intrinsic):
    x, y, axis = frame[::-1] if intrinsic else frame
    z = _cross(x, y)
    # Choose the sign of the middle axis so that the last axis lies
    # between x and -x via z at an angle phi in [0,pi].
    cosine, sine = math.sumprod(axis, x), math.sumprod(axis, z)
    sign = -1.0 if sine < 0 else 1.0
    phi = math.atan2(abs(sine), cosine)
    return x, y, z, phi, sign, (0.0, math.sin(phi / 2), 0.0, math.cos(phi / 2))


def extract(rotations, axes, order, degrees, suppress):
    frames, n, intrinsic = _frames(axes, order)
    if n != 3:
        raise ValueError("Expected a complete set of three axes")
    shape = _broadcast_shape(rotations._data, frames)
    bases = _view(
        [_basis(frame, intrinsic) for frame in frames._flat()],
        frames.shape,
        "object",
    )
    values = []
    for q, basis in zip(
        rotations._data._broadcast(shape), bases._broadcast(shape)
    ):
        x, y, z, phi, sign, shift = basis
        v = q[:3]
        local = (
            math.sumprod(v, x),
            sign * math.sumprod(v, y),
            sign * math.sumprod(v, z),
            q[3],
        )
        # Axis three equals Ry(-phi) x. Prepending Ry(phi) converts
        # its rotation to one about x and adds phi to the middle angle.
        a, b, c = _xyx(quat.product(shift, local), intrinsic, suppress)
        b = sign * (b - phi)
        values.extend((c, b, a) if intrinsic else (a, b, c))
    return floats(
        list(map(math.degrees, values)) if degrees else values, shape + (3,)
    )
