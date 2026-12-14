"""Rotation kernels using (x, y, z, w) unit quaternions."""

import math

IDENTITY = (0.0, 0.0, 0.0, 1.0)


def unit(q):
    length = math.hypot(*q)
    if not length or not all(map(math.isfinite, q)):
        raise ValueError("Expected a finite nonzero quaternion")
    if length == math.inf or length < 1.0e-300:
        scale = max(map(abs, q))
        q = tuple(v / scale for v in q)
        length = math.hypot(*q)
    x, y, z, w = q
    return x / length, y / length, z / length, w / length


def canonical(q):
    x, y, z, w = q
    if w < 0 or (w == 0 and (x, y, z) < (0.0, 0.0, 0.0)):
        return -x, -y, -z, -w
    return q


def product(p, q):
    a, b, c, d = p
    x, y, z, w = q
    return (
        d * x + a * w + b * z - c * y,
        d * y + b * w + c * x - a * z,
        d * z + c * w + a * y - b * x,
        d * w - a * x - b * y - c * z,
    )


def inverse(q):
    x, y, z, w = q
    return -x, -y, -z, w


def magnitude(q):
    return 2 * math.atan2(math.hypot(*q[:3]), abs(q[3]))


def from_vector(row):
    x, y, z = row
    theta = math.hypot(x, y, z)
    scale = math.sin(theta / 2) / theta if theta > 1.0e-8 else 0.5
    return x * scale, y * scale, z * scale, math.cos(theta / 2)


def vector(q):
    x, y, z, w = canonical(q)
    norm = math.hypot(x, y, z)
    scale = 2 * math.atan2(norm, w) / norm if norm > 1.0e-8 else 2.0
    return x * scale, y * scale, z * scale


def from_mrp(row):
    x, y, z = row
    r2 = x * x + y * y + z * z
    if r2 == math.inf:
        scale = max(map(abs, row))
        a, b, c = x / scale, y / scale, z / scale
        ratio = (2 / scale) / (a * a + b * b + c * c)
        return a * ratio, b * ratio, c * ratio, -1.0
    scale = 2 / (1 + r2)
    return x * scale, y * scale, z * scale, (1 - r2) / (1 + r2)


def mrp(q):
    x, y, z, w = q
    scale = (-1.0 if w < 0 else 1.0) / (1 + abs(w))
    return x * scale, y * scale, z * scale


def matrix(q):
    x, y, z, w = q
    xx, yy, zz, ww = x * x, y * y, z * z, w * w
    xy, xz, yz, xw, yw, zw = (
        2 * x * y,
        2 * x * z,
        2 * y * z,
        2 * x * w,
        2 * y * w,
        2 * z * w,
    )
    return (
        ww + xx - yy - zz,
        xy - zw,
        xz + yw,
        xy + zw,
        ww - xx + yy - zz,
        yz - xw,
        xz - yw,
        yz + xw,
        ww - xx - yy + zz,
    )


def apply(q, v):
    # v + 2 w (u x v) + 2 u x (u x v), u the vector part of q.
    x, y, z, w = q
    a, b, c = v
    i, j, k = 2 * (y * c - z * b), 2 * (z * a - x * c), 2 * (x * b - y * a)
    return (
        a + w * i + y * k - z * j,
        b + w * j + z * i - x * k,
        c + w * k + x * j - y * i,
    )


def best_fit(m):
    # Maximize the matrix inner product with R(q) for unit q. Expanding
    # the nine entries gives q.T K q, so take the largest eigenvector.
    from piko.science.linalg._eigh import _eigen

    a, b, c, d, e, f, g, h, i = m
    trace = a + e + i
    k = [
        [2 * a - trace, b + d, c + g, h - f],
        [b + d, 2 * e - trace, f + h, c - g],
        [c + g, f + h, 2 * i - trace, d - b],
        [h - f, c - g, d - b, trace],
    ]
    values, basis = _eigen(k, True)
    return unit(basis[-1]), values


def from_matrix(m, assume_valid):
    a, b, c, d, e, f, g, h, i = m
    if not assume_valid:
        determinant = (
            a * (e * i - h * f) - b * (d * i - f * g) + c * (d * h - e * g)
        )
        if not determinant > 0:
            raise ValueError("Expected a right-handed coordinate frame")
        if (
            max(
                abs(determinant - 1),
                abs(a * a + b * b + c * c - 1),
                abs(d * d + e * e + f * f - 1),
                abs(g * g + h * h + i * i - 1),
                abs(a * d + b * e + c * f),
                abs(a * g + b * h + c * i),
                abs(d * g + e * h + f * i),
            )
            > 1.0e-12
        ):
            return best_fit(m)[0]
    # The four expressions below are proportional to q times one
    # component of q. Choose the largest for accuracy near half turns.
    t = a + e + i
    if t >= max(a, e, i):
        return unit((h - f, c - g, d - b, 1 + t))
    if a >= max(e, i):
        return unit((1 + a - e - i, b + d, c + g, h - f))
    if e >= i:
        return unit((b + d, 1 - a + e - i, f + h, c - g))
    return unit((c + g, f + h, 1 - a - e + i, d - b))
