"""Weighted least-squares alignment of corresponding 3D vectors."""

import math
import operator
import warnings

from piko.science._axis import Vectors, floats, real_array
from piko.science.spatial import _quaternion as quat


def _cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def _direction(row):
    norm = math.hypot(*row)
    if not norm:
        raise ValueError("Cannot align a zero-length primary vector")
    return tuple(x / norm for x in row)


def _track(a, b):
    # atan2 remains accurate when the vectors are nearly opposite and
    # their dot product has rounded to -1.
    cross = _cross(b, a)
    sine = math.hypot(*cross)
    cosine = math.sumprod(a, b)
    if not sine:
        if cosine >= 0:
            return quat.IDENTITY
        # A half turn about any perpendicular axis solves this case.
        basis = [0.0] * 3
        basis[min(range(3), key=lambda j: abs(b[j]))] = 1.0
        return (*_direction(_cross(b, basis)), 0.0)
    angle = math.atan2(sine, cosine)
    return quat.from_vector(tuple(angle * (v / sine) for v in cross))


def _constrained(a, b, weights, primary):
    axis = _direction(a[primary])
    first = _track(axis, _direction(b[primary]))
    if len(a) == 1:
        return first
    # The only free motion is a rotation about the aligned primary
    # direction. Project the secondary vectors onto its normal plane.
    sine, cosine = [], []
    for x, y, w in zip(a, b, weights):
        if not w:
            continue
        u = _cross(axis, quat.apply(first, y))
        v = _cross(axis, x)
        sine.append(w * math.sumprod(_cross(u, v), axis))
        cosine.append(w * math.sumprod(u, v))
    theta = math.atan2(sum(sine), sum(cosine))
    twist = quat.from_vector(tuple(theta * x for x in axis))
    return quat.unit(quat.product(twist, first))


def _sensitivity(covariance, q, mean_weight):
    # The Hessian with respect to a small rotation in the target frame
    # is tr(B R.T) I - B R.T. Its scaled inverse gives the sensitivity.
    matrix = quat.matrix(q)
    product = [
        math.sumprod(covariance[i : i + 3], matrix[j : j + 3])
        for i in (0, 3, 6)
        for j in (0, 3, 6)
    ]
    a, b, c, _, e, f, _, _, i = product
    a, e, i = e + i, a + i, a + e
    b, c, f = -b, -c, -f
    aa, bb, cc = e * i - f * f, c * f - b * i, b * f - e * c
    ee, ff, ii = a * i - c * c, b * c - a * f, a * e - b * b
    det = a * aa + b * bb + c * cc
    scale = mean_weight / det if det else math.inf
    return floats(
        [x * scale for x in (aa, bb, cc, bb, ee, ff, cc, ff, ii)], (3, 3)
    )


def _observations(values):
    a = real_array(values)
    if a.ndim not in (1, 2) or a.shape[-1] != 3 or not a.size:
        raise ValueError("Expected one vector or an N by 3 matrix")
    if not all(map(math.isfinite, a._flat())):
        raise ValueError("Expected finite vectors")
    return list(Vectors(a, -1))


def align(cls, a, b, weights, return_sensitivity):
    a, b = _observations(a), _observations(b)
    n = len(a)
    if n != len(b):
        raise ValueError("Expected matching vector counts")
    if weights is None:
        w = [1.0] * n
    else:
        weights = real_array(weights)
        if weights.shape != (n,) or not all(v >= 0 for v in weights._flat()):
            raise ValueError("Expected one nonnegative weight per pair")
        w = list(map(float, weights._flat()))
    if w.count(math.inf) > 1:
        raise ValueError("Only one infinite weight is supported")
    if n == 1 or math.inf in w:
        if return_sensitivity:
            raise ValueError(
                "Sensitivity requires at least two finite-weight pairs"
            )
        primary = 0
        if math.inf in w:
            primary = w.index(math.inf)
            w[primary] = 0.0
        q = _constrained(a, b, w, primary)
    else:
        scale = max(w) or 1.0
        normalized = [v / scale for v in w]
        left = zip(*a)
        right = list(zip(*b))
        covariance = []
        for row in left:
            weighted = list(map(operator.mul, row, normalized))
            covariance.extend(math.sumprod(weighted, col) for col in right)
        q, eigenvalues = quat.best_fit(covariance)
        if eigenvalues[-1] - eigenvalues[-2] <= 1.0e-14 * abs(eigenvalues[-1]):
            warnings.warn(
                "Optimal rotation is not uniquely determined",
                UserWarning,
                stacklevel=3,
            )
    # Evaluate residuals directly to avoid cancellation for exact fits.
    residual = math.hypot(
        *(
            math.sqrt(t) * math.dist(x, quat.apply(q, y))
            for x, y, t in zip(a, b, w)
            if t
        )
    )
    result = cls._new([q], ()), residual
    if return_sensitivity:
        return *result, _sensitivity(covariance, q, sum(normalized) / n)
    return result
