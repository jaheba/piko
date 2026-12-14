"""Standardize or whiten observations once before pairwise comparisons."""

import math
import sys

from piko.science._axis import Vectors, real_array
from piko.science._center import centered, deviation_scale


def _origin(rows):
    # Subtract a common offset only for tightly grouped coordinates.
    # A distant outlier as origin could collapse nearby points together.
    return tuple(
        c[0] if max(c) - min(c) < abs(c[0]) / 2 else 0.0 for c in zip(*rows)
    )


def _coordinates(rows, scales):
    if all(scales):
        origin = _origin(rows)
        return [
            tuple((x - x0) / s for x, x0, s in zip(row, origin, scales))
            for row in rows
        ], math.dist

    def distance(u, v):
        if any(not s and x == y for x, y, s in zip(u, v, scales)):
            return math.nan
        return math.inf

    return rows, distance


def _whiten(rows, n, vi):
    from piko.science.linalg._cholesky import factor
    from piko.science.linalg._matrix import LinAlgError

    if vi is not None:
        matrix = real_array(vi)
        if matrix.shape != (n, n):
            raise ValueError("VI must match the square feature dimension")
        data = [list(map(float, row)) for row in Vectors(matrix, 1)]
        # An inverse computed numerically can have asymmetric roundoff.
        # Only the symmetric part contributes to the quadratic form.
        for i in range(n):
            for j in range(i):
                if data[i][j] != data[j][i]:
                    data[i][j] = data[j][i] = data[i][j] / 2 + data[j][i] / 2
        lower = factor(data, True, False)
        columns = list(zip(*lower))
        origin = _origin(rows)
        result = []
        for row in rows:
            delta = [a - b for a, b in zip(row, origin)]
            result.append(tuple(math.sumprod(c, delta) for c in columns))
        return result

    # For centered X=QR, the sample covariance is R.T R/(m-1).
    # Thus sqrt(m-1) Q has the desired Euclidean distances. Avoid
    # forming and inverting a potentially ill-conditioned covariance.
    from piko.science.linalg._qr import factor_columns, orthogonal_columns

    m = len(rows)
    if m <= n:
        raise ValueError(
            "Need more observations than features to estimate covariance"
        )
    if not n:
        return rows
    columns = []
    for col in zip(*rows):
        _, delta = centered(col)
        scale = math.hypot(*delta)
        if not scale:
            raise LinAlgError("Singular sample covariance")
        columns.append([x / scale for x in delta])
    scales, _ = factor_columns(columns, m, True)
    if any(
        abs(col[i]) <= max(n, m) * sys.float_info.epsilon
        for i, col in enumerate(columns)
    ):
        raise LinAlgError("Singular sample covariance")
    basis = orthogonal_columns(columns, scales, m, n)
    scale = math.sqrt(m - 1)
    return [tuple(scale * v for v in row) for row in zip(*basis)]


def scaled_metric(name, rows, n, **kwargs):
    if name == "mahalanobis":
        data = _whiten(rows, n, kwargs.pop("VI", None))
        kernel = math.dist
    else:
        variance = kwargs.pop("V", None)
        if variance is not None:
            v = real_array(variance)
            if v.shape != (n,):
                raise ValueError("V must contain a variance for each feature")
            scales = [math.sqrt(value) for value in v._flat()]
        elif len(rows) < 2:
            scales = [math.nan] * n
        else:
            scales = [
                deviation_scale(centered(col)[1], 1) for col in zip(*rows)
            ]
        data, kernel = _coordinates(rows, scales)
    if kwargs:
        raise TypeError(
            f"Unexpected arguments for {name}: {', '.join(kwargs)}"
        )
    return data, kernel
