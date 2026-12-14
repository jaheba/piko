"""Sample moments and array handling shared by Gaussian models."""

import math
from operator import index

from piko.science._axis import floats, real_array
from piko.science._center import centered

from piko import np


def generator(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def dimensions_to_keep(dimensions, d):
    a = real_array(dimensions)
    if a.ndim > 1 or not a.size or a.dtype.kind not in "iu":
        raise ValueError("Expected one or more integer dimension indices")
    if any(not -d <= i < d for i in a._flat()):
        raise ValueError("Dimension outside the model")
    indices = [i % d for i in a._flat()]
    if len(set(indices)) != len(indices):
        raise ValueError("Each dimension must be unique")
    return indices


def finite(a):
    x = real_array(a)
    if not all(map(math.isfinite, x._flat())):
        raise ValueError("Expected finite observations")
    return x.astype("float64")


def moments(data, *, mean=None, weights=None):
    """Mean and covariance with variables in rows and observations in columns.

    Unweighted fitting uses the population denominator. KDE passes its
    normalized weights, including in the uniform case, for sample covariance.
    """
    d, n = data.shape
    location = []
    rows = []
    for i, row in enumerate(data.tolist()):
        if mean is not None:
            center = mean[i]
            deviations = [v - center for v in row]
        elif weights is None:
            center, deviations = centered(row)
        else:
            center = math.sumprod(row, weights)
            deviations = [v - center for v in row]
            residual = math.sumprod(deviations, weights)
            center += residual
            deviations = [v - residual for v in deviations]
        location.append(center)
        rows.append(deviations)
    denom = n if weights is None else 1 - math.sumprod(weights, weights)
    if denom <= 0:
        raise ValueError("At least two samples must have positive weight")
    cov = [0.0] * (d * d)
    for i, row in enumerate(rows):
        if weights is not None:
            row = [v * w for v, w in zip(row, weights)]
        for j in range(i + 1):
            cov[i * d + j] = cov[j * d + i] = (
                math.sumprod(row, rows[j]) / denom
            )
    return floats(location, (d,)), floats(cov, (d, d))


def draw_shape(size):
    if size is None:
        return ()
    shape = (
        tuple(map(index, size))
        if isinstance(size, (tuple, list))
        else (index(size),)
    )
    if any(x < 0 for x in shape):
        raise ValueError("Negative dimensions are not allowed")
    return shape


def density_exp(value):
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf
