"""Vector quantization and Lloyd clustering of real observations."""

import math
import operator
import warnings
from bisect import bisect_left

from piko.np._array import _view
from piko.science._axis import Vectors, floats, real_array
from piko.science._center import centered, deviation_scale

from piko import np

__all__ = ["ClusterError", "kmeans", "kmeans2", "vq", "whiten"]


class ClusterError(Exception):
    """Raised when an empty cluster violates the requested missing policy."""


def _check(a, finite):
    a = real_array(a)
    if a.ndim not in (1, 2):
        raise ValueError("Expected a vector or an observation matrix")
    if finite and not all(map(math.isfinite, a._flat())):
        raise ValueError("Expected finite observations")
    return a


def whiten(obs, check_finite=None):
    """Divide each feature by its population standard deviation."""
    a = _check(obs, check_finite is not False)
    constant = False

    def scale(row):
        nonlocal constant
        if not row:
            return []
        _, delta = centered(row)
        s = deviation_scale(delta, 0)
        if not s:
            constant = True
            return list(map(float, row))
        return [v / s for v in row]

    result = Vectors(a, 0).transform(scale)
    if constant:
        warnings.warn(
            "Features with zero standard deviation are unchanged",
            UserWarning,
            stacklevel=2,
        )
    return result


def _rows(a):
    if a.ndim == 1:
        return [(float(v),) for v in a._flat()]
    return list(Vectors(a.astype("float64", copy=False), 1))


def _codes(a, initial, finite):
    b = _check(initial, finite)
    if a.shape[1:] != b.shape[1:] or not b.shape[0]:
        raise ValueError(
            "Expected nonempty centers matching observation dimensions"
        )
    return _rows(b)


def _univariate(rows, codes):
    # Only the two neighbors surrounding x in sorted order can win.
    # Among duplicate values and equidistant neighbors keep the first ID.
    indices = {}
    for i, (v,) in enumerate(codes):
        indices.setdefault(v, i)
    values = sorted(indices)
    labels, distances = [], []
    for (x,) in rows:
        k = bisect_left(values, x)
        v = values[min(k, len(values) - 1)]
        if k:
            w = values[k - 1]
            if (abs(x - w), indices[w]) < (abs(x - v), indices[v]):
                v = w
        labels.append(indices[v])
        distances.append(abs(x - v))
    return labels, distances


def _assign(rows, codes):
    if len(codes[0]) == 1 and len(codes) >= 12:
        return _univariate(rows, codes)
    if len(codes) >= 192 and len(rows) >= 256 and 1 < len(codes[0]) <= 5:
        from piko.science.spatial import KDTree

        tree = KDTree(codes)
        labels, distances = [], []
        for row in rows:
            best = tree._nearest(row, 1, math.dist, math.inf, 0.0)
            dist, i = best[0] if best else (math.inf, 0)
            labels.append(i)
            distances.append(dist)
        return labels, distances
    labels, distances = [], []
    for row in rows:
        best = math.inf
        index = 0
        for i, code in enumerate(codes):
            d = math.dist(row, code)
            if d < best:
                best, index = d, i
        labels.append(index)
        distances.append(best)
    return labels, distances


def vq(obs, code_book, check_finite=True):
    """Assign each observation to a nearest code and return its distance."""
    a = _check(obs, check_finite)
    b = _check(code_book, check_finite)
    labels, distances = _assign(_rows(a), _codes(a, b, False))
    shape = (len(labels),)
    dtype = "float32" if a.dtype == b.dtype == "float32" else "float64"
    return _view(labels, shape, "int32"), floats(distances, shape, dtype)


def _generator(rng, seed):
    if seed is not None:
        if rng is not None:
            raise TypeError("Pass rng or seed, not both")
        rng = seed
    if isinstance(rng, np.random.Generator):
        return rng._random
    return np.random.default_rng(rng)._random


def _initialize(rows, k, method, rng):
    if k < 1 or k > len(rows):
        raise ValueError("Expected between one and n initial clusters")
    if method == "points":
        return rng.sample(rows, k)
    if method == "++":
        chosen = [rng.choice(rows)]
        best = [math.inf] * len(rows)
        for _ in range(k - 1):
            last = chosen[-1]
            for i, row in enumerate(rows):
                best[i] = min(best[i], math.dist(row, last))
            scale = max(best)
            if not scale:
                chosen.append(rng.choice(rows))
            else:
                chosen.extend(
                    rng.choices(rows, weights=[(d / scale) ** 2 for d in best])
                )
        return chosen
    if method != "random":
        raise ValueError("Expected random, points, ++ or a matrix of centers")
    # If G has independent standard normal entries then X.T G/sqrt(n-1)
    # has the sample covariance of centered X, even when it is singular.
    columns = [centered(col) for col in zip(*rows)]
    centers = []
    scale = math.sqrt(max(len(rows) - 1, 1))
    for _ in range(k):
        noise = [rng.gauss(0.0, 1.0) / scale for _ in rows]
        centers.append(
            tuple(mean + math.sumprod(delta, noise) for mean, delta in columns)
        )
    return centers


def _mean(values):
    total = sum(values)
    if math.isfinite(total):
        return total / len(values)
    return sum(x / len(values) for x in values)


def _update(rows, labels, codes, missing):
    groups = [[] for _ in codes]
    for row, index in zip(rows, labels):
        groups[index].append(row)
    result = []
    empty = False
    for group, code in zip(groups, codes):
        if group:
            size = len(group)
            if size == 1:
                result.append(group[0])
            else:
                result.append(tuple(_mean(col) for col in zip(*group)))
        elif missing is not None:
            if missing == "raise":
                raise ClusterError("One of the clusters is empty")
            empty = True
            result.append(code)
    if empty:
        warnings.warn(
            "One of the clusters is empty", UserWarning, stacklevel=3
        )
    return result


def _result(a, codes):
    shape = (len(codes),) + a.shape[1:]
    return floats([v for code in codes for v in code], shape, a.dtype)


def _fit(rows, codes, thresh):
    previous = math.inf
    while True:
        labels, distances = _assign(rows, codes)
        distortion = _mean(distances)
        if not math.isfinite(distortion):
            raise ValueError("Nonfinite cluster distortion")
        updated = _update(rows, labels, codes, None)
        if updated == codes:
            return codes, distortion
        if abs(previous - distortion) <= thresh:
            _, final = _assign(rows, updated)
            return updated, _mean(final)
        previous, codes = distortion, updated


def kmeans(
    obs,
    k_or_guess,
    iter=20,
    thresh=1.0e-5,
    check_finite=True,
    *,
    rng=None,
    seed=None,
):
    """Return centroids and mean Euclidean distortion, dropping empty clusters."""
    a = _check(obs, check_finite)
    initial = real_array(k_or_guess)
    repeats = operator.index(iter)
    if repeats < 1 or not a.size or not 0 <= thresh < math.inf:
        raise ValueError(
            "Expected data, positive retries and a finite nonnegative threshold"
        )
    rows = _rows(a)
    generator = _generator(rng, seed)
    if initial.ndim:
        codes, distortion = _fit(
            rows, _codes(a, initial, check_finite), thresh
        )
    else:
        k = operator.index(initial.item())

        def attempt():
            return _fit(
                rows, _initialize(rows, k, "points", generator), thresh
            )

        codes, distortion = min(
            (attempt() for _ in range(repeats)), key=lambda pair: pair[1]
        )
    return _result(a, codes), distortion


def kmeans2(
    data,
    k,
    iter=10,
    thresh=1.0e-5,
    minit="random",
    missing="warn",
    check_finite=True,
    *,
    rng=None,
    seed=None,
):
    """Run a fixed number of Lloyd updates, returning centroids and labels."""
    a = _check(data, check_finite)
    initial = real_array(k)
    steps = operator.index(iter)
    if not a.size or steps < 1 or missing not in ("warn", "raise"):
        raise ValueError(
            "Expected data, positive iterations and a valid missing policy"
        )
    rows = _rows(a)
    generator = _generator(rng, seed)
    if initial.ndim or minit == "matrix":
        codes = _codes(a, initial, check_finite)
    else:
        codes = _initialize(
            rows, operator.index(initial.item()), minit, generator
        )
    for _ in range(steps):
        labels, _ = _assign(rows, codes)
        updated = _update(rows, labels, codes, missing)
        if updated == codes:
            break
        codes = updated
    return _result(a, codes), _view(labels, (len(labels),), "int32")
