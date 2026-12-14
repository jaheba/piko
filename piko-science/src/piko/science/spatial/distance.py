"""Distances between vectors, observation matrices and condensed pairs."""

import math
from itertools import combinations

from piko.np._array import _view
from piko.science._axis import Vectors, floats, real_array
from piko.science.spatial._boolean import boolean_metric
from piko.science.spatial._jensen import jensenshannon, js_distance, normalize
from piko.science.spatial._scaled import scaled_metric
from piko.science.spatial._validation import (
    condensed_size,
    is_valid_dm,
    is_valid_y,
    num_obs_dm,
    num_obs_y,
)

from piko import np

__all__ = [
    "braycurtis",
    "canberra",
    "cdist",
    "chebyshev",
    "cityblock",
    "correlation",
    "cosine",
    "dice",
    "directed_hausdorff",
    "euclidean",
    "hamming",
    "is_valid_dm",
    "is_valid_y",
    "jaccard",
    "jensenshannon",
    "mahalanobis",
    "minkowski",
    "num_obs_dm",
    "num_obs_y",
    "pdist",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalsneath",
    "sqeuclidean",
    "squareform",
    "yule",
]


def _vector(x):
    a = real_array(x)
    if a.ndim != 1:
        raise ValueError("Expected a one-dimensional vector")
    return tuple(map(float, a._flat()))


def _weights(w, n):
    if w is None:
        return None
    w = _vector(w)
    if len(w) != n:
        raise ValueError("Weights must match the feature count")
    if any(v < 0 for v in w):
        raise ValueError("Weights must be nonnegative")
    return w


def _divide(a, b):
    if b:
        return a / b
    if not a or math.isnan(a):
        return math.nan
    return math.copysign(math.inf, a)


def _squared(u, v):
    delta = [a - b for a, b in zip(u, v)]
    return math.sumprod(delta, delta)


def _minkowski(p, w):
    if p <= 0:
        raise ValueError("p must be positive")
    if w is None:
        if p == 2:
            return math.dist
        if p == 1:
            return lambda u, v: sum((abs(a - b) for a, b in zip(u, v)), 0.0)
        if p == math.inf:
            return lambda u, v: max(
                (abs(a - b) for a, b in zip(u, v)), default=0.0
            )
        return lambda u, v: (
            sum(abs(a - b) ** p for a, b in zip(u, v)) ** (1 / p)
        )
    if p == math.inf:
        return lambda u, v: max(
            (abs(a - b) for a, b, c in zip(u, v, w) if c), default=0.0
        )
    if p == 2:
        factors = tuple(map(math.sqrt, w))
        return lambda u, v: math.hypot(
            *((a - b) * c for a, b, c in zip(u, v, factors))
        )
    return lambda u, v: (
        sum(c * abs(a - b) ** p for a, b, c in zip(u, v, w)) ** (1 / p)
    )


def _unit(row, w, centered):
    if centered:
        mean = (
            _divide(sum(row), len(row))
            if w is None
            else _divide(math.sumprod(row, w), sum(w))
        )
        row = tuple(v - mean for v in row)
    if w is not None:
        row = tuple(a * math.sqrt(c) for a, c in zip(row, w))
    norm = math.hypot(*row)
    if not norm:
        return None
    return tuple(a / norm for a in row)


def _angular(u, v):
    if u is None or v is None:
        return math.nan
    distance = 1 - math.sumprod(u, v)
    return min(max(distance, 0.0), 2.0)


def _metric(name, n, w=None, **kwargs):
    """Prepare a per-row transformation and a kernel shared by every pair."""
    weights = _weights(w, n)
    transform = None
    if name == "minkowski":
        kernel = _minkowski(kwargs.pop("p", 2), weights)
    elif name in ("euclidean", "cityblock", "chebyshev"):
        kernel = _minkowski(
            {"euclidean": 2, "cityblock": 1, "chebyshev": math.inf}[name],
            weights,
        )
    elif name == "sqeuclidean":
        if weights is None:
            kernel = _squared
        else:

            def kernel(u, v):
                return sum(c * (a - b) ** 2 for a, b, c in zip(u, v, weights))
    elif name in ("cosine", "correlation"):
        centered = name == "correlation" and kwargs.pop("centered", True)

        def transform(row):
            return _unit(row, weights, centered)

        kernel = _angular
    elif name in (
        "dice",
        "rogerstanimoto",
        "russellrao",
        "sokalsneath",
        "yule",
        "jaccard",
    ):
        transform, kernel = boolean_metric(name, n, weights)
    elif name == "jensenshannon":
        if w is not None:
            raise TypeError("Jensen-Shannon distances do not accept weights")
        transform, kernel = normalize, js_distance
    elif name in ("canberra", "braycurtis", "hamming"):
        if weights is None:
            weights = (1.0,) * n
        if name == "canberra":

            def kernel(u, v):
                return sum(
                    (
                        c * abs(a - b) / (abs(a) + abs(b))
                        for a, b, c in zip(u, v, weights)
                        if a or b
                    ),
                    0.0,
                )
        elif name == "braycurtis":

            def kernel(u, v):
                return _divide(
                    sum(c * abs(a - b) for a, b, c in zip(u, v, weights)),
                    sum(c * abs(a + b) for a, b, c in zip(u, v, weights)),
                )
        else:
            total = sum(weights)

            def kernel(u, v):
                return _divide(
                    sum(c for a, b, c in zip(u, v, weights) if a != b), total
                )
    else:
        raise ValueError(f"Unknown distance metric {name!r}")
    if kwargs:
        raise TypeError(
            f"Unexpected arguments for {name}: {', '.join(kwargs)}"
        )
    return transform, kernel


def _distance(name, u, v, w, **kwargs):
    a, b = _vector(u), _vector(v)
    if len(a) != len(b):
        raise ValueError("Vectors must have equal length")
    transform, kernel = _metric(name, len(a), w, **kwargs)
    if transform is not None:
        a, b = transform(a), transform(b)
    return kernel(a, b)


def euclidean(u, v, w=None):
    """Return the Euclidean distance between vectors."""
    return _distance("euclidean", u, v, w)


def sqeuclidean(u, v, w=None):
    """Return the squared Euclidean distance between vectors."""
    return _distance("sqeuclidean", u, v, w)


def cityblock(u, v, w=None):
    """Return the sum of absolute coordinate differences."""
    return _distance("cityblock", u, v, w)


def chebyshev(u, v, w=None):
    """Return the maximum difference among positively weighted coordinates."""
    return _distance("chebyshev", u, v, w)


def minkowski(u, v, p=2, w=None):
    """Return the weighted p-norm of the coordinate differences."""
    return _distance("minkowski", u, v, w, p=p)


def cosine(u, v, w=None):
    """Return one minus the cosine of the angle between two vectors."""
    return _distance("cosine", u, v, w)


def correlation(u, v, w=None, centered=True):
    """Return cosine distance after optional weighted centering."""
    return _distance("correlation", u, v, w, centered=centered)


def canberra(u, v, w=None):
    """Sum absolute differences relative to coordinate magnitudes."""
    return _distance("canberra", u, v, w)


def braycurtis(u, v, w=None):
    """Divide the weighted absolute difference by the absolute pair sums."""
    return _distance("braycurtis", u, v, w)


def hamming(u, v, w=None):
    """Return the weighted fraction of unequal coordinates."""
    return _distance("hamming", u, v, w)


def jaccard(u, v, w=None):
    """Compare Boolean support sets using weighted intersection and union."""
    return _distance("jaccard", u, v, w)


def dice(u, v, w=None):
    """Return Dice dissimilarity for Boolean features."""
    return _distance("dice", u, v, w)


def rogerstanimoto(u, v, w=None):
    """Return Rogers-Tanimoto dissimilarity for Boolean features."""
    return _distance("rogerstanimoto", u, v, w)


def russellrao(u, v, w=None):
    """Return Russell-Rao dissimilarity for Boolean features."""
    return _distance("russellrao", u, v, w)


def sokalsneath(u, v, w=None):
    """Return Sokal-Sneath dissimilarity for Boolean features."""
    value = _distance("sokalsneath", u, v, w)
    if math.isnan(value):
        raise ValueError("Sokal-Sneath requires a nonempty union")
    return value


def yule(u, v, w=None):
    """Return Yule dissimilarity for Boolean features."""
    return _distance("yule", u, v, w)


def seuclidean(u, v, V):
    """Return Euclidean distance scaled by the supplied feature variances."""
    a, b, w = _vector(u), _vector(v), _vector(V)
    if len(a) != len(b) or len(a) != len(w) or any(t <= 0 for t in w):
        raise ValueError("Expected matching vectors and positive variances")
    return math.hypot(*((x - y) / math.sqrt(t) for x, y, t in zip(a, b, w)))


def mahalanobis(u, v, VI):
    """Return Mahalanobis distance for a given inverse covariance."""
    a, b = _vector(u), _vector(v)
    matrix = real_array(VI)
    if len(a) != len(b) or matrix.shape != (len(a), len(a)):
        raise ValueError(
            "Expected matching vectors and square inverse covariance"
        )
    delta = [x - y for x, y in zip(a, b)]
    product = [math.sumprod(row, delta) for row in Vectors(matrix, 1)]
    value = math.sumprod(delta, product)
    return math.sqrt(value) if value >= 0 else math.nan


def _matrix(x):
    a = real_array(x)
    if a.ndim != 2:
        raise ValueError("Expected a two-dimensional array of observations")
    return a


def _pairs(x, y, metric, out, kwargs):
    a = _matrix(x)
    b = None if y is None else _matrix(y)
    m, n = a.shape
    if b is not None and b.shape[1] != n:
        raise ValueError(
            "Observation matrices must have the same number of columns"
        )
    shape = (m * (m - 1) // 2,) if b is None else (m, b.shape[0])
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.dtype != "float64"
        or out.shape != shape
        or not out._contiguous()
    ):
        raise ValueError(
            "out must be a contiguous float64 array of the result shape"
        )

    scaled = isinstance(metric, str) and metric.lower() in (
        "seuclidean",
        "mahalanobis",
    )
    if scaled:
        transform = None
    elif callable(metric):

        def transform(row):
            return floats(list(row), (n,))

        def kernel(u, v):
            return float(metric(u, v, **kwargs))
    else:
        transform, kernel = _metric(metric.lower(), n, **kwargs)

    def prepare(array):
        rows = Vectors(array.astype("float64", copy=False), 1)
        return list(rows if transform is None else map(transform, rows))

    left = prepare(a)
    right = [] if b is None else prepare(b)
    if scaled:
        combined, kernel = scaled_metric(
            metric.lower(), left + right, n, **kwargs
        )
        left, right = combined[:m], combined[m:]
    if b is None:
        values = (kernel(u, v) for u, v in combinations(left, 2))
    else:
        values = (kernel(u, v) for u in left for v in right)
    if out is None:
        return floats(list(values), shape)
    for i, value in enumerate(values, out._offset):
        out._data[i] = value
    return out


def pdist(X, metric="euclidean", *, out=None, **kwargs):
    """Compute each unordered pair once, in upper triangular row order."""
    return _pairs(X, None, metric, out, kwargs)


def cdist(XA, XB, metric="euclidean", *, out=None, **kwargs):
    """Compute distances from every row of XA to every row of XB."""
    if XB is None:
        raise ValueError("Expected a second observation matrix")
    return _pairs(XA, XB, metric, out, kwargs)


def squareform(X, force="no", checks=True):
    """Convert between a condensed distance vector and a symmetric matrix."""
    a = real_array(X)
    if force not in ("no", "tomatrix", "tovector"):
        raise ValueError("Invalid conversion direction")
    if a.ndim == 1 and force != "tovector":
        n = condensed_size(a.size)
        values = [a.dtype.type(0)] * (n * n)
        data = list(a._flat())
        start = 0
        for i in range(n - 1):
            stop = start + n - i - 1
            row = data[start:stop]
            values[i * n + i + 1 : (i + 1) * n] = row
            values[(i + 1) * n + i :: n] = row
            start = stop
        return _view(values, (n, n), a.dtype)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or force == "tomatrix":
        raise ValueError(
            "Expected a square distance matrix or condensed vector"
        )
    n = a.shape[0]
    values = []
    data = list(a._flat())
    for i in range(n):
        row = data[i * n + i + 1 : (i + 1) * n]
        if checks and (data[i * n + i] or row != data[(i + 1) * n + i :: n]):
            raise ValueError(
                "Distance matrix must be symmetric with zero diagonal"
            )
        values.extend(row)
    return _view(values, (len(values),), a.dtype)


def directed_hausdorff(u, v, rng=0, *, seed=None):
    """Return max-min Euclidean distance and the pair of attaining indices."""
    a, b = _matrix(u), _matrix(v)
    n, k = a.shape
    m, other = b.shape
    if not n or not m or not k or k != other:
        raise ValueError(
            "Expected nonempty point sets with matching dimensions"
        )
    if seed is not None:
        if rng != 0:
            raise TypeError("Pass rng or seed, not both")
        rng = seed
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)
    order = list(range(n))
    rng._random.shuffle(order)
    if k <= 6 and m >= 512 and n >= 128:
        # Many nearby points (especially identical sets) defeat early
        # rejection. Index the targets once for large low-dimensional data.
        from piko.science.spatial._kdtree import KDTree

        distances, indices = KDTree(b).query(a)
        i = max(order, key=distances._data.__getitem__)
        if indices._data[i] < m:
            return distances._data[i], i, indices._data[i]
    left, right = list(Vectors(a, 1)), list(Vectors(b, 1))
    if not all(map(math.isfinite, a._flat())) or not all(
        map(math.isfinite, b._flat())
    ):
        raise ValueError("Expected finite coordinates")
    targets = list(enumerate(right))
    rng._random.shuffle(targets)
    best = -1.0
    for i in order:
        point = left[i]
        nearest = math.inf
        index = targets[0][0]
        for j, q in targets:
            d = math.dist(point, q)
            if d <= best:
                break
            if d < nearest:
                nearest, index = d, j
        else:
            best, source, target = nearest, i, index
    return best, source, target
