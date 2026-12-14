"""Weighted natural cubic smoothing splines and generalized cross-validation."""

import math
from itertools import pairwise

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science.interpolate._bspline import _raw
from piko.science.interpolate._fit import _inputs, _interpolate
from piko.science.linalg._banded import _eliminate
from piko.science.linalg._matrix import LinAlgError


class _Penalty:
    """Three nonzero diagonals per column of the divided-difference matrix Q."""

    def __init__(self, x, w):
        self.w = w
        self.n = len(x)
        h = [b - a for a, b in pairwise(x)]
        inv = [1.0 / v for v in h]
        self.q = [(a, -a - b, b) for a, b in pairwise(inv)]
        # For a natural cubic with interior second derivatives m and
        # fitted values f, R m = Q.T f and integral(f''**2) = m.T R m.
        self.r = [(a + b) / 3 for a, b in pairwise(h)]
        self.off = [v / 6 for v in h[1:-1]]

    def fit(self, columns, lam):
        if lam == 0.0:
            return columns
        # Interleave f and z=sqrt(lam)*m in the symmetric system
        #       W f + sqrt(lam) Q z = W y
        #       sqrt(lam) Q.T f - R z = 0.
        # This avoids squaring the condition number and subtracting a
        # potentially large correction from y for the final fit.
        n = self.n
        width = 2 * n - 2
        bands = [[0.0] * width for _ in range(7)]
        sites = [0] + list(range(1, width, 2))
        for i, j in enumerate(sites):
            bands[3][j] = self.w[i]
        scale = math.sqrt(lam)
        for i, row in enumerate(self.q):
            j = 2 * i + 2
            bands[3][j] = -self.r[i]
            if i:
                bands[5][j - 2] = bands[1][j] = -self.off[i - 1]
            for p, v in enumerate(row):
                col = sites[i + p]
                bands[3 + j - col][col] = bands[3 + col - j][j] = scale * v
        rhs = []
        for column in columns:
            data = [0.0] * width
            for i, j in enumerate(sites):
                data[j] = column[i] * self.w[i]
            rhs.append(data)
        _eliminate(bands, 3, 3, rhs)
        return [[data[j] for j in sites] for data in rhs]

    def _gram(self):
        # B = Q.T W^-1 Q is pentadiagonal.
        main, first, second = [], [], []
        for i, (a, b, c) in enumerate(self.q):
            main.append(
                a * a / self.w[i]
                + b * b / self.w[i + 1]
                + c * c / self.w[i + 2]
            )
            if i:
                _, u, v = self.q[i - 1]
                first.append(a * u / self.w[i] + b * v / self.w[i + 1])
            if i > 1:
                second.append(a * self.q[i - 2][2] / self.w[i])
        return main, first, second

    def gcv(self, y):
        from piko.science.optimize._scalar import minimize_scalar

        gram = self._gram()
        slopes = [(b - a) * row[0] for (a, b), row in zip(pairwise(y), self.q)]
        slopes.append((y[-1] - y[-2]) * self.q[-1][2])
        rhs = [b - a for a, b in pairwise(slopes)]
        if not any(rhs):
            return 0.0

        def score(lam):
            # Eliminate f. The residual is lam W^-1 Q m and the trace of
            # the residual operator is lam trace((R+lam B)^-1 B). Cancel
            # lam before division so nearly interpolating fits remain stable.
            main, first, second = gram
            d = [r + lam * b for r, b in zip(self.r, main)]
            e = [r + lam * b for r, b in zip(self.off, first)]
            f = [lam * b for b in second]
            m = rhs.copy()
            _solve(d, e, f, m)
            trace = _trace(d, e, f, gram, self.r, self.off, lam)
            residual = [0.0] * self.n
            for i, (a, b, c) in enumerate(self.q):
                value = m[i]
                residual[i] += a * value
                residual[i + 1] += b * value
                residual[i + 2] += c * value
            return (
                sum((v / w) ** 2 for v, w in zip(residual, self.w)) / trace**2
            )

        # On tightly spaced sites the roughness term grows as h^-3.
        # A linear search can then start on an almost flat least-squares
        # line and its absolute tolerance can exceed the optimal penalty.
        # Use log coordinates in this regime. Skip numerically singular
        # trial systems without losing the well-scaled part of the search.
        transition = min(r / v for r, v in zip(self.r, gram[0]))
        if not 0.0 < transition < math.inf:
            raise LinAlgError(
                "Rescale the sample coordinates for automatic smoothing"
            )
        if transition * 1.0e12 < self.n:

            def log_score(log_lam):
                try:
                    return score(math.exp(log_lam))
                except LinAlgError:
                    return math.inf

            # The objective can have an interpolation minimum and a
            # second, smoother minimum. Bracket before refining locally.
            lo = math.log(transition) - 16.0
            hi = math.log(self.n)
            count = max(8, math.ceil((hi - lo) / 3.0))
            grid = [lo + (hi - lo) * i / count for i in range(count + 1)]
            best = min(range(count + 1), key=lambda i: log_score(grid[i]))
            bounds = grid[max(0, best - 1)], grid[min(count, best + 1)]
            fit = minimize_scalar(log_score, bounds=bounds, method="bounded")
            return math.exp(fit.x)

        return minimize_scalar(
            score, bounds=(0.0, float(self.n)), method="bounded"
        ).x


def _solve(d, e, f, b):
    # In-place LDL.T elimination. Retain the two off-diagonals of the
    # unit triangular factor for the inverse trace calculation.
    n = len(d)
    for i in range(n):
        if d[i] <= 0:
            raise LinAlgError("Ill-conditioned smoothing system")
        if i + 1 < n:
            u = e[i] / d[i]
            d[i + 1] -= u * e[i]
            b[i + 1] -= u * b[i]
            if i + 2 < n:
                v = f[i] / d[i]
                d[i + 2] -= v * f[i]
                e[i + 1] -= v * e[i]
                b[i + 2] -= v * b[i]
                f[i] = v
            e[i] = u
    for i in reversed(range(n)):
        b[i] /= d[i]
        if i + 1 < n:
            b[i] -= e[i] * b[i + 1]
        if i + 2 < n:
            b[i] -= f[i] * b[i + 2]


def _trace(d, e, f, gram, r, off, lam):
    # Selected inversion. For S=(L D L.T)^-1, L.T S = D^-1 L^-1
    # determines the diagonal and two entries to its right using only
    # the next 2-by-2 inverse block. No dense inverse is formed.
    main, first, second = gram
    n = len(d)
    a = b = c = 0.0
    trace_b = trace_r = 0.0
    for i in reversed(range(n)):
        u = e[i] if i + 1 < n else 0.0
        v = f[i] if i + 2 < n else 0.0
        s1 = -u * a - v * b
        s2 = -u * b - v * c
        diag = 1.0 / d[i] - u * s1 - v * s2
        trace_b += diag * main[i]
        trace_r += diag * r[i]
        if i + 1 < n:
            trace_b += 2 * s1 * first[i]
            trace_r += 2 * s1 * off[i]
        if i + 2 < n:
            trace_b += 2 * s2 * second[i]
        a, b, c = diag, s1, a
    # Choose the better-scaled identity at either end of the search.
    return (n - trace_r) / lam if trace_r < n * 0.5 else trace_b


def make_smoothing_spline(x, y, w=None, lam=None, *, axis=0):
    """Fit a natural cubic smoothing spline using positive observation weights."""
    x, y, _, axis = _inputs(x, real_array(y), 3, axis, True)
    n = len(x)
    if n < 5:
        raise ValueError("Smoothing requires at least five observations")
    if w is None:
        weights = [1.0] * n
    else:
        w = real_array(w)
        if w.shape != (n,) or not all(
            v > 0 and math.isfinite(v) for v in w._flat()
        ):
            raise ValueError(
                "Expected one positive finite weight per observation"
            )
        weights = list(map(float, w._flat()))
    if lam is not None and (not math.isfinite(lam) or lam < 0):
        raise ValueError("Expected a finite nonnegative smoothing parameter")
    penalty = _Penalty(x, weights)
    width = math.prod(y.shape[1:])
    data = _raw(y)
    columns = [data[j::width] for j in range(width)]
    if lam is None:
        fitted = [penalty.fit([col], penalty.gcv(col))[0] for col in columns]
    else:
        fitted = penalty.fit(columns, float(lam))
    values = [v for row in zip(*fitted) for v in row]
    t = [x[0]] * 3 + x + [x[-1]] * 3
    boundary = [(2, [0.0] * width)]
    return _interpolate(
        x, _view(values, y.shape, y.dtype), t, 3, axis, boundary, boundary
    )
