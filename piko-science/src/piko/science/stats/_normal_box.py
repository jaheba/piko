"""Normal probabilities over rectangular regions."""

import math
from operator import index

from piko.science._special import _ndtr


def mass(low, high):
    """Normal mass between standardized endpoints, preserving the smaller tail."""
    if low > 0 and high > 0:
        return _ndtr(-low) - _ndtr(-high)
    return _ndtr(high) - _ndtr(low)


def _bivariate(a, b, c, d, rho):
    # Condition on the first coordinate and integrate the remaining
    # one-dimensional conditional mass. Split close to both transitions
    # at near-unit correlation, which an embedded rule could otherwise miss.
    from piko.science.integrate import quad

    if rho < 0:
        rho, c, d = -rho, -d, -c
    if rho >= 1:
        return max(0.0, mass(max(a, c), min(b, d)))
    if a == c == -math.inf and b == d == 0:
        return 0.25 + math.asin(rho) / math.tau
    sigma = math.sqrt((1 - rho) * (1 + rho))
    a, b = max(a, -39.0), min(b, 39.0)
    if b <= a:
        return 0.0
    cuts = [-16.0, -8.0, -4.0, 0.0, 4.0, 8.0, 16.0]
    if rho > 0.6:
        for bound in (c, d):
            if math.isfinite(bound):
                cuts.extend(
                    (bound + t * sigma) / rho for t in (-10, -4, 0, 4, 10)
                )

    def conditional(t):
        return math.exp(-0.5 * t * t) * mass(
            (c - rho * t) / sigma, (d - rho * t) / sigma
        )

    value, _ = quad(
        conditional,
        a,
        b,
        points=cuts,
        epsabs=1.0e-300,
        epsrel=5.0e-12,
        limit=120,
    )
    return min(1.0, value / math.sqrt(math.tau))


def _trivariate(corr, bounds):
    # Plackett's reduction (doi:10.1093/biomet/41.3-4.351). Leave
    # the most correlated pair unchanged, turning on the other two
    # correlations along a common sine path from independence.
    from piko.science.integrate import quad

    i, j, k = max(
        ((0, 1, 2), (1, 0, 2), (2, 0, 1)), key=lambda t: abs(corr[t[1]][t[2]])
    )
    p, q, r = corr[i][j], corr[i][k], corr[j][k]
    a, b = bounds[i]
    c, d = bounds[j]
    e, f = bounds[k]
    if abs(r) == 1.0:
        if r < 0:
            e, f = -f, -e
        if max(c, e) >= min(d, f):
            return 0.0
        return _bivariate(a, b, max(c, e), min(d, f), p)
    independent = mass(a, b) * _bivariate(c, d, e, f, r)
    base = (1 - r) * (1 + r)
    final = max(0.0, base * (1 - p) * (1 + p) - (q - p * r) ** 2)
    edges = []
    for first, second, interval, last in (
        (p, q, (c, d), (e, f)),
        (q, p, (e, f), (c, d)),
    ):
        if not first:
            continue
        corners = [
            (x, y, 1 if m == n else -1)
            for m, x in enumerate((a, b))
            for n, y in enumerate(interval)
            if math.isfinite(x) and math.isfinite(y)
        ]
        edges.append((first, second, corners, *last))

    def derivative(theta):
        t, ct = math.sin(theta), math.cos(theta)
        det = base * ct * ct + final * t * t
        total = 0.0
        for first, second, corners, lo, hi in edges:
            rho = first * t
            variance = ct * ct + t * t * (1 - first) * (1 + first)
            sd = math.sqrt(det / variance)
            coefficient = t * (second - first * r) / variance
            subtotal = 0.0
            for x, y, sign in corners:
                z = x - rho * y
                exponent = -0.5 * (y * y + z * z / variance)
                if exponent < -745:
                    continue
                mean = r * y + coefficient * z
                subtotal += (
                    sign
                    * math.exp(exponent)
                    * mass((lo - mean) / sd, (hi - mean) / sd)
                )
            total += first * subtotal / math.sqrt(variance)
        return total * ct / math.tau

    delta, _ = quad(
        derivative, 0.0, math.pi / 2, epsabs=2.0e-14, epsrel=1.0e-11, limit=100
    )
    return min(1.0, max(0.0, independent + delta))


class NormalBox:
    """Cache scales and correlations for repeated rectangle probabilities."""

    def __init__(self, covariance):
        d = len(covariance)
        self.scales = [math.sqrt(max(0.0, covariance[i][i])) for i in range(d)]
        self.corr = [[0.0] * d for _ in range(d)]
        for i, s in enumerate(self.scales):
            self.corr[i][i] = 1.0
            for j in range(i):
                t = self.scales[j]
                if s and t:
                    self.corr[i][j] = self.corr[j][i] = max(
                        -1.0, min(1.0, covariance[i][j] / s / t)
                    )

    def probability(
        self, low, high, rng, maxpts=None, abseps=1.0e-5, releps=1.0e-5
    ):
        sign = 1.0
        active = []
        bounds = []
        for i, (a, b, s) in enumerate(zip(low, high, self.scales)):
            if math.isnan(a) or math.isnan(b):
                return math.nan
            if a > b:
                a, b = b, a
                sign = -sign
            if not s:
                if not a <= 0 <= b:
                    return 0.0
                continue
            if a == b:
                return 0.0
            if a != -math.inf or b != math.inf:
                active.append(i)
                bounds.append((a / s, b / s))
        # Factor independent blocks before invoking any numerical rule.
        pending = set(range(len(active)))
        while pending:
            block = [pending.pop()]
            for i in block:
                row = self.corr[active[i]]
                linked = [j for j in pending if row[active[j]]]
                block.extend(linked)
                pending.difference_update(linked)
            if len(block) == 1:
                sign *= mass(*bounds[block[0]])
                continue
            indices = [active[j] for j in block]
            corr = [[self.corr[i][j] for j in indices] for i in indices]
            intervals = [bounds[j] for j in block]
            if len(block) == 2:
                sign *= _bivariate(*intervals[0], *intervals[1], corr[0][1])
            elif all(abs(x) == 1 for x in corr[0]):
                regions = [
                    (a, b) if r > 0 else (-b, -a)
                    for (a, b), r in zip(intervals, corr[0])
                ]
                sign *= max(
                    0.0,
                    mass(
                        max(a for a, b in regions), min(b for a, b in regions)
                    ),
                )
            elif len(block) == 3 and all(
                a == -math.inf and b == 0 for a, b in intervals
            ):
                # The trivariate orthant is determined by pairwise sign
                # correlations, since the odd moments vanish by symmetry.
                sign *= 0.125 + sum(
                    math.asin(corr[i][j]) for i, j in ((0, 1), (1, 2), (0, 2))
                ) / (2 * math.tau)
            elif len(block) == 3:
                sign *= _trivariate(corr, intervals)
            else:
                from piko.science.stats._normal_qmc import integrate

                limit = (
                    1000000 * len(block) if maxpts is None else index(maxpts)
                )
                sign *= integrate(corr, intervals, rng, limit, abseps, releps)
        return sign
