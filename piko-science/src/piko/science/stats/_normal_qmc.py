"""Randomly shifted Halton integration of conditional Gaussian probabilities."""

import math

from piko.science._special import _ndtr, _ndtri
from piko.science.stats._normal_box import mass


def _order(corr, bounds):
    # A pivoted Cholesky factor. Prefer small conditional probabilities
    # early, so fewer later integration variables affect the integrand.
    # Estimate earlier coordinates by their truncated conditional means.
    n = len(corr)
    pending = list(range(n))
    columns = [[] for _ in pending]
    means = []
    rows = []
    while pending:
        best = math.inf
        chosen = None
        for i in pending:
            row = columns[i]
            var = 1 - math.sumprod(row, row)
            if var <= 1.0e-14:
                continue
            sd = math.sqrt(var)
            mu = math.sumprod(row, means)
            lo, hi = bounds[i]
            a, b = (lo - mu) / sd, (hi - mu) / sd
            p = mass(a, b)
            if p < best:
                chosen = i
                best = p
                pivot = sd
                left, right = a, b
        if chosen is None:
            rows.extend((columns[i], 0.0, *bounds[i]) for i in pending)
            break
        pending.remove(chosen)
        row = columns[chosen]
        rows.append((row, pivot, *bounds[chosen]))
        for i in pending:
            cross = corr[i][chosen] - math.sumprod(columns[i], row)
            columns[i].append(cross / pivot)
        if best > 1.0e-200:
            means.append(
                (math.exp(-0.5 * left * left) - math.exp(-0.5 * right * right))
                / (math.sqrt(math.tau) * best)
            )
        else:
            means.append(max(left, min(0.0, right)))
    return rows


def _primes(n):
    primes = []
    candidate = 2
    while len(primes) < n:
        if all(candidate % p for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def _radical(i, base):
    value = 0.0
    scale = 1.0
    while i:
        i, digit = divmod(i, base)
        scale /= base
        value += digit * scale
    return value


def _conditional(rows, point, offset):
    # Genz's separation of variables (doi:10.1080/10618600.1992.10477010).
    # At each step, draw from the truncated conditional normal by inverse
    # transformation. Fold the shifted coordinate to match the endpoints.
    weight = 1.0
    z = []
    for j, (row, sd, lo, hi) in enumerate(rows):
        mu = math.sumprod(row, z)
        if not sd:
            if not lo <= mu <= hi:
                return 0.0
            continue
        a, b = (lo - mu) / sd, (hi - mu) / sd
        reflect = a > 0
        if reflect:
            a, b = -b, -a
        low = _ndtr(a)
        probability = _ndtr(b) - low
        weight *= probability
        if not weight:
            return 0.0
        if j < len(point):
            u = abs(2 * ((point[j] + offset[j]) % 1.0) - 1.0)
            q = low + u * probability
            value = _ndtri(min(1.0 - 2.0**-53, max(5.0e-324, q)))
            z.append(-value if reflect else value)
    return weight


def integrate(corr, bounds, rng, limit, abseps, releps):
    """Estimate a box probability up to the supplied function call budget."""
    if limit < 1 or abseps < 0 or releps < 0:
        raise ValueError("Invalid normal integration budget or tolerance")
    rows = _order(corr, bounds)
    dimension = len(rows) - 1
    bases = _primes(dimension)
    repeats = min(8, limit)
    shifts = rng.random((repeats, dimension)).tolist()
    totals = [0.0] * repeats
    count = 0
    maximum = limit // repeats
    target = min(128, maximum)
    while True:
        for i in range(count, target):
            point = [_radical(i, base) for base in bases]
            for j, offset in enumerate(shifts):
                totals[j] += _conditional(rows, point, offset)
        count = target
        value = sum(totals) / repeats / count
        if count == maximum:
            return value
        variance = sum((v / count - value) ** 2 for v in totals) / (
            repeats * (repeats - 1)
        )
        if 3 * math.sqrt(variance) <= max(abseps, releps * value):
            return value
        target = min(maximum, count * 2)
