"""Jensen-Shannon distances of discrete probability distributions."""

import math

from piko.science._axis import paired_vectors


def normalize(row):
    total = sum(row)
    if not total:
        return None
    if math.isinf(total) and all(map(math.isfinite, row)):
        largest = max(row)
        row = [x / largest for x in row]
        total = sum(row)
    return tuple(v / total for v in row)


def _term(p, q):
    if p < 0 or q < 0:
        return math.inf
    if p == q:
        return 0.0
    total = p + q
    delta = (p - q) / total
    if abs(delta) < 0.01:
        # The linear terms of the two relative entropies cancel. Expand
        # their sum in even powers to retain small positive distances.
        t = delta * delta
        return total * t * (0.5 + t * (1 / 12 + t * (1 / 30 + t / 56)))
    a = p * math.log(2 * p / total) if p else 0.0
    b = q * math.log(2 * q / total) if q else 0.0
    return a + b


def js_distance(p, q):
    if p is None or q is None:
        return math.inf
    return math.sqrt(0.5 * sum(_term(a, b) for a, b in zip(p, q)))


def jensenshannon(p, q, base=None, *, axis=0, keepdims=False):
    """Measure Jensen-Shannon distance after normalizing each distribution."""
    a, b = paired_vectors(p, q, axis)
    scale = 1.0 if base is None else 1 / math.sqrt(math.log(base))
    result = []
    for x, y in zip(a, b, strict=True):
        u, v = normalize(x), normalize(y)
        result.append(
            js_distance(u, v) * scale
            if u is not None and v is not None
            else math.nan
        )
    return a.reduced(result, keepdims)
