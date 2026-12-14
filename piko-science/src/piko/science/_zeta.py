"""Real digamma, polygamma and zeta kernels."""

import math

# B_{2k}, for the asymptotic expansions DLMF 5.11.2 and 25.11.7.
_BERNOULLI = (
    1 / 6,
    -1 / 30,
    1 / 42,
    -1 / 30,
    5 / 66,
    -691 / 2730,
    7 / 6,
    -3617 / 510,
    43867 / 798,
    -174611 / 330,
)
_PSI = tuple(b / (2 * k) for k, b in enumerate(_BERNOULLI, 1))
_EM = tuple(b / math.factorial(2 * k) for k, b in enumerate(_BERNOULLI, 1))


# Coefficients (-1)^(k+1) zeta(k+1,root), rounded at 60 decimal digits.
_ROOT = (
    0.9676722454476212,
    -0.4427631689835921,
    0.258499760955651,
    -0.16394270544240652,
    0.10782405069126237,
    -0.07219956125645471,
    0.04880428816414311,
    -0.03316112647484736,
    0.022597648232218104,
    -0.01542476590494896,
    0.010538791616612175,
    -0.007204534386356869,
    0.004926781395729853,
)


def _root_series(t):
    poly = _ROOT[-1]
    for b in reversed(_ROOT[:-1]):
        poly = b + t * poly
    return poly


def digamma(x):
    """Logarithmic derivative of gamma by recurrence and reflection."""
    if x == 0:
        return -math.copysign(math.inf, x)
    if x < 0:
        if not math.isfinite(x) or x == math.floor(x):
            return math.nan
        # Reduce before multiplying by pi. Near half-integers the
        # complementary tangent also avoids subtracting two large angles.
        r = math.remainder(x, 1.0)
        cot = (
            1 / math.tan(math.pi * r)
            if abs(r) < 0.25
            else math.tan(math.pi * (math.copysign(0.5, r) - r))
        )
        return digamma(1 - x) - math.pi * cot
    if 1.4 <= x <= 1.52:
        # Taylor expansion around the positive zero. Retain the residual
        # beyond its nearest double, even for the adjacent floats.
        t = (x - 1.4616321449683622) - 9.549995429965698e-17
        return t * _root_series(t)
    terms = []
    while x < 10:
        terms.append(-1 / x)
        x += 1.0
    inv = 1 / x
    square = inv * inv
    poly = _PSI[-1]
    for b in reversed(_PSI[:-1]):
        poly = b + square * poly
    return math.fsum([math.log(x), -0.5 * inv, -square * poly, *terms])


def _power(q, s):
    try:
        return q ** (-s)
    except OverflowError:
        return math.inf


def _positive(s, q):
    # Euler-Maclaurin tail after a short direct sum. For large s the
    # series usually terminates before the first derivative is needed.
    first = _power(q, s)
    if math.isinf(first):
        return first
    terms = []
    # Keep s/q below 1/2 for the retained Bernoulli terms. When
    # q is large and s is larger, direct summation decays rapidly.
    while q < 16 or s > q * 0.5:
        if (
            q >= 2
            and s > 1
            and (not first or (terms and first <= 1e-17 * terms[0]))
        ):
            break
        terms.append(first)
        q += 1
        first = _power(q, s)
    else:
        integral = _power(q, s - 1) / (s - 1)
        terms.extend((integral, first * 0.5))
        factor = first * (s / q)
        for k, b in enumerate(_EM, 1):
            term = factor * b
            terms.append(term)
            if abs(term) < 1e-18 * abs(integral):
                break
            factor *= ((s + 2 * k - 1) / q) * ((s + 2 * k) / q)
    return math.fsum(terms)


def hurwitz(s, q):
    """Hurwitz zeta for real exponent above one."""
    if s == 1:
        return math.inf
    if not s > 1 or math.isnan(q):
        return math.nan
    if q <= 0:
        if q == -math.inf or q == math.floor(q):
            return math.inf
        if not math.isfinite(s) or s != math.floor(s):
            return math.nan
        # Split the series at zero. This also handles arbitrarily large
        # negative shifts without walking through all their terms.
        neg = math.ceil(q) - q
        f = 1 - neg
        tail = _positive(s, 1 - q)
        if s % 2 == 0:
            return _positive(s, f) + (_positive(s, neg) - tail)
        if neg == 0.5:
            return tail
        if abs(f - 0.5) < 1e-4:
            # Pair opposite terms around the half-integer to retain
            # their small difference for odd exponents.
            a = min(f, neg)
            delta = 2 * abs(neg - 0.5)
            b = a + delta
            pairs = []
            for j in range(12):
                pairs.append(
                    _power(a + j, s)
                    * -math.expm1(-s * math.log1p(delta / (a + j)))
                )
            remainder = _positive(s, a + 12) - _positive(s, b + 12)
            return math.copysign(math.fsum(pairs) + remainder, neg - f) + tail
        return (_positive(s, f) - _positive(s, neg)) + tail
    if q == math.inf:
        return 0.0
    if s == math.inf:
        return math.inf if q < 1 else 1.0 if q == 1 else 0.0
    return _positive(s, q)


def riemann(x, subtract=False):
    """Real Riemann zeta, optionally omitting the leading one."""
    if math.isnan(x) or x == -math.inf:
        return math.nan
    if x == 1:
        return math.inf
    if x >= 54 and not subtract:
        return 1.0
    if x >= 1076:
        return 0.0
    if x >= -0.5:
        return _positive(x, 2.0 if subtract else 1.0)
    # Functional equation. Reduce the argument of sin before scaling to
    # prevent loss of significance close to the negative even integers.
    r = math.remainder(x, 4.0)
    if abs(r) == 2 or not r:
        return -float(subtract)
    sine = math.sin(math.pi * 0.5 * min(abs(r), 2 - abs(r)))
    if x < -300:
        return math.copysign(math.inf, r)
    log_scale = math.fsum(
        [
            x * math.log(math.tau),
            -math.log(math.pi),
            math.lgamma(1 - x),
            math.log(sine),
        ]
    )
    try:
        value = math.exp(log_scale) * riemann(1 - x)
    except OverflowError:
        value = math.inf
    return math.copysign(value, r) - subtract


def polygamma(n, x):
    """Return the integer order derivative of digamma."""
    if n == 0:
        return digamma(x)
    if not n > 0 or not math.isfinite(n) or n != math.floor(n):
        return math.nan
    factor = math.gamma(n + 1) if n <= 170 else math.inf
    return (factor if n % 2 else -factor) * hurwitz(n + 1, x)
