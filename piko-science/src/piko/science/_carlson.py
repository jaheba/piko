"""Real Carlson symmetric integrals via duplication (DLMF 19.36)."""

import math


def _rf(x, y, z):
    while True:
        mean = (x + y + z) / 3
        a, b = (mean - x) / mean, (mean - y) / mean
        if max(abs(a), abs(b)) < 0.001:
            c = -a - b
            e2 = a * b - c * c
            e3 = a * b * c
            correction = e2 * (-0.1 + e2 / 24 - 3 * e3 / 44) + e3 / 14
            return (1 + correction) / math.sqrt(mean)
        u, v, w = math.sqrt(x), math.sqrt(y), math.sqrt(z)
        shift = u * (v + w) + v * w
        x, y, z = (x + shift) / 4, (y + shift) / 4, (z + shift) / 4


def _rc_roots(u, v):
    """RC(u²,v²), avoiding explicit squares for widely separated inputs."""
    if u == v:
        return 1 / u
    if u < v:
        t = math.sqrt((v - u) / v * (1 + u / v))
        return math.atan2(t, u / v) / t / v
    t = math.sqrt((u - v) / u * (1 + v / u))
    if t < 0.5:
        return math.atanh(t) / t / u
    return (math.log(u) - math.log(v) + math.log1p(t)) / t / u


def rc(x, y):
    if not (x >= 0 and y != 0) or math.isnan(y):
        return math.nan
    if math.isinf(x) or math.isinf(y):
        return 0.0
    if y < 0:
        # Principal value, DLMF 19.20. Scale both roots together.
        u, v = math.sqrt(x), math.sqrt(-y)
        h = math.hypot(u, v)
        return u / h * _rc_roots(h, v)
    return _rc_roots(math.sqrt(x), math.sqrt(y))


def _third(x, y, z, p):
    # RD is the specialization p=z. Its correction reduces to one
    # rational term instead of another symmetric integral.
    rd_case = p == z
    total, weight = 0.0, 1.0
    while True:
        mean = (x + y + z + 2 * p) / 5
        a, b, c = (mean - x) / mean, (mean - y) / mean, (mean - z) / mean
        if max(abs(a), abs(b), abs(c)) < 0.00005:
            # Cubic Taylor expansion of the five symmetric factors.
            # The linear power sum vanishes at the weighted mean.
            d = -(a + b + c) / 2
            s2 = a * a + b * b + c * c + 2 * d * d
            s3 = a * a * a + b * b * b + c * c * c + 2 * d * d * d
            value = (1 + 3 * s2 / 28 + s3 / 18) / math.sqrt(mean) / mean
            return 3 * total + weight * value
        u, v, w = math.sqrt(x), math.sqrt(y), math.sqrt(z)
        shift = u * (v + w) + v * w
        if rd_case:
            term = 1 / w / (z + shift)
        else:
            alpha = p * (u + v + w) + u * v * w
            beta = math.sqrt(p) * (p + shift)
            term = _rc_roots(alpha, beta)
        total += weight * term
        weight /= 4
        x, y, z, p = (
            (x + shift) / 4,
            (y + shift) / 4,
            (z + shift) / 4,
            (p + shift) / 4,
        )


def _scale(value):
    # Even exponents allow exact rescaling by half-integer powers.
    return math.frexp(value)[1] // 2


def _quarter_shift(x, y, z):
    # Apply one duplication before rescaling if the initial exponent
    # spread would lose small arguments. The products remain representable
    # since a square root halves the exponent range.
    u, v, w = math.sqrt(x) / 2, math.sqrt(y) / 2, math.sqrt(z) / 2
    return u * v + (u + v) * w


def _log_sum(a, b):
    if b > a:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _wide_rj(x, y, z, p):
    if max(z, abs(p)) < 1e-40:
        e = _scale(max(z, abs(p)))
        return _rescale(rj(*(math.ldexp(t, -2 * e) for t in (x, y, z, p))), e)
    if abs(p) > z * 1e40:
        # The omitted tail is O(sqrt(z/p)) relative to the integral.
        return 3 * rf(x, y, z) / p
    if p < 0:
        # Apply the principal value identity before normalizing. In
        # particular q and the RC arguments can have different scales.
        b = (z - y) * ((y - x) / (y - p))
        q = y + b
        rho = x / y * z
        tau = p / (y - p) * (z - y) * (1 - x / y) + p
        main = b * rj(x, y, z, q) if b else 0.0
        return (main + 3 * (rc(rho, tau) - rf(x, y, z))) / (y - p)

    shift = _quarter_shift(x, y, z)
    a, b, c, d = x / 4 + shift, y / 4 + shift, z / 4 + shift, p / 4 + shift
    # Form the two roots passed to RC logarithmically, then remove a
    # common exponential factor by homogeneity.
    log_p = math.log(p)
    alpha = log_p + math.log(math.sqrt(x) + math.sqrt(y) + math.sqrt(z))
    if x:
        alpha = _log_sum(alpha, (math.log(x) + math.log(y) + math.log(z)) / 2)
    beta = log_p / 2 + math.log(d) + math.log(4)
    if alpha - beta > 35:
        factor = alpha - beta + math.log(2)
    else:
        factor = _rc_roots(
            math.exp(alpha - max(alpha, beta)),
            math.exp(beta - max(alpha, beta)),
        )
    try:
        correction = math.exp(math.log(factor) - max(alpha, beta))
    except OverflowError:
        return math.inf
    return 3 * correction + rj(a, b, c, d) / 4


def rf(x, y, z):
    if not (x >= 0 and y >= 0 and z >= 0):
        return math.nan
    x, y, z = sorted((x, y, z))
    if not y:
        return math.inf
    if math.isinf(z):
        return 0.0
    if y < z * 1e-250:
        shift = _quarter_shift(x, y, z)
        return rf(x / 4 + shift, y / 4 + shift, z / 4 + shift)
    e = _scale(z)
    x, y, z = (math.ldexp(t, -2 * e) for t in (x, y, z))
    return math.ldexp(_rf(x, y, z), -e)


def rg(x, y, z):
    if not (x >= 0 and y >= 0 and z >= 0):
        return math.nan
    x, z, y = sorted((x, y, z))
    if not z or math.isinf(y):
        return math.sqrt(y) / 2
    # Putting the median last makes the two integral terms additive.
    e = _scale(y)
    x, y, z = (math.ldexp(t, -2 * e) for t in (x, y, z))
    if z < 1e-30:
        return math.ldexp(math.sqrt(y) / 2, e)
    result = (
        z * _rf(x, y, z)
        + (z - x) * (y - z) * _third(x, y, z, z) / 3
        + math.sqrt(x / z * y)
    )
    return math.ldexp(result, e - 1)


def _rescale(value, e):
    try:
        return math.ldexp(value, -3 * e)
    except OverflowError:
        return math.copysign(math.inf, value)


def rd(x, y, z):
    if not (x >= 0 and y >= 0 and z >= 0):
        return math.nan
    if not z or not (x or y):
        return math.inf
    biggest = max(x, y, z)
    if math.isinf(biggest):
        return 0.0
    if min(z, max(x, y)) < biggest * 1e-160:
        shift = _quarter_shift(x, y, z)
        q = z / 4 + shift
        return (
            0.75 / math.sqrt(z) / q + rd(x / 4 + shift, y / 4 + shift, q) / 4
        )
    e = _scale(biggest)
    x, y, z = (math.ldexp(t, -2 * e) for t in (x, y, z))
    return _rescale(_third(x, y, z, z), e)


def rj(x, y, z, p):
    if not (x >= 0 and y >= 0 and z >= 0) or p == 0 or math.isnan(p):
        return math.nan
    x, y, z = sorted((x, y, z))
    if not y:
        return math.inf
    if math.isinf(z) or math.isinf(p):
        return 0.0
    if min(abs(p), y) < max(z, abs(p)) * 1e-155:
        return _wide_rj(x, y, z, p)
    e = _scale(max(z, abs(p)))
    x, y, z, p = (math.ldexp(t, -2 * e) for t in (x, y, z, p))
    if not y or not p:
        return math.nan
    if p > 0:
        value = _third(x, y, z, p)
    else:
        # Principal value reduction to a positive fourth argument.
        b = (z - y) * ((y - x) / (y - p))
        q = y + b
        correction = rc(x / y * z, p * (q / y)) - _rf(x, y, z)
        value = (b * _third(x, y, z, q) + 3 * correction) / (y - p)
    return _rescale(value, e)
