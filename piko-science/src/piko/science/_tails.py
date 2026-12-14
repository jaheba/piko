"""Regularized incomplete gamma and beta functions for real parameters."""

import math
from functools import lru_cache

from piko.science._probability import _beta_fraction
from piko.science._special import _erfcx, _ndtri

_HALF_LOG_TAU = math.log(math.tau) / 2


def _stirling(x):
    # Residual in log Gamma(x) after the leading Stirling terms, x >= 10.
    r = 1 / (x * x)
    return (
        1 / 12
        + r
        * (
            -1 / 360
            + r
            * (1 / 1260 + r * (-1 / 1680 + r * (1 / 1188 - r * 691 / 360360)))
        )
    ) / x


def _log1pmx(x):
    """Compute log(1+x)-x accurately near the origin."""
    if abs(x) > 0.05:
        return math.log1p(x) - x
    term = -x * x
    result = term / 2
    for k in range(3, 17):
        term *= -x
        result += term / k
    return result


@lru_cache(maxsize=256)
def log_beta(a, b):
    """Log beta for nonnegative parameters, avoiding large log-gamma differences."""
    if not (a >= 0 and b >= 0):
        return math.nan
    if not a or not b:
        return math.inf
    if a > b:
        a, b = b, a
    if math.isinf(b):
        return -math.inf
    if b < 10:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if a < 10:
        correction = a - (a + b - 0.5) * math.log1p(a / b)
        return (
            math.lgamma(a)
            - a * math.log(b)
            + correction
            + _stirling(b)
            - _stirling(a + b)
        )
    # Compute the ratio without forming an overflowing sum.
    fraction = a / (a + b) if math.isfinite(a + b) else (a / b) / (1 + a / b)
    return (
        (a - 0.5) * math.log(fraction)
        - b * math.log1p(a / b)
        - 0.5 * math.log(b)
        + _HALF_LOG_TAU
        + _stirling(a)
        + _stirling(b)
        - _stirling(a + b)
    )


def _beta_delta(a, b, x):
    # Recover the low bits lost in (a+b)*x-a near the mean.
    n = a + b
    error = (a - (n - b)) if a < b else (b - (n - a))
    return math.fma(n, x, -a) + error * x


@lru_cache(maxsize=128)
def _beta_coefficients(a, b):
    # Write the standardized density g as phi(z) sum c_k He_k(z),
    # where phi is the normal density and He_k are probabilists' Hermite
    # polynomials. Substituting into the beta differential equation
    # ((1 + linear*z - z²/n) g)' = -z g gives this four-term recurrence.
    n = a + b
    linear = ((b - a) / n) / math.sqrt(a * (b / n))
    inv = 1 / n
    c0, c1, c2, c3 = 0.0, 0.0, 1.0, 0.0
    coefficients = []
    for k in range(2, 41):
        c = (linear * (c1 + (k - 1) * c3) - inv * (c0 + (2 * k - 3) * c2)) / (
            k * (1 + (k - 1) * inv)
        )
        coefficients.append(c)
        c0, c1, c2, c3 = c1, c2, c3, c
    return tuple(coefficients)


def _central_beta(a, b, x, upper):
    # Restrict the expansion to the well-conditioned central region.
    width = math.sqrt(a * (b / (a + b)))
    z = _beta_delta(a, b, x) / width
    if abs(z) > 6:
        return None
    h0, h1 = 1.0, z
    correction = 0.0
    for k, c in enumerate(_beta_coefficients(a, b), 1):
        # Integrating phi He_k lowers its degree by one and changes sign.
        correction += c * h1
        h0, h1 = h1, z * h1 - k * h0
    correction *= math.exp(-0.5 * z * z) / math.sqrt(math.tau)
    if upper:
        return 0.5 * math.erfc(z / math.sqrt(2)) + correction
    return 0.5 * math.erfc(-z / math.sqrt(2)) - correction


def _scaled_beta(a, b, delta):
    """Beta density factor with delta = (a+b)*x-a supplied accurately."""
    total = a + b
    return (
        a * _log1pmx(delta / a)
        + b * _log1pmx(-delta / b)
        + 0.5 * math.log(a * b / total)
        - _HALF_LOG_TAU
        - _stirling(a)
        - _stirling(b)
        + _stirling(total)
    )


def beta_log_factor(a, b, x):
    """Return log(x(1-x) times the beta density) inside the support."""
    total = a + b
    if min(a, b) >= 10 and abs(total * x - a) < 0.5 * min(a, b):
        # Around the mode the linear terms in the two logarithms cancel.
        delta = _beta_delta(a, b, x)
        log_factor = _scaled_beta(a, b, delta)
    else:
        log_factor = a * math.log(x) + b * math.log1p(-x) - log_beta(a, b)
    return log_factor


def beta_tail(a, b, x, upper=False):
    """Evaluate the requested beta tail without subtracting small probabilities."""
    if (
        not (a >= 0 and b >= 0 and 0 <= x <= 1)
        or a == b == 0
        or a == b == math.inf
    ):
        return math.nan
    if x == 0 or x == 1:
        return float(1 - x if upper else x)
    if a == 0 or b == math.inf:
        return 0.0 if upper else 1.0
    if b == 0 or a == math.inf:
        return 1.0 if upper else 0.0
    if a == b and x == 0.5:
        return 0.5
    if b == 1:
        log_p = a * math.log(x)
        return -math.expm1(log_p) if upper else math.exp(log_p)
    if a == 1:
        log_q = b * math.log1p(-x)
        return math.exp(log_q) if upper else -math.expm1(log_q)
    if min(a, b) >= 1e4:
        central = _central_beta(a, b, x, upper)
        if central is not None:
            return central
    factor = math.exp(beta_log_factor(a, b, x))
    flip = x > (a + 1) / (a + b + 2)
    if flip:
        a, b, x = b, a, 1 - x
    value = factor * _beta_fraction(a, b, x) / a if factor else 0.0
    return 1 - value if upper != flip else value


def beta_log_tail(a, b, x, upper=False):
    """Evaluate small beta probabilities even below the exponential range."""
    value = beta_tail(a, b, x, upper)
    if value > 0.5:
        return math.log1p(-beta_tail(a, b, x, not upper))
    if value > 1e-280 or math.isnan(value):
        return math.log(value)
    if x == 0 or x == 1:
        return -math.inf
    factor = beta_log_factor(a, b, x)
    if upper:
        a, b, x = b, a, 1 - x
    return factor + math.log(_beta_fraction(a, b, x) / a)


def binomial_log_mass(k, n, p):
    """Return log P(X=k) inside the support without large factorials."""
    if p == 0 or p == 1:
        return 0.0 if k == n * p else -math.inf
    if k == 0:
        return n * math.log1p(-p)
    if k == n:
        return n * math.log(p)
    return beta_log_factor(k, n - k, p) - math.log(k * (n - k) / n)


def gamma_log_factor(a, x):
    """Logarithm of x times the standard gamma density at positive x."""
    if a >= 10 and 0.5 * a < x < 1.5 * a:
        return (
            a * _log1pmx((x - a) / a)
            + 0.5 * math.log(a)
            - _HALF_LOG_TAU
            - _stirling(a)
        )
    return a * math.log(x) - x - math.lgamma(a)


def _polynomial(x, coefficients):
    value = 0.0
    for coefficient in coefficients:
        value = value * x + coefficient
    return value


# Taylor coefficients in u, descending powers. Direct evaluation of
# c0 and c1 near zero would require subtracting singular terms.
_C0 = (
    -646245559 / 77598259200,
    514303 / 52254720,
    -7783 / 653184,
    81083 / 5443200,
    -589 / 30240,
    353 / 12960,
    -23 / 540,
    1 / 12,
    -1 / 3,
)
_C1 = (3253 / 1088640, -3733 / 1088640, 23 / 6048, -1 / 288, -1 / 540)


def _large_gamma(a, x, upper, *, log=False):
    # Uniform expansion about x=a (DLMF 8.12.3-9).
    root = math.sqrt(a)
    if not log and abs(x - a) > 40 * root:
        return float((x < a) == upper)
    u = (x - a) / a
    z = math.copysign(math.sqrt(-2 * _log1pmx(u)), u) * root
    c0 = _polynomial(u, _C0)
    c1 = _polynomial(u, _C1)
    scale = (c0 + c1 / a) / math.sqrt(math.tau) / root
    if log:
        # Only the small tail needs this fallback.
        leading = 0.5 * _erfcx(abs(z) / math.sqrt(2))
        return -0.5 * z * z + math.log(leading + (scale if upper else -scale))
    correction = math.exp(-0.5 * z * z) * scale
    if upper:
        return 0.5 * math.erfc(z / math.sqrt(2)) + correction
    return 0.5 * math.erfc(-z / math.sqrt(2)) - correction


# log Gamma(1+a) = -EulerGamma*a + sum((-a)^k zeta(k)/k, k>=2).
_LOG_GAMMA = (
    -0.1440498967688461,
    0.1695571769974082,
    -0.20738555102867398,
    math.pi**4 / 360,
    -0.40068563438653143,
    math.pi**2 / 12,
    -0.5772156649015329,
)


def _log_gamma_one_plus(a):
    if a >= 0.01:
        return math.lgamma(1 + a)
    return a * _polynomial(a, _LOG_GAMMA)


def _small_gamma(a, x, upper):
    # Expand exp(-t) in the defining integral. Separate the leading
    # term so small upper tails never require subtracting from one.
    log_scale = a * math.log(x) - _log_gamma_one_plus(a)
    term = 1.0
    rest = 0.0
    for k in range(1, 32):
        term *= -x / k
        rest += term / (a + k)
        if abs(term) < 1e-17:
            break
    scale = math.exp(log_scale)
    if upper:
        return -math.expm1(log_scale) - scale * a * rest
    return scale * (1 + a * rest)


def gamma_tail(a, x, upper=False):
    """Evaluate the regularized lower or upper incomplete gamma function."""
    if not (a >= 0 and x >= 0) or a == x == 0 or a == x == math.inf:
        return math.nan
    if not a or math.isinf(x):
        return 0.0 if upper else 1.0
    if not x or math.isinf(a):
        return 1.0 if upper else 0.0
    if a == 1:
        return math.exp(-x) if upper else -math.expm1(-x)
    if a == 0.5:
        return math.erfc(math.sqrt(x)) if upper else math.erf(math.sqrt(x))
    if a >= 1e6 or (a >= 50000 and abs(x - a) < 0.035 * a):
        return _large_gamma(a, x, upper)
    if a < 0.1 and x < a + 1:
        return _small_gamma(a, x, upper)
    ratio = _gamma_ratio(a, x)
    value = math.exp(gamma_log_factor(a, x)) * ratio
    return value if upper == (x >= a + 1) else 1 - value


def _gamma_ratio(a, x):
    # Tail divided by x times the density. Choose the side on which
    # the series or fraction converges rapidly.
    if x < a + 1:
        # Positive series for the lower tail (DLMF 8.7.1).
        term = total = 1.0
        for k in range(1, 100001):
            term *= x / (a + k)
            total += term
            if term <= total * 1e-16:
                return total / a
    else:
        # Upper-tail continued fraction, DLMF 8.9.2.
        offset = x - a + 1
        c = 1e300
        d = result = 1 / offset
        for k in range(1, 10001):
            coefficient = k * (a - k)
            offset += 2
            c = (offset + coefficient / c) or 1e-300
            d = 1 / ((offset + coefficient * d) or 1e-300)
            step = c * d
            result *= step
            if abs(step - 1) < 1e-15:
                return result
    raise ArithmeticError("Incomplete gamma evaluation failed to converge")


def gamma_log_tail(a, x, upper=False):
    """Preserve probabilities too small for an intermediate exponential."""
    value = gamma_tail(a, x, upper)
    if value > 0.5:
        return math.log1p(-gamma_tail(a, x, not upper))
    if value > 1e-280 or math.isnan(value):
        return math.log(value)
    if x == 0 or math.isinf(x) or a == 0 or math.isinf(a):
        return -math.inf
    if a >= 1e6 and abs(x - a) <= 0.05 * a:
        return _large_gamma(a, x, upper, log=True)
    return gamma_log_factor(a, x) + math.log(_gamma_ratio(a, x))


def _gamma_start(a, p, upper):
    # The first term of the lower-tail series gives the right scale
    # even when the solution is hundreds of orders below the mean.
    if a < 1 or (not upper and p < 0.1 and a < 1000):
        log_p = math.log1p(-p) if upper else math.log(p)
        log_x = (log_p + _log_gamma_one_plus(a)) / a
        if log_x < -1:
            return math.exp(log_x)
    if a < 1:
        return max(0.25, math.log(a) - math.log(p))
    # Wilson-Hilferty approximation around the bulk of the distribution.
    z = _ndtri(p)
    r = 1 - 1 / (9 * a) + (-z if upper else z) / (3 * math.sqrt(a))
    return a * max(0.1, r) ** 3


def gamma_inverse(a, p, upper=False):
    """Invert the smaller regularized gamma tail with safeguarded Newton steps."""
    if not (a >= 0 and 0 <= p <= 1):
        return math.nan
    if p == 0 or p == 1:
        return math.inf if (p == 0) == upper else 0.0
    if a == 0 or math.isinf(a):
        return math.nan
    if a == 1:
        return -math.log(p) if upper else -math.log1p(-p)
    if p > 0.5:
        upper = not upper
        p = 1 - p
    x = _gamma_start(a, p, upper)
    if x == 0:
        return 0.0
    target = math.log(p)
    lo = 0.0
    hi = math.inf
    for _ in range(100):
        value = gamma_log_tail(a, x, upper)
        if value == target:
            return x
        if (value > target) == upper:
            lo = x
        else:
            hi = x
        # The log tail is nearly linear in the extremes. Divide by the
        # scaled density to compute a relative step without 1/x overflow.
        log_ratio = value - gamma_log_factor(a, x)
        if log_ratio < 700:
            delta = (value - target) * math.exp(log_ratio)
            proposal = x * (1 + delta if upper else 1 - delta)
            if abs(delta) < 2e-15 or proposal == x:
                return x
            if lo < proposal < hi:
                x = proposal
                continue
        if hi == math.inf:
            x *= 2
        else:
            x = lo + (hi - lo) * 0.5
            if x == lo or x == hi:
                return x
    raise ArithmeticError("Inverse incomplete gamma failed to converge")
