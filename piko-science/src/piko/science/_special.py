"""Scalar special-function kernels with IEEE boundary values."""

import math
from statistics import NormalDist

from piko.science._probability import student_isf, student_pvalue

_ROOT_TWO = math.sqrt(2)
_NORMAL = NormalDist()


def _expit(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    exp = math.exp(x)
    return exp / (1 + exp)


def _log_expit(x):
    return min(x, 0) - math.log1p(math.exp(-abs(x)))


def _logit(p):
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    if not 0 < p < 1:
        return math.nan
    if 0.25 < p < 0.75:
        delta = 2 * (p - 0.5)
        return math.log1p(delta) - math.log1p(-delta)
    return math.log(p) - math.log1p(-p)


def _ndtr(x):
    return 0.5 * math.erfc(-x / _ROOT_TWO)


def _log_ndtr(x):
    if x > 0:
        return math.log1p(-_ndtr(-x))
    if x >= -20:
        return math.log(_ndtr(x))
    if not math.isfinite(x):
        return x
    total = _mills_series(1 / x / x)
    return (
        -0.5 * x * x
        - math.log(-x)
        - 0.5 * math.log(2 * math.pi)
        + math.log(total)
    )


def _mills_series(inverse_square):
    # Scaled Gaussian tail expansion (DLMF 7.12.1).
    term = total = 1.0
    for i in range(1, 24):
        term *= -(2 * i - 1) * inverse_square
        total += term
        if abs(term) < 1e-17:
            break
    return total


def _erfcx(x):
    if x >= 10:
        return _mills_series(0.5 / x / x) / math.sqrt(math.pi) / x
    if x < -27:
        return math.inf
    try:
        return math.exp(x * x) * math.erfc(x)
    except OverflowError:
        return math.inf


def _ndtri_exp(y):
    if not y <= 0:
        return math.nan
    if y > -math.log(2):
        p = -math.expm1(y)
        x = -_ndtri(p)
        if 20 < x < math.inf:
            # One Newton step on log survival recovers lost quantile bits.
            # Form the residual before rounding the large quadratic term.
            mills = _mills_series(1 / x / x) / x
            residual = math.fma(-0.5 * x, x, -math.log(p)) + math.log(
                mills / math.sqrt(2 * math.pi)
            )
            x += residual * mills
        return x
    if y >= -700:
        return _ndtri(math.exp(y))
    if y == -math.inf:
        return -math.inf
    # Invert the log tail directly. Its derivative is the reciprocal
    # Mills ratio. Divide before multiplying for logs near -DBL_MAX.
    x = -math.sqrt(-y) * _ROOT_TWO
    if y < -1e20:
        return x
    for _ in range(3):
        x += (_log_ndtr(x) - y) / x * _mills_series(1 / x / x)
    return x


def _ndtri(p):
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    return _NORMAL.inv_cdf(p) if 0 < p < 1 else math.nan


def _erfinv(x):
    if abs(x) < 0.5:
        # Keep tiny inputs instead of rounding (1+x)/2 to one half.
        estimate = x * math.sqrt(math.pi) / 2
        for _ in range(4):
            estimate -= (
                (math.erf(estimate) - x)
                * math.sqrt(math.pi)
                / 2
                * math.exp(estimate * estimate)
            )
        return estimate
    return math.copysign(-_ndtri((1 - abs(x)) / 2) / _ROOT_TWO, x)


def _erfcinv(x):
    if 0.5 < x < 1.5:
        return _erfinv(1 - x)
    if x > 1:
        return _ndtri((2 - x) / 2) / _ROOT_TWO
    return -_ndtri(x / 2) / _ROOT_TWO


def _gammasgn(x):
    if x > 0:
        return 1.0
    if x == 0:
        return math.copysign(1.0, x)
    if not math.isfinite(x) or x == math.floor(x):
        return math.nan
    return -1.0 if math.floor(x) % 2 else 1.0


def _gamma(x):
    if x == 0:
        return math.copysign(math.inf, x)
    try:
        return math.gamma(x)
    except ValueError:
        return math.nan
    except OverflowError:
        return _gammasgn(x) * math.inf


def _gammaln(x):
    if x == -math.inf:
        return -math.inf
    try:
        return math.lgamma(x)
    except ValueError, OverflowError:
        return math.inf


def _loggamma(x):
    return _gammaln(x) if x >= 0 else math.nan


def _rgamma(x):
    if abs(x) < 1.0e-300:
        return x
    if x == -math.inf or (x < 0 and x == math.floor(x)):
        return 0.0
    if abs(x) <= 170:
        return 1 / math.gamma(x)
    try:
        return _gammasgn(x) * math.exp(-_gammaln(x))
    except OverflowError:
        return _gammasgn(x) * math.inf


def _entr(x):
    if x > 0:
        return -x * math.log(x)
    if x == 0:
        return 0.0
    return math.nan if math.isnan(x) else -math.inf


def _xlogy(x, y):
    if x == 0 and not math.isnan(y):
        return 0.0
    if y == 0:
        return x * (-math.inf)
    return x * math.log(y) if y > 0 else math.nan


def _xlog1py(x, y):
    if x == 0 and not math.isnan(y):
        return 0.0
    if y == -1:
        return x * (-math.inf)
    return x * math.log1p(y) if y > -1 else math.nan


def _rel_entr(x, y):
    if math.isnan(x) or math.isnan(y):
        return math.nan
    if x == 0 and y >= 0:
        return 0.0
    if x <= 0 or y <= 0:
        return math.inf
    ratio = x / y
    if 0.5 < ratio < 2:
        return x * math.log1p((x - y) / y)
    if not ratio or math.isinf(ratio):
        return x * (math.log(x) - math.log(y))
    return x * math.log(ratio)


def _kl_div(x, y):
    if x < 0 or y < 0:
        return math.nan if math.isnan(x) or math.isnan(y) else math.inf
    return _rel_entr(x, y) - x + y


def _stdtr(df, t):
    return student_pvalue(t, df, "less")


def _stdtrit(df, p):
    return -student_isf(p, df) if 0 < p < 1 else math.nan
