"""Real-valued special functions and stable exponential reductions."""

import math
import sys
from functools import partial

from piko.np._array import _broadcast_shape
from piko.science import (
    _bessel,
    _carlson,
    _combinatorics,
    _elliptic,
    _kolmogorov,
    _zeta,
)
from piko.science import _special as _kernels
from piko.science._axis import Reduction, broadcast_view, floats, real_array
from piko.science._beta import beta_inverse
from piko.science._tails import beta_tail, gamma_inverse, gamma_tail

from piko import np

__all__ = [
    "beta",
    "betainc",
    "betaincc",
    "betainccinv",
    "betaincinv",
    "betaln",
    "binom",
    "comb",
    "digamma",
    "ellipe",
    "ellipeinc",
    "ellipj",
    "ellipk",
    "ellipkinc",
    "ellipkm1",
    "elliprc",
    "elliprd",
    "elliprf",
    "elliprg",
    "elliprj",
    "entr",
    "erf",
    "erfc",
    "erfcinv",
    "erfcx",
    "erfinv",
    "expit",
    "factorial",
    "factorial2",
    "factorialk",
    "gamma",
    "gammainc",
    "gammaincc",
    "gammainccinv",
    "gammaincinv",
    "gammaln",
    "gammasgn",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "j0",
    "j1",
    "k0",
    "k0e",
    "k1",
    "k1e",
    "kl_div",
    "kolmogi",
    "kolmogorov",
    "log_expit",
    "log_ndtr",
    "log_softmax",
    "loggamma",
    "logit",
    "logsumexp",
    "multigammaln",
    "ndtr",
    "ndtri",
    "ndtri_exp",
    "perm",
    "polygamma",
    "psi",
    "rel_entr",
    "rgamma",
    "smirnov",
    "smirnovi",
    "softmax",
    "stdtr",
    "stdtrit",
    "xlog1py",
    "xlogy",
    "y0",
    "y1",
    "zeta",
    "zetac",
]


def _check_output(shape, out):
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != shape
        or out.dtype.kind != "f"
    ):
        raise ValueError(
            "out must be a floating array matching the output shape"
        )


def _finish(data, shape, dtype, out):
    result = floats(data, shape, dtype)
    if out is None:
        return result if shape else result[()]
    _check_output(shape, out)
    out[...] = result
    return out


def _unary(func, x, out):
    if out is None and type(x) in (float, int):
        return func(x)
    a = real_array(x)
    return _finish(list(map(func, a._flat())), a.shape, a.dtype, out)


def _binary(func, x, y, out):
    if out is None and type(x) in (float, int) and type(y) in (float, int):
        return func(x, y)
    a, b = real_array(x), real_array(y)
    shape = _broadcast_shape(a, b)
    dtype = "float32" if a.dtype == b.dtype == "float32" else "float64"
    values = list(map(func, a._broadcast(shape), b._broadcast(shape)))
    return _finish(values, shape, dtype, out)


def digamma(x, /, out=None):
    """Return the logarithmic derivative of gamma."""
    return _unary(_zeta.digamma, x, out)


psi = digamma


def polygamma(n, x):
    """Return derivative n of digamma for nonnegative integer n."""
    return _binary(_zeta.polygamma, n, x, None)


def zeta(x, q=None, out=None):
    """Evaluate the Riemann zeta function or Hurwitz zeta with shift q."""
    if q is None:
        return _unary(_zeta.riemann, x, out)
    return _binary(_zeta.hurwitz, x, q, out)


def zetac(x, /, out=None):
    """Return Riemann zeta minus one, retaining small tails."""
    return _unary(partial(_zeta.riemann, subtract=True), x, out)


def loggamma(x, /, out=None):
    """Return the real principal log gamma for nonnegative arguments."""
    return _unary(_kernels._loggamma, x, out)


def rgamma(x, /, out=None):
    """Return reciprocal gamma, including zeros at its poles."""
    return _unary(_kernels._rgamma, x, out)


def multigammaln(a, d):
    """Return log multivariate gamma for positive integer dimension d."""
    if (
        not isinstance(d, (int, float))
        or not math.isfinite(d)
        or d < 1
        or d != int(d)
    ):
        raise ValueError("d must be a positive integer")
    d = int(d)
    x = real_array(a)
    if any(v <= (d - 1) * 0.5 for v in x._flat()):
        raise ValueError("a must exceed (d-1)/2")
    constant = d * (d - 1) * 0.25 * math.log(math.pi)
    result = [
        constant + math.fsum(_kernels._gammaln(v - j * 0.5) for j in range(d))
        for v in x._flat()
    ]
    return _finish(result, x.shape, "float64", None)


def beta(x1, x2, /, out=None):
    """Return the beta function of two real arguments."""
    return _binary(_combinatorics.beta, x1, x2, out)


def binom(x1, x2, /, out=None):
    """Return the generalized binomial coefficient."""
    return _binary(_combinatorics.binom, x1, x2, out)


def comb(N, k, *, exact=False, repetition=False):
    """Count unordered selections of size k from N objects."""
    if exact:
        return _combinatorics.exact_count(N, k, repetition=repetition)
    kernel = (
        _combinatorics.repeated if repetition else _combinatorics.combinations
    )
    return _binary(kernel, N, k, None)


def perm(N, k, exact=False):
    """Count ordered selections of size k without replacement."""
    if exact:
        return _combinatorics.exact_count(N, k, ordered=True)
    return _binary(_combinatorics.permutations, N, k, None)


def factorial(n, exact=False, extend="zero"):
    """Return n factorial, using gamma for noninteger real arguments."""
    return _combinatorics.factorial(n, 1, exact, extend, continuous=True)


def factorial2(n, exact=False, extend="zero"):
    """Return the product of every second positive integer down from n."""
    return _combinatorics.factorial(n, 2, exact, extend, continuous=False)


def factorialk(n, k, exact=False, extend="zero"):
    """Return the product of every kth positive integer down from n."""
    return _combinatorics.factorial(n, k, exact, extend, continuous=False)


def ellipk(m, /, out=None):
    """Compute the complete elliptic integral of the first kind."""
    return _unary(_elliptic.ellipk, m, out)


def ellipkm1(p, /, out=None):
    """Compute the first complete integral with complementary parameter p."""
    return _unary(_elliptic.ellipkm1, p, out)


def ellipe(x, /, out=None):
    """Compute the complete elliptic integral of the second kind."""
    return _unary(_elliptic.ellipe, x, out)


def ellipkinc(x1, x2, /, out=None):
    """Compute the incomplete first integral at an amplitude and parameter."""
    return _binary(_elliptic.ellipkinc, x1, x2, out)


def ellipeinc(x1, x2, /, out=None):
    """Compute the incomplete second integral at an amplitude and parameter."""
    return _binary(_elliptic.ellipeinc, x1, x2, out)


def elliprc(x1, x2, /, out=None):
    """Evaluate Carlson's degenerate symmetric integral RC."""
    return _binary(_carlson.rc, x1, x2, out)


def elliprf(x1, x2, x3, /, out=None):
    """Evaluate Carlson's symmetric first integral RF."""
    return _ternary(_carlson.rf, x1, x2, x3, out)


def elliprd(x1, x2, x3, /, out=None):
    """Evaluate Carlson's symmetric integral RD."""
    return _ternary(_carlson.rd, x1, x2, x3, out)


def elliprg(x1, x2, x3, /, out=None):
    """Evaluate Carlson's symmetric second integral RG."""
    return _ternary(_carlson.rg, x1, x2, x3, out)


def elliprj(x1, x2, x3, x4, /, out=None):
    """Evaluate Carlson's symmetric third integral RJ."""
    args = (x1, x2, x3, x4)
    if out is None and all(isinstance(v, (int, float)) for v in args):
        return _carlson.rj(*args)
    arrays = list(map(real_array, args))
    shape = _broadcast_shape(*arrays)
    dtype = (
        "float32" if all(a.dtype == "float32" for a in arrays) else "float64"
    )
    values = list(map(_carlson.rj, *(a._broadcast(shape) for a in arrays)))
    return _finish(values, shape, dtype, out)


def ellipj(x1, x2, /, *, out=None):
    """Return Jacobi sn, cn, dn and the unwrapped amplitude."""
    if (
        out is None
        and isinstance(x1, (float, int))
        and isinstance(x2, (float, int))
    ):
        return _elliptic.ellipj(x1, x2)
    a, b = real_array(x1), real_array(x2)
    shape = _broadcast_shape(a, b)
    dtype = "float32" if a.dtype == b.dtype == "float32" else "float64"
    if out is None:
        out = (None,) * 4
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Expected four output arrays")
    # Validate the entire tuple before changing any caller-owned arrays.
    for target in out:
        _check_output(shape, target)
    columns = ([], [], [], [])
    for values in map(
        _elliptic.ellipj, a._broadcast(shape), b._broadcast(shape)
    ):
        for column, x in zip(columns, values, strict=True):
            column.append(x)
    return tuple(
        _finish(column, shape, dtype, y)
        for column, y in zip(columns, out, strict=True)
    )


def j0(x, /, out=None):
    """Evaluate the Bessel function of the first kind of order 0."""
    return _unary(partial(_bessel.j, order=0), x, out)


def j1(x, /, out=None):
    """Evaluate the Bessel function of the first kind of order 1."""
    return _unary(partial(_bessel.j, order=1), x, out)


def y0(x, /, out=None):
    """Evaluate the Bessel function of the second kind of order 0."""
    return _unary(partial(_bessel.y, order=0), x, out)


def y1(x, /, out=None):
    """Evaluate the Bessel function of the second kind of order 1."""
    return _unary(partial(_bessel.y, order=1), x, out)


def i0(x, /, out=None):
    """Evaluate the modified Bessel function of the first kind of order 0."""
    return _unary(partial(_bessel.i, order=0, scaled=False), x, out)


def i1(x, /, out=None):
    """Evaluate the modified Bessel function of the first kind of order 1."""
    return _unary(partial(_bessel.i, order=1, scaled=False), x, out)


def i0e(x, /, out=None):
    """Evaluate the exponentially scaled modified Bessel function of the first kind of order 0."""
    return _unary(partial(_bessel.i, order=0, scaled=True), x, out)


def i1e(x, /, out=None):
    """Evaluate the exponentially scaled modified Bessel function of the first kind of order 1."""
    return _unary(partial(_bessel.i, order=1, scaled=True), x, out)


def k0(x, /, out=None):
    """Evaluate the modified Bessel function of the second kind of order 0."""
    return _unary(partial(_bessel.k, order=0, scaled=False), x, out)


def k1(x, /, out=None):
    """Evaluate the modified Bessel function of the second kind of order 1."""
    return _unary(partial(_bessel.k, order=1, scaled=False), x, out)


def k0e(x, /, out=None):
    """Evaluate the exponentially scaled modified Bessel function of the second kind of order 0."""
    return _unary(partial(_bessel.k, order=0, scaled=True), x, out)


def k1e(x, /, out=None):
    """Evaluate the exponentially scaled modified Bessel function of the second kind of order 1."""
    return _unary(partial(_bessel.k, order=1, scaled=True), x, out)


def expit(x, /, out=None):
    """Return the logistic sigmoid."""
    return _unary(_kernels._expit, x, out)


def log_expit(x, /, out=None):
    """Return the natural logarithm of the logistic sigmoid."""
    return _unary(_kernels._log_expit, x, out)


def logit(x, /, out=None):
    """Return the log odds of a probability."""
    return _unary(_kernels._logit, x, out)


def erf(x, /, out=None):
    """Return the error function."""
    return _unary(math.erf, x, out)


def erfc(x, /, out=None):
    """Return the complementary error function."""
    return _unary(math.erfc, x, out)


def erfinv(x, /, out=None):
    """Return the inverse error function."""
    return _unary(_kernels._erfinv, x, out)


def erfcinv(x, /, out=None):
    """Return the inverse complementary error function."""
    return _unary(_kernels._erfcinv, x, out)


def erfcx(x, /, out=None):
    """Return the scaled complementary error function."""
    return _unary(_kernels._erfcx, x, out)


def ndtr(x, /, out=None):
    """Return the standard normal cumulative probability."""
    return _unary(_kernels._ndtr, x, out)


def log_ndtr(x, /, out=None):
    """Return the logarithm of the standard normal cumulative probability."""
    return _unary(_kernels._log_ndtr, x, out)


def ndtri(x, /, out=None):
    """Return the standard normal quantile."""
    return _unary(_kernels._ndtri, x, out)


def ndtri_exp(x, /, out=None):
    """Return the normal quantile from a log probability."""
    return _unary(_kernels._ndtri_exp, x, out)


def gamma(x, /, out=None):
    """Return the gamma function."""
    return _unary(_kernels._gamma, x, out)


def gammaln(x, /, out=None):
    """Return the natural logarithm of the absolute gamma function."""
    return _unary(_kernels._gammaln, x, out)


def gammasgn(x, /, out=None):
    """Return the sign of the gamma function."""
    return _unary(_kernels._gammasgn, x, out)


def entr(x, /, out=None):
    """Return the elementwise entropy contribution."""
    return _unary(_kernels._entr, x, out)


def xlogy(x1, x2, /, out=None):
    """Return the product x log(y), with a zero limit for x equal to zero."""
    return _binary(_kernels._xlogy, x1, x2, out)


def xlog1py(x1, x2, /, out=None):
    """Return the product x log(1+y), with a zero limit for x equal to zero."""
    return _binary(_kernels._xlog1py, x1, x2, out)


def rel_entr(x1, x2, /, out=None):
    """Return the relative entropy contribution."""
    return _binary(_kernels._rel_entr, x1, x2, out)


def kl_div(x1, x2, /, out=None):
    """Return the generalized Kullback-Leibler divergence contribution."""
    return _binary(_kernels._kl_div, x1, x2, out)


def stdtr(x1, x2, /, out=None):
    """Return the Student cumulative probability given degrees of freedom and a value."""
    return _binary(_kernels._stdtr, x1, x2, out)


def stdtrit(x1, x2, /, out=None):
    """Return the Student quantile given degrees of freedom and a probability."""
    return _binary(_kernels._stdtrit, x1, x2, out)


def _normalize(row, log):
    if not row:
        raise ValueError("Cannot normalize an empty sample")
    maximum = max(row)
    if not math.isfinite(maximum):
        if log and maximum == math.inf:
            return [math.nan if v == math.inf else -math.inf for v in row]
        return [math.nan] * len(row)
    shifted = [v - maximum for v in row]
    exponentials = list(map(math.exp, shifted))
    total = sum(exponentials)
    if log:
        log_total = math.log(total)
        return [v - log_total for v in shifted]
    return [v / total for v in exponentials]


def softmax(x, axis=None):
    """Normalize exponentials to sum to one over the selected axis."""
    return Reduction(real_array(x), axis).transform(
        lambda row: _normalize(row, False)
    )


def log_softmax(x, axis=None):
    """Return log probabilities without underflowing tiny probabilities."""
    return Reduction(real_array(x), axis).transform(
        lambda row: _normalize(row, True)
    )


def _log_sum(row, weights):
    if not row:
        # SciPy 1.18 reports the sign of the empty reduction's -inf.
        return -math.inf, -1.0
    if weights is None:
        maximum = max(row, default=-math.inf)
    else:
        maximum = max(
            (x for x, w in zip(row, weights) if w), default=-math.inf
        )
    if math.isnan(maximum):
        return math.nan, math.nan
    if maximum == -math.inf:
        # When all terms vanish the unshifted fallback includes zero
        # weights, so a zero times an overflowing exponential is NaN.
        if any(math.isnan(x) or x > math.log(sys.float_info.max) for x in row):
            return math.nan, math.nan
        if weights is not None and not all(map(math.isfinite, weights)):
            return math.nan, math.nan
        return -math.inf, 0.0
    if maximum == math.inf:
        if weights is None:
            return (
                (math.nan, math.nan)
                if any(map(math.isnan, row))
                else (math.inf, 1.0)
            )
        positive = negative = False
        for x, w in zip(row, weights):
            if not w:
                continue
            if math.isnan(x) or math.isnan(w):
                return math.nan, math.nan
            if x == math.inf:
                positive |= w > 0
                negative |= w < 0
        if positive and negative:
            return math.nan, math.nan
        return math.inf, 1.0 if positive else -1.0
    if weights is None:
        # Keep the largest term out of the sum so log1p preserves tiny
        # corrections, e.g. logsumexp([0, -50]).
        i = row.index(maximum)
        remainder = sum(math.exp(x - maximum) for x in row[:i]) + sum(
            math.exp(x - maximum) for x in row[i + 1 :]
        )
        value = maximum + math.log1p(remainder)
        return value, math.nan if math.isnan(value) else 1.0
    # Split off the terms at the maximum so a tiny correction survives
    # adding it to a unit weight. Near cancellation, use the direct sum.
    leading = sum(w for x, w in zip(row, weights) if x == maximum)
    remainder = sum(
        w * math.exp(x - maximum)
        for x, w in zip(row, weights)
        if w and x != maximum
    )
    if leading and abs(remainder) < 0.5 * abs(leading):
        correction = math.log1p(remainder / leading)
        return maximum + math.log(abs(leading)) + correction, math.copysign(
            1.0, leading
        )
    total = leading + remainder
    if not total:
        # SciPy falls back to the unshifted sum for exact cancellation.
        # Opposite terms outside the exponential range produce inf - inf.
        if maximum > math.log(sys.float_info.max):
            return math.nan, math.nan
        return -math.inf, 0.0
    if math.isnan(total):
        return math.nan, math.nan
    return maximum + math.log(abs(total)), math.copysign(1.0, total)


def logsumexp(a, axis=None, b=None, keepdims=False, return_sign=False):
    """Compute the log of a weighted exponential sum, optionally with its sign."""
    a = real_array(a)
    if b is not None:
        b = real_array(b)
        shape = _broadcast_shape(a, b)
        a = broadcast_view(a, shape)
        weights = iter(Reduction(broadcast_view(b, shape), axis))
    vectors = Reduction(a, axis)
    logs, signs = [], []
    for row in vectors:
        value, sign = _log_sum(row, None if b is None else next(weights))
        logs.append(value if return_sign or sign >= 0 or not row else math.nan)
        if return_sign:
            signs.append(sign)
    result = vectors.reduced(logs, keepdims)
    if return_sign:
        return result, vectors.reduced(signs, keepdims)
    return result


def _ternary(func, x, y, z, out):
    if out is None and all(isinstance(v, (int, float)) for v in (x, y, z)):
        return func(x, y, z)
    a, b, c = real_array(x), real_array(y), real_array(z)
    shape = _broadcast_shape(a, b, c)
    dtype = (
        "float32" if a.dtype == b.dtype == c.dtype == "float32" else "float64"
    )
    values = list(
        map(
            func, a._broadcast(shape), b._broadcast(shape), c._broadcast(shape)
        )
    )
    return _finish(values, shape, dtype, out)


def betainc(x1, x2, x3, /, out=None):
    """Evaluate the regularized incomplete beta function I_x(a,b)."""
    return _ternary(beta_tail, x1, x2, x3, out)


def betaincc(x1, x2, x3, /, out=None):
    """Evaluate the complementary regularized incomplete beta function."""
    return _ternary(partial(beta_tail, upper=True), x1, x2, x3, out)


def betaincinv(x1, x2, x3, /, out=None):
    """Invert the regularized lower incomplete beta function."""
    return _ternary(beta_inverse, x1, x2, x3, out)


def betainccinv(x1, x2, x3, /, out=None):
    """Invert the regularized upper incomplete beta function."""
    return _ternary(partial(beta_inverse, upper=True), x1, x2, x3, out)


def betaln(x1, x2, /, out=None):
    """Return the logarithm of the absolute beta function."""
    return _binary(_combinatorics.betaln, x1, x2, out)


def gammaincinv(x1, x2, /, out=None):
    """Invert the regularized lower incomplete gamma function."""
    return _binary(gamma_inverse, x1, x2, out)


def gammainccinv(x1, x2, /, out=None):
    """Invert the regularized upper incomplete gamma function."""
    return _binary(partial(gamma_inverse, upper=True), x1, x2, out)


def gammainc(x1, x2, /, out=None):
    """Evaluate the regularized lower incomplete gamma function."""
    return _binary(gamma_tail, x1, x2, out)


def gammaincc(x1, x2, /, out=None):
    """Evaluate the regularized upper incomplete gamma function."""
    return _binary(partial(gamma_tail, upper=True), x1, x2, out)


def kolmogorov(y, /, out=None):
    """Evaluate the limiting two-sided Kolmogorov survival probability."""
    return _unary(_kolmogorov.kolmogorov, y, out)


def kolmogi(p, /, out=None):
    """Invert the limiting Kolmogorov survival probability."""
    return _unary(_kolmogorov.kolmogi, p, out)


def smirnov(n, d, /, out=None):
    """Evaluate the one-sided Smirnov survival probability."""
    return _binary(_kolmogorov.smirnov, n, d, out)


def smirnovi(n, p, /, out=None):
    """Invert the one-sided Smirnov survival probability."""
    return _binary(_kolmogorov.smirnovi, n, p, out)
