"""Combinatorial kernels and real continuation of beta and binomial."""

import math
from operator import index

from piko.np._array import _view
from piko.science._axis import floats, real_array
from piko.science._special import _gamma, _gammasgn
from piko.science._tails import log_beta


def _sinpi(x):
    r = math.remainder(x, 2.0)
    return math.copysign(math.sin(math.pi * min(abs(r), 1 - abs(r))), r)


def _signed_beta(a, b):
    if a == -math.inf or b == -math.inf:
        return math.inf, 1.0
    if a > 0 and b > 0:
        if a == b == math.inf:
            return math.nan, 1.0
        return log_beta(a, b), 1.0
    if b <= 0 and b == math.floor(b):
        if a <= 0 and a == math.floor(a):
            return math.inf, (-1.0) ** (b % 2)
        a, b = b, a
    if a <= 0 and a == math.floor(a):
        if 0 < b <= -a and b == math.floor(b):
            # The two gamma poles cancel for positive integer b <= -a.
            return log_beta(b, 1 - a - b), (-1.0) ** (b % 2)
        return math.inf, 1.0
    if math.isnan(a) or math.isnan(b):
        return math.nan, 1.0
    if a > b:
        a, b = b, a
    if b == math.inf:
        return math.inf, _gammasgn(a)
    # Reflect negative arguments before taking gamma ratios so the
    # large, nearly equal factors stay inside the positive beta kernel.
    s = a + b
    first = _sinpi(a)
    if s > 0:
        value = (
            math.log(math.pi)
            - math.log(abs(first))
            - math.log(-a)
            - log_beta(-a, s)
        )
        return value, first
    sine = _sinpi(s)
    if not sine:
        return -math.inf, 1.0
    log_ratio = math.log(abs(sine)) - math.log(abs(first))
    sign = sine * first
    if b > 0:
        return log_ratio + log_beta(b, 1 - s), sign
    second = _sinpi(b)
    value = (
        log_ratio
        + math.log(math.pi)
        - math.log(abs(second))
        - math.log1p(-s)
        - log_beta(1 - a, 1 - b)
    )
    return value, sign * second


def _exp(x):
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def beta(a, b):
    value, sign = _signed_beta(a, b)
    return math.copysign(_exp(value), sign)


def betaln(a, b):
    return _signed_beta(a, b)[0]


def binom(n, k):
    """Generalized binomial, with gamma poles excluded from n."""
    if (
        math.isnan(n)
        or math.isnan(k)
        or n == -math.inf
        or (n < 0 and n == math.floor(n))
    ):
        return math.nan
    if k == 0 or k == n:
        return 1.0
    if not math.isfinite(k):
        return 0.0 if k < 0 else math.nan
    if n == math.inf:
        return math.inf if k > 0 else 0.0
    if k < 0 and k == math.floor(k):
        return 0.0
    if 0 < k < n:
        k = min(k, n - k)
    if 0 < k <= 64 and k == math.floor(k):
        if 0 <= n < 1.0e5 and n == math.floor(n):
            return float(math.comb(int(n), int(k)))
        return _small_binom(n, int(k))
    other = n - k + 1
    if other <= 0 and other == math.floor(other):
        return 0.0
    log, sign = _signed_beta(k, other)
    return math.copysign(_exp(-log - math.log(abs(k))), k * sign)


def _small_binom(n, k):
    value = 1.0
    for j in range(k):
        value *= (n - j) / (j + 1)
    return value


def combinations(n, k):
    return binom(n, k) if 0 <= k <= n else 0.0


def repeated(n, k):
    if k == 0 and n >= 0:
        return 1.0
    return binom(n + k - 1, k) if k >= 0 else 0.0


def permutations(n, k):
    if not 0 <= k <= n:
        return 0.0
    if k == 0:
        return 1.0
    if n == math.inf:
        return math.inf
    if k <= 170 and k == math.floor(k):
        return math.prod((n - j for j in range(int(k))), start=1.0)
    if k >= 171:
        return math.inf
    return _exp(math.lgamma(k) - log_beta(k, n - k + 1))


def exact_count(n, k, *, repetition=False, ordered=False):
    if not isinstance(n, (float, int)) or not isinstance(k, (float, int)):
        if not ordered:
            raise TypeError("Exact combinations require scalar inputs")
        n, k = real_array(n), real_array(k)
        if n.size != 1 or k.size != 1:
            raise ValueError("Exact permutations require scalar inputs")
        n, k = n.item(), k.item()
    if int(n) != n or int(k) != k:
        raise ValueError("Exact counts require integers")
    if n < 0 or k < 0:
        return 0
    if repetition and k:
        n = n + k - 1
    return (math.perm if ordered else math.comb)(int(n), int(k))


def _factorial(n):
    if n < 0:
        return 0.0
    return _gamma(n + 1.0)


def _stepped(n, k):
    if n < 0:
        return 0.0
    if not n:
        return 1.0
    # More than 170 factors already exceed double precision range.
    if (n - 1) // k >= 170 and k > 1:
        return math.inf
    return math.prod(range(n, 0, -k), start=1.0)


def _exact_values(values, k):
    # Share products between entries on each residue class. Carry the
    # largest computed factorial only, skipping absent intermediate keys.
    products = {}
    result = {}
    for n in sorted(set(values)):
        if n <= 0:
            result[n] = int(n == 0)
            continue
        r = n % k
        previous, value = products.get(r, (0, 1))
        value *= math.prod(range(n, previous, -k))
        products[r] = n, value
        result[n] = value
    return result


def factorial(n, k, exact, extend, *, continuous):
    if extend != "zero":
        raise NotImplementedError("Only extend='zero' is supported")
    try:
        k = index(k)
    except TypeError as e:
        raise ValueError("k must be a positive integer") from e
    if k < 1:
        raise ValueError("k must be a positive integer")
    if type(n) is int:
        if exact:
            if n < 0:
                return 0
            return math.factorial(n) if k == 1 else math.prod(range(n, 0, -k))
        return _factorial(n) if k == 1 else _stepped(n, k)
    a = real_array(n)
    if (exact or not continuous) and a.dtype.kind not in "iu":
        raise ValueError("Expected integer arguments")
    if exact:
        lookup = _exact_values(a._flat(), k)
        if not a.ndim:
            return lookup[a.item()]
        dtype = (
            "object"
            if max(lookup.values(), default=0) > 2**63 - 1
            else "int64"
        )
        return _view(list(map(lookup.__getitem__, a._flat())), a.shape, dtype)
    values = (
        list(map(_factorial, a._flat()))
        if k == 1
        else [_stepped(v, k) for v in a._flat()]
    )
    return floats(values, a.shape) if a.ndim else values[0]
