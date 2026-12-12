"""Elementwise operations and matrix products."""

import builtins
import cmath
import math
import operator
import warnings
from bisect import bisect_right

from piko.np._array import (
    _broadcast_shape,
    _result,
    _view,
    _write_out,
    asarray,
    ndarray,
)
from piko.np._dtype import _cast, _promote

_COMPARISONS = (
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
)


def _divide(x, y):
    if y:
        return x / y
    if isinstance(x, complex) or isinstance(y, complex):
        return complex(_divide(x.real, 0), _divide(x.imag, 0))
    if not x or math.isnan(x):
        return math.nan
    return math.copysign(math.inf, x * math.copysign(1, y))


def _float_power(x, y):
    try:
        return math.pow(x, y)
    except ValueError:
        return math.inf if x == 0 and y < 0 else math.nan
    except OverflowError:
        return -math.inf if x < 0 and y % 2 == 1 else math.inf


def _common_dtype(left, right, a, b):
    # Python scalars adapt to the precision of the other operand.
    for value, other in ((left, b), (right, a)):
        if type(value) is int and other.dtype != "bool":
            return other.dtype
        if type(value) is float and other.dtype.kind in "fc":
            return other.dtype
        if type(value) is complex and other.dtype.kind in "fc":
            return _promote(other.dtype, "complex64")
    return _promote(a.dtype, b.dtype)


def _apply(op, left, right):
    from piko.np import ma

    if ma.isMaskedArray(left) or ma.isMaskedArray(right):
        return ma._binary(op, left, right)

    # Compare string cells with Python values without truncating the other
    # operand to the array's fixed width.
    if (
        op in _COMPARISONS
        and isinstance(left, ndarray)
        and left.dtype.kind in "USO"
    ):
        a, b = left, asarray(right, dtype=object)
    else:
        a, b = asarray(left), asarray(right)
    shape = _broadcast_shape(a, b)
    if a.dtype.kind in "mM" or b.dtype.kind in "mM":
        from piko.np import _temporal

        return _temporal._binary(op, a, b, shape, op in _COMPARISONS)

    target = _common_dtype(left, right, a, b)
    if op in _COMPARISONS:
        target = "bool"
    elif target.startswith(("int", "uint")):
        # A Python scalar must fit before fixed-width arithmetic can wrap.
        for value in (left, right):
            if type(value) is int:
                _cast(target)(value)

    if target == "bool" and op in (
        operator.pow,
        operator.mod,
        operator.floordiv,
    ):
        target = "int8"
    if op in (operator.and_, operator.or_) and target.startswith("float"):
        # A signed integer and uint64 have no common integer dtype.
        raise TypeError(
            "bitwise operations require a common integer or Boolean dtype"
        )
    if op is operator.pow and target.startswith("float"):
        op = _float_power
    elif op is operator.truediv:
        op = _divide
        if not target.startswith(("float", "complex")):
            target = "float64"
    elif op in (operator.floordiv, operator.mod):
        if target.startswith("float"):
            zero = (
                _divide if op is operator.floordiv else lambda x, y: math.nan
            )
        else:
            zero = lambda x, y: 0
        operation = op
        op = lambda x, y: operation(x, y) if y else zero(x, y)
    elif op is operator.sub and target == "bool":
        raise TypeError("boolean subtraction is not supported")
    elif op is operator.pow and target.startswith(("int", "uint")):
        if any(x < 0 for x in b._flat()):
            raise ValueError(
                "integers cannot be raised to negative integer powers"
            )
        # Modular exponentiation bounds intermediate integers at the dtype width.
        modulus = 1 << int(target.lstrip("uint"))
        op = lambda x, y: pow(x, y, modulus)

    values = map(op, a._broadcast(shape), b._broadcast(shape))
    # Python float operations already produce doubles, including on overflow.
    if (
        shape
        and a.dtype == b.dtype == "float64"
        and op in (operator.add, operator.sub, operator.mul)
    ):
        return _view(list(values), shape, target)
    return _result(values, shape, target)


def _unary(func, a, *, predicate=False):
    from piko.np import ma

    if ma.isMaskedArray(a):
        data = ma.getdata(a)
        mask = ma.getmaskarray(a).copy()
        if data.dtype.kind != "c" and func is math.sqrt:
            mask |= data < 0
        if data.dtype.kind != "c" and func in (math.log, math.log10):
            mask |= data <= 0
        return ma.MaskedArray(_unary(func, data, predicate=predicate), mask)

    a = asarray(a)
    if a.dtype.kind == "c":
        func = getattr(cmath, func.__name__)
    if predicate:
        # isfinite and isnan already return booleans for every numeric dtype.
        if not a.ndim:
            return func(a.item())
        return _view(list(map(func, a._flat())), a.shape, "bool")
    target = _promote(a.dtype, "float16")

    def evaluate(x):
        try:
            return func(x)
        except ValueError:
            return (
                -math.inf
                if func in (math.log, math.log10) and x == 0
                else math.nan
            )
        except OverflowError:
            return math.inf

    return _result(map(evaluate, a._flat()), a.shape, target)


def sqrt(x):
    """Compute square roots elementwise.

    Negative real values yield NaN or are masked for masked inputs.
    """
    return _unary(math.sqrt, x)


def exp(x):
    """Compute the exponential of each element with base e."""
    return _unary(math.exp, x)


def log10(x):
    """Compute base-10 logarithms elementwise.

    Real zeros yield negative infinity.
    """
    return _unary(math.log10, x)


def log(x):
    """Compute natural logarithms elementwise.

    Real zeros yield negative infinity.
    """
    return _unary(math.log, x)


def sin(x):
    """Compute the sine of each angle in radians."""
    return _unary(math.sin, x)


def cos(x):
    """Compute the cosine of each angle in radians."""
    return _unary(math.cos, x)


def isnan(x):
    """Test for NaN in either component of each number."""
    return _unary(math.isnan, x, predicate=True)


def isfinite(x):
    """Test whether each value is finite, including both complex components."""
    return _unary(math.isfinite, x, predicate=True)


def abs(x):
    """Return absolute values or the magnitudes of complex numbers."""
    return builtins.abs(x if isinstance(x, ndarray) else asarray(x))


def round(a, decimals=0):
    """Round to the given decimal places, retaining the array dtype."""
    a = asarray(a)
    return _result(
        (builtins.round(x, decimals) for x in a._flat()), a.shape, a.dtype
    )


def clip(a, a_min, a_max):
    """Clamp values to the bounds. Pass None to omit either bound."""
    a = asarray(a)
    if a_min is not None:
        a = _apply(max, a, a_min)
    if a_max is not None:
        a = _apply(min, a, a_max)
    return a


def greater(x1, x2):
    """Test where x1 exceeds x2 after broadcasting."""
    return _apply(operator.gt, x1, x2)


_MISSING = object()


def where(condition, x=_MISSING, y=_MISSING, /):
    """Choose x for true entries and y for false ones after broadcasting.

    With only a condition, return the indices of true elements as in nonzero().
    """
    if x is _MISSING and y is _MISSING:
        from piko.np._indexing import nonzero

        return nonzero(condition)
    if x is _MISSING or y is _MISSING:
        raise ValueError("either both or neither of x and y must be given")
    mask = asarray(condition)
    a = asarray(x, dtype=object if x is None else None)
    b = asarray(y, dtype=object if y is None else None)
    target = _common_dtype(x, y, a, b)
    # Validate both scalar choices even if the mask selects only one of them.
    if target.startswith(("int", "uint")):
        for value in (x, y):
            if type(value) is int:
                _cast(target)(value)
    if target.startswith("float") and target != "float64":
        for value in (x, y):
            if (
                type(value) is float
                and math.isfinite(value)
                and math.isinf(_cast(target)(value))
            ):
                warnings.warn(
                    "overflow encountered in cast",
                    RuntimeWarning,
                    stacklevel=2,
                )
    shape = _broadcast_shape(mask, a, b)
    values = zip(
        mask._broadcast(shape), a._broadcast(shape), b._broadcast(shape)
    )
    selected = (v if keep else w for keep, v, w in values)
    if a.dtype == b.dtype:
        return _view(list(selected), shape, a.dtype)
    return _view(list(map(_cast(target), selected)), shape, target)


def matmul(x1, x2):
    """Multiply vectors or matrices, returning a scalar for two vectors."""
    a, b = asarray(x1), asarray(x2)
    if a.ndim not in (1, 2) or b.ndim not in (1, 2):
        raise ValueError("matmul requires vectors or matrices")
    if a.shape[-1] != b.shape[0]:
        raise ValueError("incompatible dimensions for matrix multiplication")

    rows = (a,) if a.ndim == 1 else a
    columns = (b,) if b.ndim == 1 else tuple(b.T)
    products = (
        sum(map(operator.mul, row._flat(), col._flat()))
        for row in rows
        for col in columns
    )
    return _result(
        products, a.shape[:-1] + b.shape[1:], _promote(a.dtype, b.dtype)
    )


def dot(a, b):
    """Compute a vector dot product, matrix product, or scalar multiple."""
    a, b = asarray(a), asarray(b)
    if not a.ndim or not b.ndim:
        return a * b
    return matmul(a, b)


def array_equal(a, b, equal_nan=False):
    """Test for equal shapes and values.

    Set equal_nan=True to match pairs of NaNs.
    """
    a, b = asarray(a), asarray(b)
    return a.shape == b.shape and builtins.all(
        x == y or (equal_nan and cmath.isnan(x) and cmath.isnan(y))
        for x, y in zip(a._flat(), b._flat())
    )


def mod(x, y):
    """Return elementwise remainders for broadcastable inputs."""
    return _apply(operator.mod, x, y)


def square(x):
    """Multiply each element by itself."""
    a = x if isinstance(x, ndarray) else asarray(x)
    return a * a


def _interpolate(t, x0, x1, y0, y1):
    # Evaluate from the opposite endpoint if the first expression combines
    # infinities of opposite signs. Equal endpoints define a constant.
    if y0 == y1:
        return y0
    slope = (y1 - y0) / (x1 - x0)
    value = y0 + slope * (t - x0)
    return y1 + slope * (t - x1) if math.isnan(value) else value


def interp(x, xp, fp, left=None, right=None, period=None):
    """Interpolate real or complex samples linearly.

    Outside the sample range, use the endpoint values unless left or right is
    supplied. A period wraps the coordinates and overrides both fill values.
    """
    x, xp, fp = asarray(x), asarray(xp), asarray(fp)
    if xp.ndim != 1 or fp.ndim != 1:
        raise ValueError("sample coordinates must be vectors")
    if x.dtype.kind == "c" or xp.dtype.kind == "c":
        raise TypeError("sample coordinates must be real")
    target = "complex128" if fp.dtype.kind == "c" else "float64"
    if period is not None:
        period = builtins.abs(period)
        if period == 0:
            raise ValueError("period must be nonzero")
    if xp.size != fp.size or (x.size and not xp.size):
        raise ValueError("invalid sample coordinates")
    if not x.size:
        return _view([], x.shape, target)

    xp, fp = list(map(float, xp._flat())), list(map(_cast(target), fp._flat()))
    if period is not None:
        # Sort wrapped coordinates together with their values. Extend each
        # edge by a sample from the adjacent cycle to interpolate the seam.
        pairs = sorted(
            zip((t % period for t in xp), fp), key=operator.itemgetter(0)
        )
        xp, fp = zip(*pairs)
        xp = (xp[-1] - period, *xp, xp[0] + period)
        fp = (fp[-1], *fp, fp[0])
        left = right = None

    def linear(t):
        if period is not None:
            t %= period
        if t < xp[0]:
            return fp[0] if left is None else left
        if t > xp[-1]:
            return fp[-1] if right is None else right
        if len(xp) == 1:
            return fp[0]
        if math.isnan(t):
            return math.nan
        j = min(bisect_right(xp, t), len(xp) - 1)
        if t == xp[j]:
            return fp[j]
        if t == xp[j - 1]:
            return fp[j - 1]
        a, b = fp[j - 1], fp[j]
        if target == "complex128":
            return complex(
                _interpolate(t, xp[j - 1], xp[j], a.real, b.real),
                _interpolate(t, xp[j - 1], xp[j], a.imag, b.imag),
            )
        return _interpolate(t, xp[j - 1], xp[j], a, b)

    return _result(map(linear, x._flat()), x.shape, target)


def invert(a, out=None):
    """Flip booleans or complement integer bits, optionally writing to out."""
    value = ~asarray(a)
    return _write_out(value, out)


def nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    """Replace NaNs and infinities, treating complex components independently.

    NaNs default to zero and infinities to finite limits. Use copy=False to
    update an existing array in place.
    """
    from piko.np import ma

    if ma.isMaskedArray(x):
        data = nan_to_num(x.data, copy, nan, posinf, neginf)
        if not copy and x.ndim:
            return x
        return ma.MaskedArray(data, ma.getmaskarray(x).copy())
    a = asarray(x)
    limits = {
        "float16": 65504.0,
        "float32": float.fromhex("0x1.fffffep127"),
        "float64": float.fromhex("0x1.fffffffffffffp1023"),
    }
    if a.dtype.kind not in "fc":
        if not a.ndim:
            return a[()]
        return a.copy() if copy else a
    component = {"complex64": "float32", "complex128": "float64"}.get(
        a.dtype, a.dtype
    )
    limit = limits[component]
    replacements = (
        nan,
        limit if posinf is None else posinf,
        -limit if neginf is None else neginf,
    )

    def replace(value, missing, positive, negative):
        if math.isnan(value):
            return missing
        if math.isinf(value):
            return positive if value > 0 else negative
        return value

    def convert(value, *values):
        # Replace real and imaginary parts independently and only once.
        if isinstance(value, complex):
            return complex(
                replace(value.real, *values), replace(value.imag, *values)
            )
        return replace(value, *values)

    choices = (asarray(v)._broadcast(a.shape) for v in replacements)
    result = _result(map(convert, a._flat(), *choices), a.shape, a.dtype)
    if not copy and hasattr(x, "shape") and hasattr(x, "__setitem__"):
        x[...] = result
        if a.ndim:
            return x
    return result
