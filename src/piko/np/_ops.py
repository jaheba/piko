"""Elementwise operations and matrix products."""

import builtins
import math
import operator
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
        if type(value) is float and other.dtype.startswith("float"):
            return other.dtype
    return _promote(a.dtype, b.dtype)


def _apply(op, left, right):
    from piko.np import ma

    if ma.isMaskedArray(left) or ma.isMaskedArray(right):
        return ma._binary(op, left, right)

    a, b = asarray(left), asarray(right)
    shape = _broadcast_shape(a, b)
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
        if not target.startswith("float"):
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
    elif op is operator.pow:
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
        if func is math.sqrt:
            mask |= data < 0
        if func in (math.log, math.log10):
            mask |= data <= 0
        return ma.MaskedArray(_unary(func, data, predicate=predicate), mask)

    a = asarray(a)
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
    return _unary(math.sqrt, x)


def exp(x):
    return _unary(math.exp, x)


def log10(x):
    return _unary(math.log10, x)


def log(x):
    return _unary(math.log, x)


def sin(x):
    return _unary(math.sin, x)


def cos(x):
    return _unary(math.cos, x)


def isnan(x):
    return _unary(math.isnan, x, predicate=True)


def isfinite(x):
    return _unary(math.isfinite, x, predicate=True)


def abs(x):
    return builtins.abs(x if isinstance(x, ndarray) else asarray(x))


def round(a, decimals=0):
    a = asarray(a)
    return _result(
        (builtins.round(x, decimals) for x in a._flat()), a.shape, a.dtype
    )


def clip(a, a_min, a_max):
    a = asarray(a)
    if a_min is not None:
        a = _apply(max, a, a_min)
    if a_max is not None:
        a = _apply(min, a, a_max)
    return a


def greater(x1, x2):
    return _apply(operator.gt, x1, x2)


def where(condition, x=None, y=None):
    if x is None and y is None:
        from piko.np._indexing import nonzero

        return nonzero(condition)
    mask, a, b = asarray(condition), asarray(x), asarray(y)
    shape = _broadcast_shape(mask, a, b)
    values = zip(
        mask._broadcast(shape), a._broadcast(shape), b._broadcast(shape)
    )
    selected = (v if keep else w for keep, v, w in values)
    if shape and a.dtype == b.dtype:
        return _view(list(selected), shape, a.dtype)
    return _result(selected, shape, _common_dtype(x, y, a, b))


def matmul(x1, x2):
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
    a, b = asarray(a), asarray(b)
    if not a.ndim or not b.ndim:
        return a * b
    return matmul(a, b)


def array_equal(a, b, equal_nan=False):
    a, b = asarray(a), asarray(b)
    return a.shape == b.shape and builtins.all(
        x == y or (equal_nan and math.isnan(x) and math.isnan(y))
        for x, y in zip(a._flat(), b._flat())
    )


def mod(x, y):
    return _apply(operator.mod, x, y)


def square(x):
    a = x if isinstance(x, ndarray) else asarray(x)
    return a * a


def interp(x, xp, fp):
    x = asarray(x)
    xp, fp = asarray(xp), asarray(fp)
    if xp.ndim != 1 or fp.ndim != 1:
        raise ValueError("sample coordinates must be vectors")
    xp, fp = xp.tolist(), fp.tolist()
    if not xp or len(xp) != len(fp):
        raise ValueError("invalid sample coordinates")

    def linear(t):
        if math.isnan(t):
            return math.nan
        j = bisect_right(xp, t)
        if j == 0:
            return fp[0]
        if j == len(xp):
            return fp[-1]
        return fp[j - 1] + (t - xp[j - 1]) * (fp[j] - fp[j - 1]) / (
            xp[j] - xp[j - 1]
        )

    return _result(map(linear, x._flat()), x.shape, "float64")


def invert(a, out=None):
    value = ~asarray(a)
    return _write_out(value, out)


def nan_to_num(x):
    a = asarray(x)
    limits = {
        "float16": 65504.0,
        "float32": float.fromhex("0x1.fffffep127"),
        "float64": float.fromhex("0x1.fffffffffffffp1023"),
    }
    if a.dtype not in limits:
        return a.copy()

    def replace(v):
        if math.isnan(v):
            return 0.0
        if math.isinf(v):
            return math.copysign(limits[a.dtype], v)
        return v

    return _result(map(replace, a._flat()), a.shape, a.dtype)
