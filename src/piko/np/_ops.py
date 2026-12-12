"""Elementwise operations and matrix products."""

import builtins
import math
import operator

from piko.np._array import _broadcast_shape, _result, asarray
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

    return _result(
        map(op, a._broadcast(shape), b._broadcast(shape)), shape, target
    )


def _unary(func, a, *, predicate=False):
    a = asarray(a)
    target = "bool" if predicate else _promote(a.dtype, "float16")

    def evaluate(x):
        try:
            return func(x)
        except ValueError:
            return -math.inf if func is math.log and x == 0 else math.nan
        except OverflowError:
            return math.inf

    return _result(map(evaluate, a._flat()), a.shape, target)


def sqrt(x):
    return _unary(math.sqrt, x)


def exp(x):
    return _unary(math.exp, x)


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
    return builtins.abs(asarray(x))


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


def where(condition, x, y):
    mask, a, b = asarray(condition), asarray(x), asarray(y)
    shape = _broadcast_shape(mask, a, b)
    values = zip(
        mask._broadcast(shape), a._broadcast(shape), b._broadcast(shape)
    )
    return _result(
        (v if keep else w for keep, v, w in values),
        shape,
        _common_dtype(x, y, a, b),
    )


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
