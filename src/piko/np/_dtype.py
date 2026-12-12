"""Array dtypes, scalar classes and conversions to Piko numeric widths."""

import operator

from piko._schema import (
    _BOUNDS,
    _FLOATS,
    _NUMERIC_TYPES,
    Boolean,
    Float64,
    Int128,
    UInt128,
    _check_int,
    _float_value,
    _numeric_supertype,
)

_NAMES = {
    ("bool" if name == Boolean else name.lower()): name
    for name in _NUMERIC_TYPES
    if name not in (Int128, UInt128)
}
_ALIASES = {
    bool: "bool",
    int: "int64",
    float: "float64",
    "int": "int64",
    "float": "float64",
}


class dtype(str):
    """String-compatible numeric dtype with a corresponding scalar class."""

    def __new__(cls, name):
        if isinstance(name, cls):
            return name
        if isinstance(name, type) and (
            name in _TYPES.values() or name.__module__ == "numpy"
        ):
            name = name.__name__
        elif hasattr(name, "name"):
            name = name.name
        name = _ALIASES.get(name, name)
        if name not in _NAMES:
            raise TypeError(f"unsupported array dtype {name!r}")
        return str.__new__(cls, name)

    @property
    def name(self):
        return str(self)

    @property
    def type(self):
        return _TYPES[self]

    @property
    def kind(self):
        return self[0]

    @property
    def itemsize(self):
        if self == "bool":
            return 1
        # Widths in the supported numeric names are expressed in bits.
        bits = self.removeprefix("u").removeprefix("int").removeprefix("float")
        return int(bits) // 8

    def __eq__(self, other):
        if isinstance(other, type):
            return self.type is other or str.__eq__(
                self, _ALIASES.get(other, "")
            )
        return str.__eq__(self, other)

    def __ne__(self, other):
        if isinstance(other, type):
            return not self == other
        return str.__ne__(self, other)

    __hash__ = str.__hash__


class number:
    """Scalar reductions retain their width when used to construct arrays."""

    shape = ()
    ndim = 0
    size = 1

    @property
    def dtype(self):
        return _SCALAR_DTYPES.get(type(self)) or dtype(type(self))

    def item(self):
        return float(self) if isinstance(self, float) else int(self)

    def tolist(self):
        return self.item()

    def astype(self, target):
        return dtype(target).type(_cast(dtype(target), wrap=True)(self))

    def __truediv__(self, other):
        # Typed scalar division follows array rules for zero denominators.
        from piko.np._ops import _apply

        return _apply(operator.truediv, self, other)

    def __rtruediv__(self, other):
        from piko.np._ops import _apply

        return _apply(operator.truediv, other, self)


class integer(number, int):
    def __new__(cls, value=0):
        return int.__new__(
            cls, _cast(_SCALAR_DTYPES.get(cls) or dtype(cls))(value)
        )


class signedinteger(integer):
    pass


class unsignedinteger(integer):
    pass


class inexact(number):
    pass


class floating(inexact, float):
    def __new__(cls, value=0.0):
        return float.__new__(
            cls, _cast(_SCALAR_DTYPES.get(cls) or dtype(cls))(value)
        )


class int8(signedinteger):
    pass


class int16(signedinteger):
    pass


class int32(signedinteger):
    pass


class int64(signedinteger):
    pass


class uint8(unsignedinteger):
    pass


class uint16(unsignedinteger):
    pass


class uint32(unsignedinteger):
    pass


class uint64(unsignedinteger):
    pass


class float16(floating):
    pass


class float32(floating):
    pass


class float64(floating):
    pass


bool_ = bool
_TYPES = {
    cls.__name__: cls
    for cls in (
        bool,
        int8,
        int16,
        int32,
        int64,
        uint8,
        uint16,
        uint32,
        uint64,
        float16,
        float32,
        float64,
    )
}


_SCALAR_DTYPES = {cls: dtype(name) for name, cls in _TYPES.items()}


def issubdtype(arg1, arg2):
    def scalar_type(arg):
        if isinstance(arg, type) and issubclass(arg, number):
            return arg
        return dtype(arg).type

    return issubclass(scalar_type(arg1), scalar_type(arg2))


def _promote(left, right):
    if left == right:
        return left

    common = _numeric_supertype(_NAMES[left], _NAMES[right])
    # No wider integer can hold both signed and unsigned 64-bit values.
    return "float64" if common == Int128 else common.lower()


def _infer(values):
    result = "bool"
    seen = False
    for value in values:
        seen = True
        if isinstance(value, number):
            result = _promote(result, value.dtype)
        elif type(value) is float:
            result = "float64"
        elif type(value) is int:
            result = _promote(result, "int64")
        elif type(value) is not bool:
            raise TypeError("arrays require real numbers or booleans")
    return result if seen else "float64"


def _cast(dtype, *, wrap=False):
    """Check inputs, but wrap integer results of fixed-width arithmetic."""
    target = _NAMES[dtype]
    if target == Boolean:
        return bool
    if target == Float64:
        return float
    if target in _FLOATS:
        return lambda x: _float_value(x, target)

    if wrap:
        low, high = _BOUNDS[target]
        mask = high - low
        return lambda x: ((int(x) - low) & mask) + low
    return lambda x: _check_int(int(x), target)
