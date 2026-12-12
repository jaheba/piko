"""Array dtypes, scalar classes and conversions to Piko numeric widths."""

import operator
import struct

from piko.np import _temporal

from piko._schema import (
    _BOUNDS,
    _FLOATS,
    _NUMERIC_TYPES,
    Boolean,
    Float32,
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
    "complex": "complex128",
    complex: "complex128",
    "f": "float32",
    "d": "float64",
    "O": "object",
}


_KINDS = {"o": "O", "d": "M", "t": "m"}


def _expand_temporal_alias(name):
    if name.startswith(("m8[", "M8[")):
        return ("timedelta64" if name[0] == "m" else "datetime64") + name[2:]
    return name


class dtype(str):
    """String-compatible dtype with a corresponding scalar class."""

    def __new__(cls, name):
        """Resolve a name, scalar class, or dtype to a canonical dtype."""
        if isinstance(name, cls):
            return name
        if isinstance(name, type) and (
            name in _TYPES.values() or name.__module__ == "numpy"
        ):
            # Some platforms expose longdouble with the same storage
            # as float64. Never silently narrow an extended-precision type.
            if name.__module__ == "numpy" and name.__name__ in (
                "longdouble",
                "clongdouble",
            ):
                name = name(0).dtype.name
            else:
                name = name.__name__
        elif getattr(name, "kind", None) in ("S", "U") and hasattr(
            name, "str"
        ):
            name = name.str.lstrip("|<>=")
        elif hasattr(name, "name"):
            name = name.name
        name = _ALIASES.get(name, name)
        if name in _TYPES:
            return str.__new__(cls, name)
        if isinstance(name, str):
            if (
                name.startswith(("S", "U"))
                and name[1:].isdecimal()
                and int(name[1:]) > 0
            ):
                return str.__new__(cls, name)
            name = _expand_temporal_alias(name)
        if name not in _temporal._TYPES:
            raise TypeError(f"unsupported array dtype {name!r}")
        return str.__new__(cls, name)

    @property
    def name(self):
        """Return the canonical name, including any width or time unit."""
        return str(self)

    @property
    def type(self):
        """Return the Python class used for scalar values of this dtype."""
        if self[0] == "S":
            return bytes
        if self[0] == "U":
            return str
        if self in _temporal._TYPES:
            return _temporal._TYPES[self]
        return _TYPES[self]

    @property
    def kind(self):
        """Return the single-character code for this dtype family."""
        # Canonical numeric names already start with their kind code.
        return _KINDS.get(self[0], self[0])

    @property
    def itemsize(self):
        """Return the bytes per element before Python object overhead."""
        if self.kind in "SU":
            return int(self[1:]) * (4 if self.kind == "U" else 1)
        if self.kind in "mM":
            return 8
        if self == "bool":
            return 1
        if self == "object":
            return struct.calcsize("P")
        # Widths in the supported numeric names are expressed in bits.
        bits = self.removeprefix("u").removeprefix("int")
        return int(bits.removeprefix("float").removeprefix("complex")) // 8

    def __eq__(self, other):
        """Compare with a dtype name or its corresponding scalar class."""
        if isinstance(other, type):
            if other.__module__ == "numpy":
                return self.name == other.__name__
            return self.type is other or str.__eq__(
                self, _ALIASES.get(other, "")
            )
        if type(other) is str and self[0] in "dt":
            other = _expand_temporal_alias(other)
        return str.__eq__(self, other)

    def __ne__(self, other):
        """Test for a different dtype name or scalar class."""
        equal = self.__eq__(other)
        return NotImplemented if equal is NotImplemented else not equal

    __hash__ = str.__hash__


class number:
    """Scalar reductions retain their width when used to construct arrays."""

    shape = ()
    ndim = 0
    size = 1

    @property
    def dtype(self):
        """Return the array dtype corresponding to this scalar's class."""
        return _SCALAR_DTYPES.get(type(self)) or dtype(type(self))

    def item(self):
        """Convert this scalar to a Python int, float, or complex number."""
        if isinstance(self, complex):
            return complex(self)
        return float(self) if isinstance(self, float) else int(self)

    def tolist(self):
        """Return the same Python scalar as item()."""
        return self.item()

    def astype(self, target):
        """Cast the scalar, wrapping fixed-width integers on overflow."""
        target = dtype(target)
        if target == "object":
            return self.item()
        return target.type(_cast(target, wrap=True)(self))

    def __truediv__(self, other):
        """Divide using array rules for zero denominators."""
        from piko.np._ops import _apply

        return _apply(operator.truediv, self, other)

    def __rtruediv__(self, other):
        """Divide by this scalar using array rules for zero denominators."""
        from piko.np._ops import _apply

        return _apply(operator.truediv, other, self)


class integer(number, int):
    """Base class for fixed-width integer scalars backed by Python integers."""

    def __new__(cls, value=0):
        """Convert to the requested integer width and check its range."""
        return int.__new__(
            cls, _cast(_SCALAR_DTYPES.get(cls) or dtype(cls))(value)
        )


class signedinteger(integer):
    """Base class for signed fixed-width integer scalars."""


class unsignedinteger(integer):
    """Base class for unsigned fixed-width integer scalars."""


class inexact(number):
    """Base class for floating-point and complex scalars."""


class floating(inexact, float):
    """Base class for real floating-point scalars."""

    def __new__(cls, value=0.0):
        """Round a value to the requested floating-point precision."""
        return float.__new__(
            cls, _cast(_SCALAR_DTYPES.get(cls) or dtype(cls))(value)
        )


class int8(signedinteger):
    """Signed 8-bit integer scalar."""


class int16(signedinteger):
    """Signed 16-bit integer scalar."""


class int32(signedinteger):
    """Signed 32-bit integer scalar."""


class int64(signedinteger):
    """Signed 64-bit integer scalar."""


class uint8(unsignedinteger):
    """Unsigned 8-bit integer scalar."""


class uint16(unsignedinteger):
    """Unsigned 16-bit integer scalar."""


class uint32(unsignedinteger):
    """Unsigned 32-bit integer scalar."""


class uint64(unsignedinteger):
    """Unsigned 64-bit integer scalar."""


class float16(floating):
    """16-bit floating-point scalar."""


class float32(floating):
    """32-bit floating-point scalar."""


class float64(floating):
    """64-bit floating-point scalar."""


class complexfloating(inexact, complex):
    """Base class for complex scalars with fixed-width components."""

    def __new__(cls, real=0, imag=None):
        """Convert a complex value or its real and imaginary parts."""
        value = complex(real) if imag is None else complex(real, imag)
        return complex.__new__(cls, _cast(dtype(cls))(value))


class complex64(complexfloating):
    """Complex scalar with two 32-bit floating-point components."""


class complex128(complexfloating):
    """Complex scalar with two 64-bit floating-point components."""


bool_ = bool
_TYPES = {
    cls.__name__: cls
    for cls in (
        bool,
        complex64,
        complex128,
        object,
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
    """Test whether the first dtype's scalar class is a subclass of the second.

    For example, issubdtype(int16, signedinteger) is true.
    """

    def scalar_type(arg):
        if isinstance(arg, type) and issubclass(arg, number):
            return arg
        return dtype(arg).type

    return issubclass(scalar_type(arg1), scalar_type(arg2))


def _promote(left, right):
    if left == right:
        return left

    if left in _NAMES and right in _NAMES:
        common = _numeric_supertype(_NAMES[left], _NAMES[right])
        # No wider integer can hold both signed and unsigned 64-bit values.
        return "float64" if common == Int128 else common.lower()
    if "object" in (left, right):
        return "object"
    if left[0] in "SU" and right[0] in "SU":
        kind = "U" if "U" in (left[0], right[0]) else "S"
        return dtype(kind + str(max(int(left[1:]), int(right[1:]))))
    if (
        left in _temporal._TYPES
        or right in _temporal._TYPES
        or left[0] in "SU"
        or right[0] in "SU"
    ):
        raise TypeError(f"cannot promote {left} and {right}")
    if left.startswith("complex") or right.startswith("complex"):
        # A complex64 stores two float32 components.
        if "complex128" in (left, right):
            return "complex128"
        other = right if left == "complex64" else left
        return (
            "complex128"
            if _promote("float32", other) == "float64"
            else "complex64"
        )

    raise TypeError(f"cannot promote {left} and {right}")


def _infer(values):
    result = "bool"
    seen = False
    for value in values:
        seen = True
        if isinstance(value, number):
            result = _promote(result, value.dtype)
        elif type(value) is complex:
            result = "complex128"
        elif isinstance(value, float):
            result = _promote(result, "float64")
        elif type(value) is int:
            result = _promote(result, "int64")
        elif type(value) is not bool:
            raise TypeError("arrays require numbers or booleans")
    return result if seen else "float64"


def _complex64(value):
    z = complex(value)
    return complex(
        _float_value(z.real, Float32), _float_value(z.imag, Float32)
    )


def _cast(dtype, *, wrap=False):
    """Check inputs, but wrap integer results of fixed-width arithmetic."""
    if dtype == "object":
        return lambda x: x
    if dtype == "complex128":
        return complex
    if dtype == "complex64":
        return _complex64
    if dtype in _temporal._TYPES:
        return _temporal._converter(dtype)
    if dtype[0] == "U":
        width = int(dtype[1:])
        return lambda x: (
            x.decode("ascii") if isinstance(x, bytes) else str(x)
        )[:width]
    if dtype[0] == "S":
        width = int(dtype[1:])
        return lambda x: (
            x if isinstance(x, bytes) else str(x).encode("ascii")
        )[:width]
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
