"""Translation between array dtype names and Piko's numeric widths."""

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


def dtype(name):
    """Normalize a supported dtype to its public string name."""
    name = _ALIASES.get(name, name)
    if name not in _NAMES:
        raise TypeError(f"unsupported array dtype {name!r}")
    return name


def _promote(left, right):
    if left == right:
        return left

    common = _numeric_supertype(_NAMES[left], _NAMES[right])
    # NumPy has no wider integer to hold both signed and unsigned 64-bit values.
    return "float64" if common == Int128 else common.lower()


def _infer(values):
    result = "bool"
    seen = False
    for value in values:
        seen = True
        if type(value) is float:
            result = "float64"
        elif type(value) is int:
            if result != "float64":
                result = "int64"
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
