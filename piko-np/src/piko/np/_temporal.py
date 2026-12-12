"""Fixed-unit dates and durations within Python's datetime range."""

import operator
from datetime import date, datetime, timedelta

_EPOCH = datetime(1970, 1, 1)
_UNITS = {
    "D": timedelta(days=1),
    "h": timedelta(hours=1),
    "m": timedelta(minutes=1),
    "s": timedelta(seconds=1),
    "ms": timedelta(milliseconds=1),
    "us": timedelta(microseconds=1),
}
_TYPES = {
    f"datetime64[{unit}]": date if unit == "D" else datetime for unit in _UNITS
}
_TYPES.update({f"timedelta64[{unit}]": timedelta for unit in _UNITS})


def _unit(dtype):
    return _UNITS[dtype.partition("[")[2][:-1]]


def _converter(dtype):
    unit = _unit(dtype)
    target = _TYPES[dtype]

    def convert(value):
        # Python has no NaT. Both NumPy's tolist and its array constructor
        # use None for missing dates and durations.
        if value is None or value == "NaT":
            return None
        if isinstance(value, str):
            value = (
                int(value)
                if target is timedelta
                else datetime.fromisoformat(value)
            )
        if isinstance(value, date):
            if target is timedelta:
                raise TypeError("cannot convert a date to a duration")
            if not isinstance(value, datetime):
                value = datetime.combine(value, datetime.min.time())
            value = value - _EPOCH
        ticks = (
            value // unit
            if isinstance(value, timedelta)
            else operator.index(value)
        )
        delta = ticks * unit
        if target is timedelta:
            return delta
        result = _EPOCH + delta
        return result.date() if target is date else result

    return convert


def _duration_median(values, dtype):
    if not values or None in values:
        return None
    values.sort()
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    # Average integer ticks, truncating toward zero even before the epoch.
    unit = _unit(dtype)
    total = values[mid - 1] // unit + values[mid] // unit
    return (total // 2 if total >= 0 else -(-total // 2)) * unit


def isnat(x):
    """Mark missing dates and durations stored as None."""
    from piko.np._array import _view, asarray

    a = asarray(x)
    if a.dtype.kind not in "mM":
        raise TypeError("isnat requires datetime64 or timedelta64")
    if not a.ndim:
        return a.item() is None
    return _view([v is None for v in a._flat()], a.shape, "bool")


def _binary(op, a, b, shape, comparison):
    from piko.np._array import _result

    pairs = zip(a._broadcast(shape), b._broadcast(shape))
    if a.dtype == b.dtype and comparison:
        # NaT is unequal to every value, including itself.
        values = (
            op is operator.ne if x is None or y is None else op(x, y)
            for x, y in pairs
        )
        return _result(values, shape, "bool")
    if a.dtype != b.dtype or op is not operator.sub:
        raise TypeError("expected subtraction with matching temporal units")

    target = a.dtype.replace("datetime64", "timedelta64")
    values = (None if x is None or y is None else x - y for x, y in pairs)
    return _result(values, shape, target)
