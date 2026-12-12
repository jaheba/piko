"""Eager counts and masks for canonical cell and row keys."""

from collections import Counter
from itertools import zip_longest

from piko._schema import (
    Boolean,
    Float64,
    Struct,
    UInt32,
    _column_keys,
)


def _distinct_mask(keys, op):
    if not isinstance(keys, list):
        keys = list(keys)
    if op in ("is_duplicated", "is_unique"):
        counts = Counter(keys)
        return [(counts[key] == 1) == (op == "is_unique") for key in keys]
    seen = set()
    indices = range(len(keys))
    if op == "is_last_distinct":
        indices = reversed(indices)
    result = [False] * len(keys)
    for i in indices:
        key = keys[i]
        if key not in seen:
            result[i] = True
            seen.add(key)
    return result


def _value_counts(name, dtype, values, sort, count_name, normalize):
    if not isinstance(sort, bool) or not isinstance(normalize, bool):
        raise TypeError("sort and normalize must be bools")
    count_name = count_name or ("proportion" if normalize else "count")
    if name == count_name:
        raise ValueError(
            f"value_counts would produce duplicate field {name!r}"
        )
    output = Struct(
        {name: dtype, count_name: Float64 if normalize else UInt32}
    )
    keys = _column_keys(dtype, values)
    representatives = {}
    if keys is values:
        counts = Counter(values)
    else:
        counts = Counter()
        for key, value in zip_longest(keys, values):
            counts[key] += 1
            representatives.setdefault(key, value)
    order = list(counts)
    if sort:
        # Stable ties preserve first appearance.
        order.sort(key=lambda key: counts[key], reverse=True)
    total = len(values)
    return output, [
        {
            name: representatives.get(key, key),
            count_name: counts[key] / total if normalize else counts[key],
        }
        for key in order
    ]


def _column_distinct_mask(dtype, values, op):
    return Boolean, _distinct_mask(_column_keys(dtype, values), op)
