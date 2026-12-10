"""Eager counts and masks for canonical cell and row keys."""

from piko._schema import Boolean, Float64, Int64, Struct, _cell_key


def _frequencies(keys):
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return counts


def _distinct_mask(keys, op):
    if op in ("is_duplicated", "is_unique"):
        counts = _frequencies(keys)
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
    output = Struct({name: dtype, count_name: Float64 if normalize else Int64})
    keys = [_cell_key(value) for value in values]
    counts = _frequencies(keys)
    representatives = {}
    for key, value in zip(keys, values):
        representatives.setdefault(key, value)
    order = list(counts)
    if sort:
        # Stable ties preserve first appearance.
        order.sort(key=lambda key: counts[key], reverse=True)
    total = len(values)
    return output, [
        {
            name: representatives[key],
            count_name: counts[key] / total if normalize else counts[key],
        }
        for key in order
    ]


def _column_distinct_mask(values, op):
    return Boolean, _distinct_mask([_cell_key(value) for value in values], op)
