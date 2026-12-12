"""Reshape eager columns while preserving the types of empty results."""

import json

from piko._eval import _compile
from piko._expr import _column
from piko._expr import len as _length
from piko._schema import (
    _common,
    _is_struct,
    _promote_cell,
    _row_keys,
    _struct_fields,
)


def explode(frame, names, empty_as_null, keep_nulls):
    if not names:
        raise ValueError("explode requires at least one column")
    schema = frame._schema.copy()
    for name in names:
        if not schema[name].startswith("List("):
            raise TypeError(f"cannot explode {schema[name]}")
        schema[name] = schema[name][5:-1]

    columns = {name: [] for name in schema}
    height = 0
    for i in range(frame._height):
        cells = {}
        for name in names:
            value = frame._columns[name][i]
            if value is None:
                value = (None,) if keep_nulls else ()
            elif not value and empty_as_null:
                value = (None,)
            cells[name] = value
        length = len(cells[names[0]])
        if any(len(value) != length for value in cells.values()):
            raise ValueError(
                "exploded columns must have matching element counts"
            )
        for name, output in columns.items():
            if name in cells:
                output.extend(cells[name])
            else:
                output.extend([frame._columns[name][i]] * length)
        height += length
    return columns, schema, height


def unnest(frame, names, separator):
    for name in names:
        if not _is_struct(frame._schema[name]):
            raise TypeError(f"cannot unnest {frame._schema[name]}")
    columns, schema = {}, {}
    for name, values in frame._columns.items():
        dtype = frame._schema[name]
        if name in names:
            fields = [
                (
                    name + separator + field
                    if separator is not None
                    else field,
                    field_type,
                    [
                        None if value is None else value[field]
                        for value in values
                    ],
                )
                for field, field_type in _struct_fields(dtype).items()
            ]
        else:
            fields = [(name, dtype, values)]
        for label, field_type, field_values in fields:
            if label in columns:
                raise ValueError(f"duplicate unnest output column {label!r}")
            columns[label], schema[label] = field_values, field_type
    return columns, schema, frame._height


def unpivot(frame, names, index, variable_name, value_name):
    if (
        variable_name == value_name
        or variable_name in index
        or value_name in index
    ):
        raise ValueError("duplicate unpivot output names")
    dtype = _common([frame._schema[name] for name in names])
    schema = {name: frame._schema[name] for name in index}
    schema[variable_name], schema[value_name] = "String", dtype
    columns = {name: frame._columns[name] * len(names) for name in index}
    labels, values = [], []
    for name in names:
        labels.extend([name] * frame._height)
        source = frame._columns[name]
        if frame._schema[name] == dtype:
            values.extend(source)
        else:
            values.extend(_promote_cell(value, dtype) for value in source)
    columns[variable_name], columns[value_name] = labels, values
    return columns, schema, frame._height * len(names)


def _pivot_name(values):
    if len(values) == 1:
        value = values[0]
        if value is None:
            return "null"
        return str(value).lower() if isinstance(value, bool) else str(value)
    return (
        "{"
        + ",".join(
            json.dumps(v, ensure_ascii=False)
            if isinstance(v, str)
            else _pivot_name([v])
            for v in values
        )
        + "}"
    )


def pivot(frame, on, index, values, aggregate, sort_columns, separator):
    if not on or not index or not values:
        raise ValueError("pivot requires on, index and value columns")
    index_data = [(frame._schema[n], frame._columns[n]) for n in index]
    on_data = [(frame._schema[n], frame._columns[n]) for n in on]
    row_keys = _row_keys(index_data, frame._height)
    category_keys = _row_keys(on_data, frame._height)
    groups, first_rows, categories, cells = {}, [], {}, {}
    for i, (row, key) in enumerate(zip(row_keys, category_keys)):
        group = groups.setdefault(row, len(groups))
        if group == len(first_rows):
            first_rows.append(i)
        if key not in categories:
            categories[key] = _pivot_name([v[i] for _, v in on_data])
            cells[key] = {}
        cells[key].setdefault(group, []).append(i)
    category_keys = list(categories)
    if sort_columns:
        category_keys.sort(key=lambda key: categories[key])

    schema = {name: frame._schema[name] for name in index}
    columns = {
        name: [frame._columns[name][i] for i in first_rows] for name in index
    }
    for name in values:
        dtype = frame._schema[name]
        read, missing = None, None
        if aggregate is not None:
            if aggregate not in (
                "min",
                "max",
                "sum",
                "mean",
                "median",
                "first",
                "last",
                "len",
            ):
                raise ValueError(
                    f"unsupported pivot aggregation {aggregate!r}"
                )
            if category_keys:
                reducer = (
                    _length()
                    if aggregate == "len"
                    else getattr(_column(name), aggregate)()
                )
                dtype, read = _compile(reducer, frame._schema, grouped=True)
                missing = read(frame._columns, [])
        for key in category_keys:
            label = categories[key]
            if len(values) > 1:
                label = name + separator + label
            if label in columns:
                raise ValueError(f"duplicate pivot output {label!r}")
            output = [missing] * len(groups)
            for group, indices in cells[key].items():
                if read is None:
                    if len(indices) > 1:
                        raise ValueError(
                            "multiple values in pivot cell require an aggregate function"
                        )
                    output[group] = frame._columns[name][indices[0]]
                else:
                    output[group] = read(frame._columns, indices)
            columns[label], schema[label] = output, dtype
    return columns, schema, len(groups)
