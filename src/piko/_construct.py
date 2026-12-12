"""Normalize column, row and record inputs for eager frames."""

import piko
from piko._schema import Columns, Value, _input_column, _name, _valid_dtype
from piko._series import Series, _is_array


def _constructor_schema(schema):
    if schema is None:
        return {}
    if isinstance(schema, dict):
        entries = schema.items()
    elif isinstance(schema, (list, tuple)):
        entries = (
            (item, None) if isinstance(item, str) else item for item in schema
        )
    else:
        raise TypeError(
            "schema must be a dict or a sequence of column definitions"
        )

    dtypes = {}
    for pair in entries:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise TypeError(
                "schema entries must be names or (name, dtype) pairs"
            )
        name, dtype = pair
        _name(name)
        if name in dtypes:
            raise ValueError(f"duplicate column {name!r}")
        if dtype is not None and not _valid_dtype(dtype):
            raise ValueError(f"unknown type {dtype!r} for column {name!r}")
        dtypes[name] = dtype
    return dtypes


def _constructor_sequence(values, label):
    if isinstance(values, (list, tuple, range)):
        return values
    if isinstance(values, (str, bytes, dict, set, frozenset)):
        raise TypeError(f"{label} must be an ordered iterable of values")
    try:
        source = iter(values)
    except TypeError as error:
        raise TypeError(
            f"{label} must be an ordered iterable of values"
        ) from error
    # Inference revisits the values. Consume a one-shot iterator just once.
    return list(source)


def _constructor_names(names, width):
    if not names:
        return [f"column_{i}" for i in range(width)]
    if len(names) != width:
        raise ValueError("schema width must match the number of columns")
    return names


def from_numpy(data, schema=None, *, schema_overrides=None, orient=None):
    """Copy a numeric vector or matrix to a dataframe."""
    from piko.np._array import _asanyarray

    return piko.DataFrame(
        _asanyarray(data),
        schema,
        schema_overrides=schema_overrides,
        orient=orient,
    )


def _constructor_columns(data, names, orient, *, match_names):
    if _is_array(data):
        from piko.np._interop import _frame_input

        return _frame_input(data, names, orient)

    if data is None:
        data = {}
    if isinstance(data, dict):
        for name in data:
            _name(name)
        if not data:
            return {name: [] for name in names}, 0
        if not names:
            return data, 0
        _constructor_names(names, len(data))
        if all(name in data for name in names):
            return {name: data[name] for name in names}, 0
        if match_names:
            raise ValueError("schema names must match the data dictionary")
        return dict(zip(names, data.values())), 0

    data = (
        (data,)
        if isinstance(data, Series)
        else _constructor_sequence(data, "DataFrame data")
    )
    if not data:
        return {name: [] for name in names}, 0
    if all(isinstance(series, Series) for series in data):
        names = (
            _constructor_names(names, len(data))
            if names
            else [
                series.name or f"column_{i}" for i, series in enumerate(data)
            ]
        )
        if len(set(names)) != len(names):
            raise ValueError("duplicate column names in Series input")
        return dict(zip(names, data)), 0

    # With a schema, infer rows only when the column layout cannot fit it.
    if orient is None and names and len(data) != len(names):
        orient = "row"
    if orient != "row":
        return dict(zip(_constructor_names(names, len(data)), data)), 0

    rows = iter(data)
    first = _constructor_sequence(next(rows), "row 0")
    width = len(first)
    names = _constructor_names(names, width)
    columns = {name: [value] for name, value in zip(names, first)}
    for i, row in enumerate(rows, 1):
        label = f"row {i}"
        values = _constructor_sequence(row, label)
        if len(values) != width:
            raise ValueError(
                f"{label} has length {len(values)}, expected {width}"
            )
        for column, value in zip(columns.values(), values):
            column.append(value)
    return columns, len(data)


def _append_record(columns, record, index, *, infer_names):
    if infer_names:
        for name in record:
            if name not in columns:
                # Earlier records are missing this newly discovered field.
                columns[_name(name)] = [None] * index
    for name, values in columns.items():
        values.append(record.get(name))


def from_dicts(
    records: list[dict[str, Value]], *, schema: dict[str, str] | None = None
) -> piko.DataFrame:
    """Build a frame from row dictionaries, filling missing fields with null.

    Inferred columns follow first appearance. An explicit schema fixes column
    order and types, including for empty inputs, and rejects unknown fields.
    """
    from piko._frame import _frame

    if not isinstance(records, list):
        raise TypeError("from_dicts expects a list of row dictionaries")

    dtypes: dict[str, str] = {}
    if schema is not None:
        if not isinstance(schema, dict):
            raise TypeError("schema must be a dict of column names to types")
        for name, dtype in schema.items():
            _name(name)
            if not _valid_dtype(dtype):
                raise ValueError(f"unknown type {dtype!r} for column {name!r}")
        dtypes = schema.copy()

    values_by_name: dict[str, list[Value]] = {name: [] for name in dtypes}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"record {index} must be a dict")
        if schema is not None:
            for name in record:
                _name(name)
                if name not in values_by_name:
                    raise ValueError(
                        f"unknown column {name!r} in record {index}"
                    )
        _append_record(
            values_by_name, record, index, infer_names=schema is None
        )

    columns: Columns = {}
    for name, values in values_by_name.items():
        dtypes[name], columns[name] = _input_column(
            name, values, dtypes.get(name)
        )
    return _frame(columns, dtypes, len(records))
