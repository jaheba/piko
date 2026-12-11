"""Eager text formats supported by the CPython and Monty standard libraries."""

import csv
import json
import re
from datetime import date, timedelta
from math import isfinite
from pathlib import Path

from piko._schema import (
    Boolean,
    Float64,
    Int64,
    Null,
    String,
    _check_int,
    _name,
    _valid_dtype,
)
from piko._values import _cast


def _text(source):
    if isinstance(source, bytes):
        data = source
    elif hasattr(source, "read"):
        data = source.read()
    else:
        data = Path(source).read_bytes()
    text = data.decode("utf-8") if isinstance(data, bytes) else data
    return text.removeprefix("\ufeff")


def _write(text, file):
    if file is None:
        return text
    if hasattr(file, "write"):
        file.write(text)
    else:
        # Monty's mounted write_text does not accept an encoding keyword.
        Path(file).write_bytes(text.encode("utf-8"))
    return None


def _csv_type(values):
    dtype = Null
    lossy_float = False
    for value in values:
        if value is None:
            continue
        if value.lower() in ("true", "false"):
            kind = Boolean
        else:
            # Python accepts whitespace, underscores and Unicode digits in
            # numbers, but those spellings can distinguish CSV identifiers.
            if value != value.strip() or "_" in value or not value.isascii():
                return String
            if re.fullmatch(r"[+-]?[0-9]+", value):
                if value.startswith("+"):
                    return String
                try:
                    integer = _check_int(int(value))
                except OverflowError, ValueError:
                    return String
                lossy_float |= int(float(integer)) != integer
                kind = Int64
            else:
                try:
                    float(value)
                    kind = Float64
                except ValueError:
                    return String
        if dtype == Null:
            dtype = kind
        elif kind != dtype:
            if kind in (Int64, Float64) and dtype in (Int64, Float64):
                dtype = Float64
            else:
                return String
    if dtype == Float64 and lossy_float:
        return String
    return dtype


def read_csv(
    source,
    *,
    has_header=True,
    separator=",",
    schema=None,
    schema_overrides=None,
):
    """Read UTF-8 CSV from a path, bytes, or a readable stream."""
    from itertools import chain, repeat

    from piko._frame import _frame

    rows = csv.reader(
        # CSV only recognizes CR, LF and CRLF. Other Unicode line breaks
        # are valid unquoted field content. Keep quoted newlines verbatim.
        re.findall(r"[^\r\n]*(?:\r\n|[\r\n])|[^\r\n]+", _text(source)),
        delimiter=separator,
        quoting=csv.QUOTE_NOTNULL,
        strict=True,
    )
    first = next(rows, None)
    if first is None:
        names = list(schema or {})
    elif has_header:
        names = first
    else:
        # Headerless blank records can represent nulls or zero-column rows.
        # Use the first record with fields to infer their width.
        leading_blanks = 0
        while schema is None and first == []:
            leading_blanks += 1
            first = next(rows, None)

        names = (
            list(schema)
            if schema is not None
            else [f"column_{i + 1}" for i in range(len(first or []))]
        )
        rows = chain(
            repeat([], leading_blanks), () if first is None else (first,), rows
        )
    for name in names:
        _name(name)
    if len(set(names)) != len(names):
        raise ValueError("CSV column names must be distinct")
    if schema is not None and list(schema) != names:
        raise ValueError("CSV schema must match the ordered column names")
    if schema_overrides and any(
        name not in names for name in schema_overrides
    ):
        raise ValueError("unknown CSV schema override")
    columns = {name: [] for name in names}
    height = 0
    for row in rows:
        # A one-column null record is a blank physical line.
        if not row and len(names) == 1:
            row = [None]
        if len(row) != len(names):
            raise ValueError("CSV row width differs from the header")
        for name, value in zip(names, row):
            columns[name].append(value)
        height += 1

    declared = dict(schema or {})
    declared.update(schema_overrides or {})
    types = {}
    for name, values in columns.items():
        dtype = declared[name] if name in declared else _csv_type(values)
        if not _valid_dtype(dtype):
            raise ValueError(f"unknown type {dtype!r} for column {name!r}")
        types[name] = dtype
        converted = []
        for value in values:
            if value is not None and dtype == Boolean:
                if value.lower() not in ("true", "false"):
                    raise ValueError(f"invalid Boolean field {value!r}")
                value = value.lower() == "true"
            converted.append(_cast(value, dtype))
        columns[name] = converted

    # Conversion has already validated each column. Going through row
    # dictionaries here would transpose and validate the same data again.
    return _frame(columns, types, height)


class _TextBuffer:
    def __init__(self):
        self.parts = []

    def write(self, text):
        self.parts.append(text)
        return len(text)


def write_csv(frame, file, include_header, separator):
    if any(
        dtype.startswith(("List(", "Struct("))
        for dtype in frame._schema.values()
    ):
        raise TypeError("CSV requires scalar columns")
    buffer = _TextBuffer()
    writer = csv.writer(buffer, delimiter=separator)
    quoted = csv.writer(buffer, delimiter=separator, quoting=csv.QUOTE_NOTNULL)
    if include_header:
        writer.writerow(frame._columns)
    for row in frame.iter_rows():
        # Quoted empty strings must remain distinguishable from unquoted nulls.
        if row == (None,):
            writer.writerow([])
            continue
        row_writer = quoted if "" in row else writer
        row_writer.writerow(
            [str(v).lower() if isinstance(v, bool) else v for v in row]
        )
    return _write("".join(buffer.parts), file)


def read_json(source, *, schema=None):
    """Read a JSON array of records from a path, bytes, or a readable stream."""
    from piko._frame import from_dicts

    return from_dicts(json.loads(_text(source)), schema=schema)


def read_ndjson(source, *, schema=None):
    """Read one JSON object per line from a path, bytes, or a readable stream."""
    from piko._frame import from_dicts

    records = []
    # Only LF delimits records. Unicode line separators may occur inside JSON strings.
    for number, line in enumerate(_text(source).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as error:
            raise ValueError(
                f"invalid NDJSON on line {number}: {error}"
            ) from error
        if not isinstance(record, dict):
            raise TypeError(f"NDJSON line {number} must contain an object")
        records.append(record)
    return from_dicts(records, schema=schema)


def _json_value(value):
    # JSON has no representations for NaN and infinity.
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {name: _json_value(item) for name, item in value.items()}
    return value


def _json_records(frame):
    return (
        {name: _json_value(v) for name, v in record.items()}
        for record in frame.iter_rows(named=True)
    )


def _json_dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_json(frame, file):
    return _write(_json_dump(list(_json_records(frame))), file)


def write_ndjson(frame, file):
    return _write(
        "".join(_json_dump(record) + "\n" for record in _json_records(frame)),
        file,
    )
