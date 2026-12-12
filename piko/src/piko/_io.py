"""Eager file formats for CPython and Monty."""

import csv
import json
import re
from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path

from piko._schema import (
    _FLOATS,
    _INTEGERS,
    Boolean,
    Float64,
    Int64,
    Null,
    String,
    _check_int,
    _input_column,
    _is_list,
    _is_struct,
    _iter_column_rows,
    _name,
    _number,
    _struct_fields,
    _valid_dtype,
)
from piko._time import _UTC
from piko._values import _cast


def _parquet():
    # Keep the optional package out of ordinary Piko imports and Monty mounts.
    try:
        import piko.parquet as pq
    except ModuleNotFoundError as error:
        raise ImportError(
            "Parquet I/O requires the piko-parquet package"
        ) from error
    return pq


def read_parquet(
    source,
    *,
    columns=None,
    n_rows=None,
    int96_as_ns=False,
    zstd_dict=None,
    external_files=None,
):
    """Read a Parquet frame with the optional piko-parquet package.

    Choose top-level columns by name or position in the desired order. Pass
    n_rows=0 to read only the schema.
    """
    return _parquet().read_parquet(
        source,
        columns=columns,
        n_rows=n_rows,
        int96_as_ns=int96_as_ns,
        zstd_dict=zstd_dict,
        external_files=external_files,
    )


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


def _infer_csv_column(values, schema_only=False):
    # Keep the original fields intact until even the last field has passed
    # inference. A late String fallback must preserve spelling and precision.
    parsed = None if schema_only else []
    dtype = Null
    lossy_float = False
    for value in values:
        if value is None:
            if parsed is not None:
                parsed.append(None)
            continue
        # Once a Boolean is seen, any other non-null kind forces String.
        if dtype == Boolean:
            lower = value.lower()
            if lower not in ("true", "false"):
                return String, values
            if parsed is not None:
                parsed.append(lower == "true")
            continue
        # Python accepts Unicode digits, whitespace and underscores in
        # numbers, but those spellings can distinguish CSV identifiers.
        if not value.isascii():
            return String, values
        # Classify decimals before testing signed integers and booleans.
        if value.isdigit():
            kind = Int64
        elif "." in value:
            kind = Float64
        else:
            lower = value.lower()
            if lower in ("true", "false"):
                number = lower == "true"
                kind = Boolean
            elif value.startswith(("+", "-")) and value[1:].isdigit():
                if value.startswith("+"):
                    return String, values
                kind = Int64
            else:
                kind = Float64

        if kind == Int64:
            # Up to 15 digits always fit exactly in Int64 and Float64.
            if len(value) <= 15 and dtype == Float64:
                number = float(value)
                kind = Float64
            elif len(value) <= 15:
                number = int(value)
            else:
                try:
                    number = _check_int(int(value))
                except OverflowError, ValueError:
                    return String, values
                if not -(2**53) <= number <= 2**53:
                    lossy_float |= int(float(number)) != number
        elif kind == Float64:
            if value != value.strip() or "_" in value:
                return String, values
            try:
                number = float(value)
            except ValueError:
                return String, values
        if dtype == Null:
            dtype = kind
        elif kind != dtype:
            if kind == Boolean or lossy_float:
                return String, values
            # Let the bulk converter handle mixed columns, including
            # integer tokens like -0 whose sign matters for Float64.
            dtype = Float64
            parsed = None
        if parsed is not None:
            parsed.append(number)
    if parsed is None:
        parsed = [] if schema_only else _csv_column(values, Float64)
    return dtype, parsed


def _csv_column(values, dtype):
    if dtype == String:
        return values
    if dtype == Int64:
        return [None if v is None else _check_int(int(v)) for v in values]
    if dtype == Float64:
        return [None if v is None else float(v) for v in values]
    if dtype in _INTEGERS or dtype in _FLOATS:
        return [None if v is None else _number(v, dtype) for v in values]
    if dtype == Boolean:
        result = []
        for v in values:
            if v is not None:
                if v.lower() not in ("true", "false"):
                    raise ValueError(f"invalid Boolean field {v!r}")
                v = v.lower() == "true"
            result.append(v)
        return result
    return [_typed_text(v, dtype) for v in values]


def _csv_projection(columns, names):
    if columns is None:
        return list(enumerate(names))
    if not isinstance(columns, (list, tuple, range)):
        raise TypeError("CSV columns must be a sequence of names or indices")

    if all(isinstance(name, str) for name in columns):
        indices = {name: i for i, name in enumerate(names)}
        selected = []
        for name in columns:
            if name not in indices:
                raise ValueError(f"unknown CSV column {name!r}")
            selected.append(indices[name])
    elif all(type(index) is int for index in columns):
        selected = []
        width = len(names)
        for index in columns:
            if not -width <= index < width:
                raise IndexError(f"CSV column index {index} is out of bounds")
            selected.append(index % width)
    else:
        raise TypeError("CSV columns must contain only names or only indices")
    if len(set(selected)) != len(selected):
        raise ValueError("CSV columns must be distinct")
    return [(index, names[index]) for index in selected]


def _csv_null_markers(null_values, names):
    if null_values is None:
        return {}
    if isinstance(null_values, dict):
        markers = {}
        for name, value in null_values.items():
            if name not in names:
                raise ValueError(f"unknown CSV null marker column {name!r}")
            if not isinstance(value, str):
                raise TypeError("CSV null markers must be strings")
            markers[name] = {value}
        return markers
    if isinstance(null_values, str):
        null_values = [null_values]
    if not isinstance(null_values, (list, tuple)) or not all(
        isinstance(value, str) for value in null_values
    ):
        raise TypeError(
            "null_values must be a string, a sequence of strings, or a dict"
        )
    markers = set(null_values)
    return {name: markers for name in names}


_DURATION_TEXT = re.compile(
    r"(?:(-?[0-9]+) days?, )?([0-9]{1,2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?"
)


def _typed_text(value, dtype):
    if dtype == "Duration" and isinstance(value, str):
        # Text writers use timedelta's normalized days and clock representation.
        match = _DURATION_TEXT.fullmatch(value)
        if match is None:
            raise ValueError(f"invalid Duration field {value!r}")
        days, hours, minutes, seconds, fraction = match.groups()
        if int(hours) >= 24 or int(minutes) >= 60 or int(seconds) >= 60:
            raise ValueError(f"invalid Duration field {value!r}")
        return timedelta(
            days=int(days or "0"),
            hours=int(hours),
            minutes=int(minutes),
            seconds=int(seconds),
            microseconds=int((fraction or "").ljust(6, "0")),
        )
    return _cast(value, dtype)


_CSV_BLOCK = 8192


class _TextLines:
    """Reassemble physical lines before decoding, even across UTF-8 boundaries."""

    def __init__(self, source):
        self.source = source
        self.offset = 0
        self.parts = iter(())
        self.pending = None
        self.first = True
        self.exhausted = False

    def _next_part(self):
        part = next(self.parts, None)
        if part is not None:
            return part
        if self.exhausted:
            return None

        if isinstance(self.source, bytes):
            block = self.source[self.offset : self.offset + _CSV_BLOCK]
            self.offset += len(block)
        else:
            try:
                block = self.source.read(_CSV_BLOCK)
            except TypeError:
                # Some file-like adapters expose only the read() protocol.
                block = self.source.read()
                self.exhausted = True
        if not block:
            self.exhausted = True
            return None

        # Bytes split only at CR/LF. str.splitlines would split Unicode field content.
        self.parts = iter(
            block.splitlines(True)
            if isinstance(block, bytes)
            else re.findall(r"[^\r\n]*(?:\r\n|[\r\n])|[^\r\n]+", block)
        )
        return next(self.parts)

    def read(self, *, lf_only=False):
        part = self.pending
        self.pending = None
        if part is None:
            part = self._next_part()
        if part is None:
            return None

        line = (
            part
            if part[-1:] in (b"\n", "\n")
            else self._finish_line(part, lf_only)
        )
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        if self.first:
            self.first = False
            line = line.removeprefix("\ufeff")
        return line or None

    def _finish_line(self, part, lf_only):
        pieces = []
        while part is not None:
            pieces.append(part)
            if not lf_only and part[-1:] in (b"\r", "\r"):
                # CRLF can straddle two input blocks.
                following = self._next_part()
                if following in (b"\n", "\n"):
                    pieces.append(following)
                else:
                    self.pending = following
                break
            if part[-1:] in (b"\n", "\n"):
                break
            part = self._next_part()

        return pieces[0][:0].join(pieces)


def _csv_record(lines, separator):
    line = lines.read()
    if line is None:
        return None
    content = line.rstrip("\r\n")
    if not content:
        return []
    if '"' not in content:
        return [field or None for field in content.split(separator)]

    # Parse quoted fields without the csv module's process-wide field limit.
    row = []
    pos = 0
    while True:
        if content[pos : pos + 1] == '"':
            pieces = []
            pos += 1
            while True:
                end = content.find('"', pos)
                if end < 0:
                    pieces.append(line[pos:])
                    line = lines.read()
                    if line is None:
                        raise csv.Error("unexpected end of data")
                    content = line.rstrip("\r\n")
                    pos = 0
                    continue
                pieces.append(content[pos:end])
                pos = end + 1
                if content[pos : pos + 1] != '"':
                    break
                pieces.append('"')
                pos += 1
            row.append("".join(pieces))
            if pos < len(content) and content[pos] != separator:
                raise csv.Error("expected delimiter after closing quote")
        else:
            end = content.find(separator, pos)
            if end < 0:
                row.append(content[pos:] or None)
                return row
            row.append(content[pos:end] or None)
            pos = end

        if pos == len(content):
            return row
        pos += 1


def read_csv(
    source,
    *,
    has_header=True,
    separator=",",
    schema=None,
    schema_overrides=None,
    columns=None,
    null_values=None,
    n_rows=None,
):
    """Read UTF-8 CSV from a path, bytes, or a readable stream."""
    if isinstance(source, list):
        raise TypeError("use scan_csv to read multiple CSV sources")
    return _read_csv(
        source,
        has_header=has_header,
        separator=separator,
        schema=schema,
        schema_overrides=schema_overrides,
        columns=columns,
        null_values=null_values,
        n_rows=n_rows,
    )


class _CsvParts:
    """Open one source at a time, keeping CSV records within file boundaries."""

    def __init__(self, sources, has_header):
        self.sources = iter(sources)
        self.has_header = has_header
        self.header = None
        self.lines = None
        self.stream = None

    def close(self):
        self.lines = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def record(self, separator):
        while True:
            if self.lines is None:
                source = next(self.sources, None)
                if source is None:
                    return None
                if isinstance(source, bytes):
                    self.lines = _TextLines(source)
                else:
                    # Keep this handle across records. _read_csv closes it
                    # in finally on errors and early termination.
                    self.stream = Path(source).open("rb")  # noqa: SIM115
                    self.lines = _TextLines(self.stream)
                if self.has_header:
                    header = _csv_record(self.lines, separator)
                    if header is None:
                        self.close()
                        continue
                    if self.header is None:
                        self.header = header
                        return header
                    if self.header != header:
                        raise ValueError("CSV headers must match across files")
            row = _csv_record(self.lines, separator)
            if row is not None:
                return row
            self.close()


def _read_csv(source, **options):
    if isinstance(source, (str, Path)) or hasattr(source, "__fspath__"):
        with Path(source).open("rb") as stream:
            return _parse_csv(_TextLines(stream), _csv_record, **options)
    if isinstance(source, list):
        parts = _CsvParts(source, options.get("has_header", True))
        try:
            return _parse_csv(parts, _CsvParts.record, **options)
        finally:
            parts.close()
    return _parse_csv(_TextLines(source), _csv_record, **options)


def _parse_csv(
    lines,
    record,
    *,
    has_header=True,
    separator=",",
    schema=None,
    schema_overrides=None,
    columns=None,
    null_values=None,
    n_rows=None,
    sink=None,
    limit=None,
    schema_only=False,
):
    """Deliver typed batches to a lazy query or return a materialized frame."""
    from piko._frame import _frame

    if n_rows is not None and (type(n_rows) is not int or n_rows < 0):
        raise ValueError("n_rows must be a non-negative integer")
    # Keep the standard dialect checks for invalid delimiters.
    csv.reader((), delimiter=separator)

    names = list(schema or {})
    first = None
    leading_blanks = 0
    if has_header:
        header = record(lines, separator)
        if header is not None:
            names = header
    elif schema is None:
        # Only records within the requested prefix can establish the width.
        while n_rows is None or leading_blanks < n_rows:
            first = record(lines, separator)
            if first is None or first:
                break
            leading_blanks += 1
        names = [f"column_{i + 1}" for i in range(len(first or []))]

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
    projection = _csv_projection(columns, names)
    markers = _csv_null_markers(null_values, names)
    if columns is not None and not projection:
        return _frame({}, {}, 0)

    width = len(names)
    if leading_blanks and width > 1:
        raise ValueError("CSV row width differs from the header")
    declared = dict(schema or {})
    declared.update(schema_overrides or {})
    data = {name: [None] * leading_blanks for _, name in projection}
    if schema_only:
        # Keep declared columns in the output order, but read values only
        # for columns whose types must be inferred.
        projection = [
            (i, name) for i, name in projection if name not in declared
        ]
        if not projection:
            n_rows = 0

    if limit is not None or sink is not None:
        if not data or any(
            name not in declared or not _valid_dtype(declared[name])
            for name in data
        ):
            # A header may reveal columns missing from schema_overrides.
            # Inference needs the entire source, so fall back to a full read.
            sink = None
            limit = None
        elif sink is None or limit == 0:
            n_rows = limit
            sink = None
    # Convert known non-text columns in batches so raw strings do not pile up.
    typed = {
        name: []
        for name in data
        if not schema_only
        and name in declared
        and declared[name] != String
        and _valid_dtype(declared[name])
    }
    errors = {}

    def apply_markers(name, values):
        missing = markers.get(name)
        return (
            [None if v in missing else v for v in values]
            if missing
            else values
        )

    def emit_batch():
        types = {name: declared[name] for name in data}
        batch = {
            name: _csv_column(apply_markers(name, values), types[name])
            for name, values in data.items()
        }
        sink.consume(_frame(batch, types, len(data[projection[0][1]])))
        for name in data:
            data[name] = []

    # At most one match per input row. Shrink the batch near the limit
    # so malformed records beyond the requested prefix stay unread.
    batch_size = (
        getattr(sink, "batch_size", 2048)
        if limit is None
        else min(2048, limit)
    )
    pending = 0
    height = leading_blanks
    while n_rows is None or height < n_rows:
        if first:
            row, first = first, None
        else:
            row = record(lines, separator)
            if row is None:
                break

        # A one-column null record is a blank physical line.
        if not row and width == 1:
            row = [None]
        if len(row) > width or (not row and width > 1):
            raise ValueError("CSV row width differs from the header")
        if len(row) < width:
            row += [None] * (width - len(row))
        for index, name in projection:
            data[name].append(row[index])
        height += 1
        if sink is not None:
            pending += 1
            if pending == batch_size:
                emit_batch()
                pending = 0
                if limit is not None:
                    if not sink.remaining:
                        return None
                    batch_size = min(2048, sink.remaining)
        elif typed and height % 2048 == 0:
            for name, result in typed.items():
                values = data[name]
                if name not in errors:
                    try:
                        result.extend(
                            _csv_column(
                                apply_markers(name, values), declared[name]
                            )
                        )
                    except (ValueError, TypeError, OverflowError) as error:
                        # Keep parse errors first, then report conversion errors in column order.
                        errors[name] = error
                values.clear()

    if sink is not None:
        if not height or pending:
            emit_batch()
        return None

    types = {}
    for name, values in data.items():
        if name in errors:
            raise errors[name]
        values = apply_markers(name, values)
        if name not in declared:
            types[name], converted = _infer_csv_column(values, schema_only)
            data[name] = [] if schema_only else converted
            continue
        dtype = declared[name]
        if not _valid_dtype(dtype):
            raise ValueError(f"unknown type {dtype!r} for column {name!r}")
        types[name] = dtype
        if schema_only:
            data[name] = []
            continue
        converted = _csv_column(values, dtype)
        if typed.get(name):
            typed[name].extend(converted)
            converted = typed[name]
        data[name] = converted

    # Conversion has already validated each column. Going through row
    # dictionaries here would transpose and validate the same data again.
    return _frame(data, types, 0 if schema_only else height)


class _TextBuffer:
    def __init__(self):
        self.parts = []

    def write(self, text):
        self.parts.append(text)
        return len(text)


def _text_datetime(value):
    # Monty can read whole-second offsets. Preserve finer-offset instants in UTC.
    offset = value.utcoffset()
    if offset is not None and offset.microseconds:
        return value.astimezone(_UTC)
    return value


def _csv_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, datetime):
        return _text_datetime(value)
    return value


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
    columns = [
        map(_csv_value, values)
        if frame._schema[name] in (Boolean, "Datetime")
        else values
        for name, values in frame._columns.items()
    ]
    for row in _iter_column_rows(columns, frame._height):
        # Quoted empty strings must remain distinguishable from unquoted nulls.
        if row == (None,):
            writer.writerow([])
            continue
        row_writer = quoted if "" in row else writer
        row_writer.writerow(row)
    return _write("".join(buffer.parts), file)


def _json_input_value(value, dtype):
    if value is None or dtype is None:
        return value
    if isinstance(value, list) and _is_list(dtype):
        return [_json_input_value(item, dtype[5:-1]) for item in value]
    if isinstance(value, dict) and _is_struct(dtype):
        return {
            field: _json_input_value(value.get(field), field_dtype)
            for field, field_dtype in _struct_fields(dtype).items()
        }
    if dtype in ("Date", "Datetime", "Duration") and type(value) in (str, int):
        return _typed_text(value, dtype)
    if dtype == "String" and type(value) is int:
        # JSON identifiers can exceed Int64 while still having an exact text form.
        return str(value)
    if dtype == "String" and type(value) in (bool, float):
        return _cast(value, dtype)
    return value


def _json_input_column(name, values, dtype, declared):
    if dtype not in (None, *_INTEGERS, Boolean, *_FLOATS, Null):
        values = [_json_input_value(value, dtype) for value in values]
    return _input_column(name, values, dtype, promote_numeric=declared)


def read_json(source, *, schema=None):
    """Read a JSON array of records from a path, bytes, or a readable stream."""
    from piko._construct import _constructor_schema, from_dicts
    from piko._frame import _frame

    records = json.loads(_text(source))
    if schema is None:
        return from_dicts(records)
    if not isinstance(records, list):
        raise TypeError("JSON input must be an array of record objects")
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"JSON record {i} must be an object")
    types = _constructor_schema(schema)
    data = {}
    for name, dtype in types.items():
        types[name], data[name] = _json_input_column(
            name, [record.get(name) for record in records], dtype, True
        )
    return _frame(data, types, len(records))


def read_ndjson(source, *, schema=None):
    """Read one JSON object per line from a path, bytes, or a readable stream."""
    from piko._construct import _append_record, _constructor_schema
    from piko._frame import _frame

    if isinstance(source, (str, Path)) or hasattr(source, "__fspath__"):
        with Path(source).open("rb") as stream:
            return read_ndjson(stream, schema=schema)

    types = _constructor_schema(schema)
    data = {name: [] for name in types}
    reader = _TextLines(source)
    height = number = 0
    # Only LF delimits records. Unicode separators can occur inside JSON strings.
    while (line := reader.read(lf_only=True)) is not None:
        number += 1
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
        _append_record(data, record, height, infer_names=schema is None)
        height += 1
    for name, values in data.items():
        types[name], data[name] = _json_input_column(
            name, values, types.get(name), schema is not None
        )
    return _frame(data, types, height)


def _json_value(value):
    # JSON has no representations for NaN and infinity.
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, datetime):
        return _text_datetime(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, timedelta):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {name: _json_value(item) for name, item in value.items()}
    return value


def _json_records(frame):
    columns = [
        (
            name,
            values,
            frame._schema[name] not in (Null, Boolean, String, *_INTEGERS),
        )
        for name, values in frame._columns.items()
    ]

    def record(row):
        return {
            name: _json_value(values[row]) if convert else values[row]
            for name, values, convert in columns
        }

    return map(record, range(frame._height))


def _json_dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_json(frame, file):
    return _write(_json_dump(list(_json_records(frame))), file)


def write_ndjson(frame, file):
    return _write(
        "".join(_json_dump(record) + "\n" for record in _json_records(frame)),
        file,
    )
