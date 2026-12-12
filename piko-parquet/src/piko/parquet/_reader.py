"""Decode selected column chunks from Parquet V1 and V2 data pages."""

import json
from pathlib import Path

from piko.parquet import _gzip, _lz, _snappy, _zstd
from piko.parquet._compact import Reader
from piko.parquet._encoding import (
    BIT_PACKED,
    MAX_PAGE_ROWS,
    PLAIN,
    PLAIN_DICTIONARY,
    RLE,
    bit_packed,
    decode_runs,
    decode_values,
)
from piko.parquet._nested import Levels, assemble, for_read, schema_roots
from piko.parquet._statistics import excluded

import piko as pk
from piko._frame import _frame


def _decompress(data, size, codec, zstd_dict):
    if codec in (1, 2, 7):
        return {1: _snappy, 2: _gzip, 7: _lz}[codec].decompress(data, size)
    if codec == 6:
        return _zstd.decompress(data, size, zstd_dict)
    if codec:
        name = {3: "lzo", 4: "brotli", 5: "legacy LZ4"}.get(codec, codec)
        raise NotImplementedError(f"unsupported Parquet compression {name}")
    if len(data) != size:
        raise ValueError("invalid Parquet page size")
    return data


def _levels(source, maximum, count, length=None, encoding=RLE):
    if maximum == 0:
        if length:
            raise ValueError("unexpected Parquet levels")
        return [0] * count
    if encoding == BIT_PACKED:
        values = bit_packed(source, count, maximum.bit_length())
    elif encoding == RLE:
        if length is None:
            length = source.uint(4)
        values = decode_runs(
            Reader(source.take(length)), count, maximum.bit_length()
        )
    else:
        raise ValueError("invalid Parquet level encoding")
    if max(values) > maximum:
        raise ValueError("Parquet level exceeds schema")
    return values


def _data_page(header, body, codec, leaf, dictionary, remaining, zstd_dict):
    v2 = header[1] == 3
    details = header[8 if v2 else 5]
    count = details[1]
    if not 0 < count <= remaining:
        raise ValueError("invalid Parquet page entry count")
    if count > MAX_PAGE_ROWS:
        raise ValueError("Parquet data page exceeds 2**24 entries")

    # V2 leaves both level streams uncompressed. V1 compresses their length
    # prefixes and payload together with the non-null values.
    if v2:
        source = Reader(body)
        repetitions = _levels(source, leaf.repetition, count, details[6])
        definitions = _levels(source, leaf.definition, count, details[5])
        encoding = details[4]
        data = _decompress(
            body[source.pos :],
            header[2] - source.pos,
            codec if details.get(7, True) else 0,
            zstd_dict,
        )
    else:
        source = Reader(_decompress(body, header[2], codec, zstd_dict))
        repetitions = _levels(
            source, leaf.repetition, count, encoding=details[4]
        )
        definitions = _levels(
            source, leaf.definition, count, encoding=details[3]
        )
        encoding = details[2]
        data = source.data[source.pos :]

    present = definitions.count(leaf.definition)
    rows = repetitions.count(0)
    if v2 and (
        details[3] != rows
        or (not leaf.repetition and details[2] != count - present)
    ):
        raise ValueError("inconsistent Parquet V2 page counts")
    if leaf.dtype == pk.Null and present:
        raise ValueError("non-null value in Parquet null column")
    values = decode_values(
        data,
        present,
        leaf.physical,
        leaf.dtype,
        encoding,
        dictionary,
        leaf.size,
    )
    levels = leaf.levels
    if levels.definitions:
        levels.definitions.extend(definitions)
        levels.repetitions.extend(repetitions)
        levels.values.extend(values)
    else:
        levels.definitions = definitions
        levels.repetitions = repetitions
        levels.values = values
    return rows


def _column(file, chunk, leaf, rows, limit):
    data, end = file.data, file.end
    if chunk.get(1):
        # File paths come from untrusted metadata. Resolve only explicit inputs.
        name = chunk[1].decode("utf-8")
        data = file.external_files.get(name)
        if not isinstance(data, bytes):
            raise ValueError(f"expected external_files bytes for {name!r}")
        end = len(data)
    metadata = chunk[3]
    count = metadata[5]
    if (
        metadata[1] != leaf.physical
        or metadata[3] != leaf.path
        or count < rows
        or (not leaf.repetition and count != rows)
    ):
        raise ValueError("Parquet column metadata does not match schema")
    start = metadata.get(11, metadata[9])
    if start < 4 or metadata[7] < 0 or start + metadata[7] > end:
        raise ValueError("invalid Parquet column offset")
    source = Reader(_range(data, start, metadata[7]))
    dictionary = None
    leaf.levels = Levels()
    decoded = 0
    # A V1 page can split a list, so wait for the next row boundary.
    needed = min(limit + int(leaf.repetition > 0), rows)
    while len(leaf.levels.definitions) < count:
        header = source.record()
        body = source.take(header[3])
        if 4 in header and _gzip.crc32(body) != (header[4] & 0xFFFFFFFF):
            raise ValueError("invalid Parquet page checksum")
        if header[1] == 2:
            details = header[7]
            if (
                dictionary is not None
                or leaf.levels.definitions
                or not 0 <= details[1] <= count
            ):
                raise ValueError("invalid Parquet dictionary page")
            if details[2] not in (PLAIN, PLAIN_DICTIONARY):
                raise NotImplementedError(
                    "unsupported Parquet dictionary encoding"
                )
            raw = _decompress(body, header[2], metadata[4], file.zstd_dict)
            dictionary = decode_values(
                raw,
                details[1],
                leaf.physical,
                leaf.dtype,
                PLAIN,
                None,
                leaf.size,
            )
        elif header[1] in (0, 3):
            decoded += _data_page(
                header,
                body,
                metadata[4],
                leaf,
                dictionary,
                count - len(leaf.levels.definitions),
                file.zstd_dict,
            )
            if decoded >= needed and needed < rows:
                break
        else:
            raise NotImplementedError(
                f"unsupported Parquet page type {header[1]}"
            )
    if decoded < needed or decoded > rows:
        raise ValueError("inconsistent Parquet row count")


def _selection(names, columns):
    if columns is None:
        return list(range(len(names)))
    if not isinstance(columns, (list, tuple, range)) or not columns:
        raise ValueError(
            "expected a nonempty sequence of Parquet column names or indices"
        )
    if all(isinstance(c, str) for c in columns):
        indices = [names.index(c) for c in columns]
    elif all(type(c) is int for c in columns):
        if any(c < 0 or c >= len(names) for c in columns):
            raise IndexError("Parquet column index out of bounds")
        indices = list(columns)
    else:
        raise TypeError("expected only Parquet column names or only indices")
    if len(indices) != len(set(indices)):
        raise ValueError("Parquet columns must be distinct")
    return indices


def _range(data, start, size):
    if isinstance(data, bytes):
        return data[start : start + size]
    data.seek(start)
    result = data.read(size)
    if len(result) != size:
        raise ValueError("truncated Parquet file")
    return result


class ParquetFile:
    """Read the footer and seek only to selected chunks when possible."""

    def __init__(
        self, data, int96_as_ns=False, zstd_dict=None, external_files=None
    ):
        self.zstd_dict = (
            _zstd.Dictionary(zstd_dict) if zstd_dict is not None else None
        )
        self.external_files = external_files or {}
        if not isinstance(data, bytes):
            if hasattr(data, "seekable") and data.seekable():
                size = data.seek(0, 2)
            else:
                # Mounted files on Monty 1.7 do not implement seek.
                data = data.read()
                if not isinstance(data, bytes):
                    raise TypeError("expected a binary Parquet stream")
        if isinstance(data, bytes):
            size = len(data)
        if size < 12 or _range(data, 0, 4) != b"PAR1":
            raise ValueError("invalid Parquet magic bytes")
        end = size - 8
        trailer = _range(data, end, 8)
        if trailer[-4:] != b"PAR1":
            raise ValueError("invalid Parquet magic bytes")
        offset = end - Reader(trailer).uint(4)
        if offset < 4:
            raise ValueError("invalid Parquet footer size")
        reader = Reader(_range(data, offset, end - offset))
        footer = reader.record()
        if reader.pos != reader.end or not footer[2]:
            raise ValueError("invalid Parquet footer")

        self.data = data
        self.end = offset
        self.fields = footer[2]
        self.locations, self.width = schema_roots(self.fields)
        hints = {}
        for pair in footer.get(5, []):
            if pair[1] == b"piko:types":
                hints = json.loads(pair[2].decode("utf-8"))
        if hints or int96_as_ns:
            index = 0
            for field in self.fields:
                if 1 in field:
                    field["int96_ns"] = int96_as_ns
                    field["piko"] = hints.get(str(index))
                    index += 1
        self.groups = footer[4]
        self.height = footer[3]
        if (
            any(group[3] < 0 for group in self.groups)
            or sum(group[3] for group in self.groups) != self.height
        ):
            raise ValueError("invalid Parquet row group sizes")

    def roots(self, columns):
        names = list(self.locations)
        selected = _selection(names, columns)
        return [
            for_read(self.fields, self.locations[names[i]]) for i in selected
        ]

    def _group(self, group, count, roots, predicates):
        # The filter column may be decoded first. Keep the output in
        # projection order regardless of the order of the reads.
        batch = dict.fromkeys(roots)

        def read_column(root):
            for leaf in root.leaves:
                _column(self, group[1][leaf.index], leaf, group[3], count)
            batch[root.name] = assemble(root, count)
            for leaf in root.leaves:
                leaf.levels = None
            return batch[root.name]

        # A filter without statistics can inspect its own column first.
        # Keep that column for the sink if the group survives.
        if predicates and excluded(predicates, roots, group, read_column):
            return None
        for name, root in roots.items():
            if batch[name] is None:
                read_column(root)
        return batch

    def read(self, columns, n_rows, sink=None, predicates=(), expected=None):
        try:
            return self._read(columns, n_rows, sink, predicates, expected)
        except (KeyError, AttributeError, OverflowError) as error:
            raise ValueError("invalid Parquet metadata") from error

    def _read(self, columns, n_rows, sink, predicates, expected):
        if n_rows is not None and (type(n_rows) is not int or n_rows < 0):
            raise ValueError("n_rows must be a nonnegative integer")
        roots = self.roots(columns)
        schema = {root.name: root.dtype for root in roots}
        by_name = {root.name: root for root in roots}
        if expected is not None and list(expected.items()) != list(
            schema.items()
        ):
            raise ValueError("Parquet inputs have different schemas")
        values = None
        remaining = self.height if n_rows is None else min(n_rows, self.height)
        consumed = False
        for group in self.groups:
            if not remaining:
                break
            count = min(group[3], remaining)
            if not count:
                continue
            if len(group[1]) != self.width:
                raise ValueError("inconsistent Parquet row group column count")
            remaining -= count
            batch = self._group(group, count, by_name, predicates)
            if batch is None:
                continue
            if sink is not None:
                sink.consume(_frame(batch, schema, count))
                consumed = True
                left = getattr(sink, "remaining", None)
                if left is not None and left <= 0:
                    break
            elif values is None:
                values = batch
            else:
                for name in schema:
                    values[name].extend(batch[name])

        if not consumed:
            if values is None:
                values = {name: [] for name in schema}
            result = _frame(values, schema, len(values[roots[0].name]))
            if sink is None:
                return result
            sink.consume(result)
        return schema, self.height


def _with_file(source, options, visit):
    def opened(data):
        try:
            file = ParquetFile(data, **options)
        except (KeyError, AttributeError, OverflowError) as error:
            raise ValueError("invalid Parquet metadata") from error
        return visit(file)

    if isinstance(source, bytes) or hasattr(source, "read"):
        return opened(source)
    with Path(source).open("rb") as stream:
        return opened(stream)


def read_parquet(
    source,
    *,
    columns=None,
    n_rows=None,
    int96_as_ns=False,
    zstd_dict=None,
    external_files=None,
):
    """Read a Parquet frame from a path, binary stream, or bytes.

    Select top-level columns by name or position in the desired order. Set
    n_rows=0 to read only the schema. Non-seekable streams are buffered in
    memory.

    For external column chunks, supply a mapping from stored paths to bytes in
    external_files. The reader never opens paths from file metadata.
    """
    options = {
        "int96_as_ns": int96_as_ns,
        "zstd_dict": zstd_dict,
        "external_files": external_files,
    }
    return _with_file(source, options, lambda file: file.read(columns, n_rows))


def _scan_into(sources, columns, options, plan):
    def start(file):
        empty = file.read(columns, 0)
        projected, limit, sink, predicates, tail = plan(empty.schema)
        selected = projected or columns
        result = file.read(selected, limit, sink, predicates)
        return (selected, limit, sink, predicates, tail), result

    scan, (schema, height) = _with_file(sources[0], options, start)
    selected, limit, sink, predicates, tail = scan

    def consume(file):
        return file.read(selected, limit, sink, predicates, schema)

    for part in sources[1:]:
        if limit is not None:
            limit -= height
            if limit <= 0:
                break
        left = getattr(sink, "remaining", None)
        if left is not None and left <= 0:
            break
        _, height = _with_file(part, options, consume)
    return sink.finish(), tail
