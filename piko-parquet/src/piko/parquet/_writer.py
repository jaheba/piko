"""Write Parquet V1 pages with optional dictionaries and compression."""

import json
from pathlib import Path

from piko.parquet import _gzip, _lz, _snappy, _zstd
from piko.parquet._compact import (
    BINARY,
    I32,
    I64,
    LIST,
    STRUCT,
    little,
    record,
)
from piko.parquet._encoding import (
    DELTA_BINARY_PACKED,
    MAX_PAGE_ROWS,
    PLAIN,
    RLE,
    RLE_DICTIONARY,
    encode_delta,
    encode_plain,
    encode_runs,
)
from piko.parquet._nested import for_write, shred
from piko.parquet._statistics import statistics

import piko as pk

_CODECS = {"uncompressed": 0, "snappy": 1, "gzip": 2, "zstd": 6, "lz4": 7}


def _page(data, codec, count, encoding, zstd_dict, dictionary=False):
    payload = data
    if codec == 6:
        payload = _zstd.compress(data, zstd_dict)
    elif codec:
        payload = {1: _snappy, 2: _gzip, 7: _lz}[codec].compress(data)
    details = record(
        (1, I32, count),
        (2, I32, encoding),
        (3, I32, None if dictionary else RLE),
        (4, I32, None if dictionary else RLE),
    )
    header = record(
        (1, I32, 2 if dictionary else 0),
        (2, I32, len(data)),
        (3, I32, len(payload)),
        (7 if dictionary else 5, STRUCT, details),
    )
    return header + payload, len(header) + len(data)


def _levels(values, maximum):
    if not maximum:
        return b""
    data = encode_runs(values, maximum.bit_length())
    return little(len(data), 4) + data


def _chunk(leaf, start, codec, zstd_dict, page_entries):
    dtype = leaf.dtype
    entries = leaf.levels
    present = entries.values
    count = len(entries.definitions)
    encodings = [RLE]
    dictionary = b""
    size = 0
    # Dictionaries belong to a whole chunk. Use plain pages for large
    # chunks to avoid allocating a chunk-sized table of indices.
    if count <= page_entries and dtype in (pk.String, pk.Binary) and present:
        lookup = {}
        indices = [lookup.setdefault(v, len(lookup)) for v in present]
        if len(lookup) < len(present):
            width = max(1, (len(lookup) - 1).bit_length())
            encoded = bytes([width]) + encode_runs(indices, width)

            def length(v):
                return 4 + len(v.encode("utf-8") if dtype == pk.String else v)

            # Each duplicate saves at least its four-byte length prefix.
            overhead = len(encoded) + 24
            if 4 * (len(present) - len(lookup)) > overhead or (
                sum(length(v) for v in lookup) + overhead
                < sum(length(v) for v in present)
            ):
                dictionary, size = _page(
                    encode_plain(list(lookup), dtype),
                    codec,
                    len(lookup),
                    PLAIN,
                    zstd_dict,
                    True,
                )
                encodings.append(PLAIN)

    pages = [dictionary]
    offset = 0
    for first in range(0, count, page_entries):
        last = first + page_entries
        if count <= page_entries:
            repetitions, definitions = entries.repetitions, entries.definitions
            values = present
        else:
            repetitions, definitions = (
                entries.repetitions[first:last],
                entries.definitions[first:last],
            )
            # Repeated values may span V1 pages. Only fully defined
            # entries consume bytes from the physical value stream.
            end = offset + definitions.count(leaf.definition)
            values = present[offset:end]
            offset = end
        levels = _levels(repetitions, leaf.repetition) + _levels(
            definitions, leaf.definition
        )
        encoding = PLAIN
        if dictionary:
            data = encoded
            encoding = RLE_DICTIONARY
        else:
            data = (
                encode_delta(values, leaf.physical, dtype) if codec else None
            )
            if data is None:
                data = encode_plain(values, dtype, leaf.physical)
            else:
                encoding = DELTA_BINARY_PACKED
        if encoding not in encodings:
            encodings.append(encoding)
        page, length_bytes = _page(
            levels + data,
            codec,
            len(definitions),
            encoding,
            zstd_dict,
        )
        size += length_bytes
        pages.append(page)
    payload = b"".join(pages)
    # ColumnMetaData offsets refer to page headers, sizes include the headers.
    metadata = record(
        (1, I32, leaf.physical),
        (2, LIST, (I32, encodings)),
        (3, LIST, (BINARY, leaf.path)),
        (4, I32, codec),
        (5, I64, count),
        (6, I64, size),
        (7, I64, len(payload)),
        (9, I64, start + len(dictionary)),
        (11, I64, start if dictionary else None),
        (12, STRUCT, statistics(leaf)),
    )
    return payload, record((2, I64, 0), (3, STRUCT, metadata)), size


def write_parquet(
    frame,
    file=None,
    *,
    compression="uncompressed",
    row_group_size=None,
    use_deprecated_int96_timestamps=False,
    use_legacy_lists=False,
    zstd_dict=None,
    page_entries=65536,
):
    """Encode a frame as Parquet bytes or write it to a path or binary stream.

    Omit file to return bytes. Writing to a destination returns None.
    Compression defaults to uncompressed and also supports snappy, gzip, lz4,
    and zstd.

    Use row_group_size to limit rows per group and page_entries to limit
    entries per page. If you supply a Zstandard dictionary, keep it for reading
    the file.
    """
    if compression not in _CODECS:
        raise ValueError(
            "compression must be 'uncompressed', 'snappy', 'gzip', 'lz4' or 'zstd'"
        )
    if zstd_dict is not None:
        if compression != "zstd":
            raise ValueError("zstd_dict requires Zstandard compression")
        zstd_dict = _zstd.Dictionary(zstd_dict)
    if row_group_size is None:
        row_group_size = 65536
    if type(row_group_size) is not int or row_group_size < 1:
        raise ValueError("row_group_size must be a positive integer")
    if type(page_entries) is not int or not 1 <= page_entries <= MAX_PAGE_ROWS:
        raise ValueError("page_entries must be between 1 and 2**24")
    if not frame.width:
        raise ValueError("Parquet requires at least one column")

    schema = [record((4, BINARY, b"schema"), (5, I32, frame.width))]
    roots = [
        for_write(
            name, dtype, use_deprecated_int96_timestamps, use_legacy_lists
        )
        for name, dtype in frame._schema.items()
    ]

    # Shredding only reads cells. Export would copy every nested field
    # into lists and dictionaries before the first row group is written.
    columns = frame._columns
    parts = [b"PAR1"]
    offset = 4
    groups = []
    for first in range(0, frame.height, row_group_size):
        last = min(first + row_group_size, frame.height)
        chunks = []
        size = 0
        start = offset
        for root in roots:
            shred(root, columns[root.name][first:last])
            for leaf in root.leaves:
                payload, chunk, length = _chunk(
                    leaf, offset, _CODECS[compression], zstd_dict, page_entries
                )
                parts.append(payload)
                chunks.append(chunk)
                offset += len(payload)
                size += length
                leaf.levels = None
        groups.append(
            record(
                (1, LIST, (STRUCT, chunks)),
                (2, I64, size),
                (3, I64, last - first),
                (5, I64, start),
                (6, I64, offset - start),
            )
        )

    # Timestamp awareness is known only after visiting non-null values.
    for root in roots:
        root.schema(schema)
    # The min_value/max_value fields use Parquet's type-defined ordering.
    orders = [
        record((1, STRUCT, record())) for root in roots for _ in root.leaves
    ]
    # Parquet has no native 128-bit integer or microsecond duration type.
    # Record only those exceptions, indexed by physical column order.
    hints = {
        str(i): leaf.dtype
        for i, leaf in enumerate(
            [leaf for root in roots for leaf in root.leaves]
        )
        if leaf.dtype in (pk.Int128, pk.UInt128, pk.Duration)
    }
    metadata = None
    if hints:
        metadata = (
            STRUCT,
            [
                record(
                    (1, BINARY, b"piko:types"),
                    (2, BINARY, json.dumps(hints).encode("utf-8")),
                )
            ],
        )
    footer = record(
        (1, I32, 1),
        (2, LIST, (STRUCT, schema)),
        (3, I64, frame.height),
        (4, LIST, (STRUCT, groups)),
        (5, LIST, metadata),
        (6, BINARY, b"piko-parquet"),
        (7, LIST, (STRUCT, orders)),
    )
    parts.extend([footer, little(len(footer), 4), b"PAR1"])
    result = b"".join(parts)
    if file is None:
        return result
    if hasattr(file, "write"):
        file.write(result)
    else:
        Path(file).write_bytes(result)
    return None
