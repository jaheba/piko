"""Cross-check typed Parquet workloads against PyArrow, outside the timer."""

from decimal import Decimal
from functools import partial
from inspect import getsource
from io import BytesIO
from statistics import median

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import piko as pk


def cases(size):
    # Exercise both common map keys and the duplicate-key edge case.
    def column(dtype, value):
        return pa.array(
            [None if i % 11 == 0 else value(i) for i in range(size)],
            type=dtype,
        )

    yield (
        "map",
        column(
            pa.map_(pa.string(), pa.int64()),
            lambda i: [] if i % 7 == 0 else [("x", i), ("z", None), ("y", -i)],
        ),
    )
    yield (
        "duplicate-map",
        column(
            pa.map_(pa.string(), pa.int64()),
            lambda i: [] if i % 7 == 0 else [("x", i), ("x", None), ("y", -i)],
        ),
    )
    yield (
        "decimal",
        column(
            pa.decimal128(38, 4),
            lambda i: Decimal(
                f"-123456789012345678901234567890.{i % 10000:04d}"
            ),
        ),
    )
    yield (
        "binary",
        column(
            pa.binary(),
            lambda i: (
                b"" if i % 7 == 0 else b"\xff\0" + i.to_bytes(8, "little")
            ),
        ),
    )
    yield (
        "int96",
        column(pa.timestamp("ns"), lambda i: (i - size // 2) * 1000000001),
    )
    yield (
        "legacy-list",
        column(
            pa.list_(pa.int32()),
            lambda i: [] if i % 7 == 0 else [i, -i, i + 1],
        ),
    )
    yield (
        "timestamp-ns",
        column(
            pa.timestamp("ns", tz="UTC"),
            lambda i: (i - size // 2) * 1000000001,
        ),
    )
    yield (
        "time-ns",
        column(pa.time64("ns"), lambda i: i * 123457 % 86400000000000),
    )
    yield "uint64", column(pa.uint64(), lambda i: 2**64 - 1 - i)
    yield "float32", column(pa.float32(), lambda i: i / 7)
    yield "delta-int", column(pa.int64(), lambda i: i * i)
    yield "delta-length", column(pa.binary(), lambda i: b"\xff" * (i % 13))
    yield "delta-prefix", column(pa.string(), lambda i: f"customer-{i}")
    yield "byte-split", column(pa.float32(), lambda i: i / 7)
    yield (
        "zstd-dict",
        column(
            pa.binary(), lambda i: f"customer-{i % 101} / invoice-{i}".encode()
        ),
    )


_ENCODINGS = {
    "delta-int": "DELTA_BINARY_PACKED",
    "delta-length": "DELTA_LENGTH_BYTE_ARRAY",
    "delta-prefix": "DELTA_BYTE_ARRAY",
    "byte-split": "BYTE_STREAM_SPLIT",
}


def arrow_write(table, group_size, int96, encoding=None):
    output = pa.BufferOutputStream()
    pq.write_table(
        table,
        output,
        compression="snappy",
        row_group_size=group_size,
        use_deprecated_int96_timestamps=int96,
        use_dictionary=encoding is None,
        column_encoding=encoding,
    )
    return output.getvalue().to_pybytes()


def arrow_read(data):
    return pq.ParquetFile(pa.BufferReader(data)).read()


def expected_values(name, array):
    if name in ("timestamp-ns", "int96", "time-ns"):
        return array.cast(pa.int64()).to_pylist()
    values = array.to_pylist()
    if name in ("map", "duplicate-map"):
        return [
            None if row is None else [{"key": k, "value": v} for k, v in row]
            for row in values
        ]
    return values


def polars_write(frame, group_size):
    output = BytesIO()
    frame.write_parquet(
        output, compression="snappy", row_group_size=group_size
    )
    return output.getvalue()


def operation(pk, data, frame, name, group_size, write, dictionary):
    if dictionary:
        if write:
            return lambda: frame.write_parquet(
                compression="zstd",
                zstd_dict=dictionary,
                row_group_size=group_size,
            )
        return lambda: pk.read_parquet(data, zstd_dict=dictionary)
    if write:
        return lambda: frame.write_parquet(
            compression="snappy",
            row_group_size=group_size,
            use_deprecated_int96_timestamps=name == "int96",
            use_legacy_lists=name == "legacy-list",
        )
    return lambda: pk.read_parquet(data, int96_as_ns=name == "int96")


def verify_arrow(result, array, name):
    if isinstance(result, bytes):
        file = pq.ParquetFile(pa.BufferReader(result))
        if name == "int96":
            assert file.schema.column(0).physical_type == "INT96"
        if name == "legacy-list":
            assert file.schema.column(0).max_definition_level == 2
        result = file.read()
    actual = result.column(0).combine_chunks()
    # Polars uses large offsets for strings, bytes and lists.
    assert actual.cast(array.type).equals(array), name


def validate_zstd(data, dictionary, expected):
    # Arrow has no Parquet dictionary parameter. Check the compressed
    # page payloads with the stdlib Zstandard decoder as well as Piko.
    from compression import zstd

    from piko_parquet._compact import Reader
    from piko_parquet._reader import ParquetFile

    trained = zstd.ZstdDict(dictionary)
    for group in ParquetFile(data).groups:
        metadata = group[1][0][3]
        start = metadata.get(11, metadata[9])
        pages = Reader(data, start, start + metadata[7])
        while pages.pos < pages.end:
            header = pages.record()
            raw = zstd.decompress(pages.take(header[3]), zstd_dict=trained)
            assert len(raw) == header[2]
    assert (
        pk.read_parquet(data, zstd_dict=dictionary)["x"].to_list() == expected
    )


def compare(
    directory, size, group_size, repeat, session, mounts, writer, measure
):
    if session is not None:
        session.feed_run(
            "import piko as pk\nfrom time import perf_counter\nfrom pathlib import Path\n"
            + getsource(operation)
            + getsource(measure),
            mount=mounts,
        )
    for name, array in cases(size):
        table = pa.table({"x": array})
        expected = expected_values(name, array)
        int96 = name == "int96"
        legacy = name == "legacy-list"
        encoding = _ENCODINGS.get(name)
        dictionary = None
        if legacy:
            # Arrow always emits three-level LIST. Share Piko's two-level file.
            data = pk.DataFrame(
                {"x": expected}, schema={"x": pk.List(pk.Int32)}
            ).write_parquet(
                compression="snappy",
                row_group_size=group_size,
                use_legacy_lists=True,
            )
            verify_arrow(data, array, name)
        elif name == "zstd-dict":
            from compression import zstd

            training = [
                f"customer-{i % 101} / invoice-{i + size}".encode()
                for i in range(500)
            ]
            dictionary = zstd.train_dict(training, 2048).dict_content
            data = pk.DataFrame(
                {"x": expected}, schema={"x": pk.Binary}
            ).write_parquet(
                compression="zstd",
                zstd_dict=dictionary,
                row_group_size=group_size,
            )
            validate_zstd(data, dictionary, expected)
        else:
            data = arrow_write(table, group_size, int96, encoding)

        frame = pk.read_parquet(data, int96_as_ns=int96, zstd_dict=dictionary)
        if session is not None:
            (directory / "input").write_bytes(data)
            session.feed_run(
                f"data=Path('/input/input').read_bytes()\ndictionary={dictionary!r}\nframe=pk.read_parquet(data,int96_as_ns={int96},zstd_dict=dictionary)",
                mount=mounts,
            )

        for write in (False, True):
            # No write comparison unless the physical encoding matches.
            if encoding and write:
                continue
            jobs = {}
            if not dictionary:
                if not (write and legacy):
                    jobs["PyArrow"] = (
                        partial(arrow_write, table, group_size, int96)
                        if write
                        else partial(arrow_read, data)
                    )
                # Polars drops duplicate keys on import and cannot emit INT96.
                if name != "duplicate-map" and not (
                    write and (legacy or int96)
                ):
                    jobs["Polars"] = (
                        partial(
                            polars_write, pl.read_parquet(data), group_size
                        )
                        if write
                        else partial(pl.read_parquet, data)
                    )
            jobs["Piko"] = operation(
                pk, data, frame, name, group_size, write, dictionary
            )
            if session is not None:
                jobs["Monty"] = None

            for runtime, run in jobs.items():
                if run is None:
                    result = session.feed_run(
                        f"run=operation(pk,data,frame,{name!r},{group_size},{write},dictionary)\n"
                        + ("run()" if write else "run()['x'].to_list()"),
                        mount=mounts,
                    )
                else:
                    result = run()
                if write and dictionary:
                    validate_zstd(result, dictionary, expected)
                elif write or runtime == "PyArrow":
                    verify_arrow(result, array, name)
                elif runtime == "Polars":
                    verify_arrow(result.to_arrow(), array, name)
                else:
                    values = result if run is None else result["x"].to_list()
                    assert values == expected, (runtime, name)

                samples = (
                    session.feed_run(f"measure(run,{repeat})", mount=mounts)
                    if run is None
                    else measure(run, repeat)
                )
                row = [
                    size,
                    group_size,
                    ("write-" if write else "read-") + name,
                    "zstd" if dictionary else "snappy",
                    runtime,
                    len(result) if write else len(data),
                    round(median(samples), 4),
                ]
                print(*row, flush=True)
                if writer:
                    writer.writerow([*row, *samples])
