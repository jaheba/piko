"""Cross-read actual Parquet bytes so matching encoder/decoder bugs are visible."""

from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from math import copysign, isnan
from pathlib import Path

import polars as pl
import pytest


def test_parquet_subpackage(piko):
    import piko.parquet as pq

    frame = piko.DataFrame({"n": [2, None, 4]})
    data = pq.write_parquet(frame, compression="zstd")
    assert pq.read_parquet(data).rows() == frame.rows()
    assert pq.scan_parquet(data).head(1).collect().rows() == [(2,)]
    assert piko.read_parquet(data).rows() == frame.rows()


@pytest.mark.parametrize(
    "compression", ["uncompressed", "snappy", "zstd", "gzip", "lz4"]
)
def test_parquet_file_roundtrip(pk, tmp_path, compression):
    path = tmp_path / "table.parquet"
    frame = pk.DataFrame({"team": ["A", None, "B"], "id": [1, 2, 3]})
    frame.write_parquet(path, compression=compression, row_group_size=2)
    assert pk.read_parquet(path, columns=["id"], n_rows=2).rows() == [
        (1,),
        (2,),
    ]


@pytest.mark.parametrize(
    "compression", ["uncompressed", "snappy", "zstd", "gzip", "lz4"]
)
@pytest.mark.parametrize("count", [0, 1, 9, 257, 4097])
def test_parquet_cross_reads(piko, count, compression):
    data = {
        "i": list(range(count)),
        "city": [
            None if i % 7 == 0 else f"city {i % 13} 東京" for i in range(count)
        ],
        "flag": [None if i % 9 == 0 else i % 2 == 0 for i in range(count)],
        "f": [i / 7.0 if i % 3 else None for i in range(count)],
        "day": [date(1950, 1, 2) if i % 2 else None for i in range(count)],
    }
    options = {"compression": compression, "row_group_size": 2048}
    stream = BytesIO()
    piko.DataFrame(data).write_parquet(stream, **options)
    assert pl.read_parquet(stream.getvalue()).to_dict(as_series=False) == data

    stream = BytesIO()
    pl.DataFrame(data).write_parquet(stream, data_page_size=256, **options)
    stream.seek(0)
    assert piko.read_parquet(stream).to_dict(as_series=False) == data


def test_parquet_float_extremes(piko):
    values = [
        0.0,
        -0.0,
        5e-324,
        -2.2250738585072014e-308,
        1.7976931348623157e308,
        float("inf"),
        -float("inf"),
        float("nan"),
    ]
    for writer, reader in [(piko, pl), (pl, piko)]:
        stream = BytesIO()
        writer.DataFrame({"x": values}).write_parquet(
            stream, compression="snappy"
        )
        result = reader.read_parquet(stream.getvalue())["x"].to_list()
        assert result[:-1] == values[:-1]
        assert isnan(result[-1])
        assert copysign(1, result[1]) == -1


def test_parquet_physical_and_logical_types(piko):
    frame = pl.DataFrame(
        {"a": [1, -2], "b": [0.5, None], "binary": [b"hi", b"x"]},
        schema={"a": pl.Int32, "b": pl.Float32, "binary": pl.Binary},
    )
    stream = BytesIO()
    frame.write_parquet(stream, compression="snappy")
    data = stream.getvalue()
    projected = piko.read_parquet(data, columns=["b", "a"])
    assert projected.schema == {"b": piko.Float32, "a": piko.Int32}
    assert projected.rows() == [(0.5, 1), (None, -2)]
    assert piko.read_parquet(data)["binary"].to_list() == [b"hi", b"x"]


def test_parquet_unsupported_codec(piko):
    stream = BytesIO()
    pl.DataFrame({"id": [1]}).write_parquet(stream, compression="brotli")
    with pytest.raises(NotImplementedError, match="brotli"):
        piko.read_parquet(stream.getvalue())


def test_parquet_pyarrow_v2(pk):
    # Written by PyArrow 26.0.1 with data_page_version="2.0", Snappy,
    # store_schema=False, write_statistics=False and a required int64 id.
    path = Path(__file__).with_name("pyarrow_v2.parquet")
    assert pk.read_parquet(path).rows() == [
        (1, False, "A"),
        (2, None, None),
        (3, True, "A"),
        (4, True, "B"),
    ]


def test_parquet_nested_polars_default_compression(piko):
    zone = timezone(timedelta(hours=-3))
    data = {
        "a": [
            [{"x": [None, 42], "y": True}, None],
            [],
            None,
            [{"x": [], "y": None}],
        ]
        * 100,
        "b": [
            datetime(1900, 1, 1),
            None,
            datetime(2026, 1, 1, 0, 0, 1, 123456),
            None,
        ]
        * 100,
        "c": [None, datetime(2001, 3, 4, tzinfo=zone), None, None] * 100,
    }
    frame = piko.DataFrame(data)
    buffer = BytesIO()
    pl.DataFrame(data).write_parquet(
        buffer, row_group_size=79, data_page_size=64
    )
    assert piko.read_parquet(buffer.getvalue()).rows() == frame.rows()

    encoded = frame.write_parquet(compression="zstd", row_group_size=79)
    assert pl.read_parquet(encoded).rows() == frame.rows()


def test_parquet_timestamp_units(piko):
    for unit in ["ms", "us"]:
        f = pl.DataFrame({"t": [-1000000, 0, None, 1000000]}).cast(
            {"t": pl.Datetime(unit)}
        )
        stream = BytesIO()
        f.write_parquet(stream)
        assert piko.read_parquet(stream.getvalue()).rows() == f.rows()

    stream = BytesIO()
    pl.DataFrame({"t": [1]}).cast({"t": pl.Datetime("ns")}).write_parquet(
        stream
    )
    exact = piko.read_parquet(stream.getvalue())
    assert exact.schema == {"t": piko.DatetimeNs}
    assert pl.read_parquet(exact.write_parquet())["t"].cast(
        pl.Int64
    ).to_list() == [1]


def test_parquet_lazy_reopens_path(pk, tmp_path):
    path = tmp_path / "changing.parquet"
    query = pk.scan_parquet(path).select("a").head(1)
    if pk.__name__ == "piko":
        assert "PARQUET SCAN a" in query.explain()
    pk.DataFrame({"a": [1, 2], "drop": [3, 4]}).write_parquet(path)
    assert query.collect().rows() == [(1,)]
    pk.DataFrame({"a": [5]}).write_parquet(path)
    assert query.collect().rows() == [(5,)]


def test_parquet_statistics_and_projection_skip_damaged_chunks(piko, tmp_path):
    # The first page in the first group is corrupt. Its statistics still
    # rule that group out, and selecting only b never opens the bad chunk.
    frame = piko.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]})
    data = frame.write_parquet(row_group_size=2)
    path = tmp_path / "corrupt.parquet"
    path.write_bytes(data[:4] + b"\0" + data[5:])
    scan = piko.scan_parquet(path)
    assert scan.collect_schema() == frame.schema
    assert scan.select("b").collect().rows() == [(10,), (20,), (30,), (40,)]
    assert scan.filter(piko.col("a") > 2).collect().rows() == [
        (3, 30),
        (4, 40),
    ]
    assert (
        piko.scan_parquet(path, n_rows=2)
        .filter(piko.col("a") > 2)
        .collect()
        .height
        == 0
    )
    with pytest.raises(ValueError):
        scan.collect()


def test_parquet_zstandard_frames():
    from compression import zstd
    from random import Random

    from piko.parquet import _zstd

    random = Random(53)
    for data in (
        b"",
        b"x" * 2048,
        random.randbytes(4000),
        bytes(random.choices(range(23), k=140000)),
    ):
        assert zstd.decompress(_zstd.compress(data)) == data
        for level in (1, 7):
            assert (
                _zstd.decompress(zstd.compress(data, level=level), len(data))
                == data
            )
    repeated = b"abc1234" * 3000
    assert len(_zstd.compress(repeated)) < len(repeated) // 10


def test_parquet_lazy_global_filter_and_partition_limit(piko, tmp_path):
    data = piko.DataFrame({"n": [1, 2, 3, 4]}).write_parquet(row_group_size=2)
    query = piko.scan_parquet([data, tmp_path / "unopened.parquet"], n_rows=4)
    n = piko.col("n")
    # Discarding the first group before computing the mean would lose n=3.
    assert query.filter((n > 2) & (n > n.mean())).collect().rows() == [
        (3,),
        (4,),
    ]
    assert (
        query.join(piko.scan_parquet(data), on="n")
        .select("n")
        .collect()
        .height
        == 4
    )


def test_parquet_scan_seekable_stream(pk):
    stream = BytesIO()
    pk.DataFrame({"id": [1, 2], "city": ["A", "B"]}).write_parquet(stream)
    stream.seek(0)
    query = pk.scan_parquet(stream).select("city").head(1)
    assert query.collect().rows() == [("A",)]
    assert query.collect().rows() == [("A",)]


def test_parquet_seekable_metadata_only(piko):
    class TrackingStream(BytesIO):
        def read(self, size=-1):
            assert size >= 0
            return super().read(size)

    data = piko.DataFrame({"n": list(range(5000))}).write_parquet()
    source = TrackingStream(data)
    assert piko.read_parquet(source, n_rows=0).schema == {"n": piko.Int64}


def test_parquet_zstandard_checksum():
    from compression import zstd

    from piko.parquet import _zstd

    raw = bytes(range(255)) * 3
    frame = zstd.compress(
        raw, options={zstd.CompressionParameter.checksum_flag: 1}
    )
    assert _zstd.decompress(frame, len(raw)) == raw
    with pytest.raises(ValueError, match="checksum"):
        _zstd.decompress(frame[:-1] + bytes([frame[-1] ^ 1]), len(raw))


def test_parquet_pyarrow_extended_types(piko):
    from decimal import Decimal

    # PyArrow 26.0.1, V2, store_decimal_as_integer=True, INT96, Snappy.
    # This exercises three distinct physical representations of DECIMAL.
    path = Path(__file__).with_name("pyarrow_types.parquet")
    frame = piko.read_parquet(path, int96_as_ns=True)
    assert frame.dtypes == [
        piko.Map(piko.String, piko.Int64),
        piko.Binary,
        piko.Decimal(9, 2),
        piko.Decimal(18, 2),
        piko.Decimal(38, 2),
        piko.DatetimeNs,
    ]
    assert frame.rows() == [
        (
            [{"key": "a", "value": 1}, {"key": "a", "value": None}],
            b"\xff\0",
            Decimal("-123.45"),
            Decimal("-12345678901234.56"),
            Decimal("-123456789012345678901234567890123456.78"),
            -1,
        ),
        ([], b"\0\1", None, None, None, None),
        (None, None, Decimal(42), Decimal(42), Decimal(42), 1),
    ]
    encoded = frame.write_parquet()
    # Polars exports maps as Python dicts, retaining only the last value.
    other = pl.read_parquet(encoded)
    assert other["m"].to_list() == [{"a": None}, {}, None]
    assert other.select("b", "d32", "d64", "d128").rows() == [
        row[1:-1] for row in frame.rows()
    ]


def test_parquet_pyarrow_delta_and_byte_stream_split(piko):
    # PyArrow 26.0.1, no dictionary, Snappy. a/f use DELTA_BINARY_PACKED,
    # b uses DELTA_LENGTH_BYTE_ARRAY, c/g DELTA_BYTE_ARRAY and d/e BYTE_STREAM_SPLIT.
    path = Path(__file__).with_name("pyarrow_encodings.parquet")
    result = piko.read_parquet(path)
    from decimal import Decimal

    # Polars 2.2 cannot read byte-stream-split fixed-length decimals.
    assert result.rows()[0] == (None,) * 7
    for i, (_, b, c, d, e, f, g) in enumerate(result.rows()[1:], 1):
        assert (b, c) == (b"\xff" * i, "哈" * min(i, 5) + str(i))
        assert d == pytest.approx(i / 10)
        assert (e, f, g) == (Decimal(i), 2**32 - i, i.to_bytes(4, "big"))
    assert result["a"].to_list() == [None] + [
        (-1) ** i * (2**63 - i) for i in range(1, 7)
    ]


def test_parquet_split_list_pages(piko):
    data = {"x": [[1, None, 3, 4, 5], None, [], [None, None, 6]]}
    frame = piko.DataFrame(data)
    for limit in (1, 2, 4):
        payload = frame.write_parquet(page_entries=limit)
        assert pl.read_parquet(payload).rows() == frame.rows()
        assert (
            piko.read_parquet(payload, n_rows=1).rows() == frame.head(1).rows()
        )


def test_parquet_zstandard_external_dictionary(piko):
    from compression import zstd

    from piko.parquet import _zstd

    samples = [
        (f"{i} Paris Berlin London {i * i} " * 8).encode() for i in range(200)
    ]
    trained = zstd.train_dict(samples, 2048)
    raw = b"".join(samples)
    dictionary = _zstd.Dictionary(trained.dict_content)
    assert (
        _zstd.decompress(
            zstd.compress(raw, zstd_dict=trained), len(raw), dictionary
        )
        == raw
    )
    assert (
        zstd.decompress(_zstd.compress(raw, dictionary), zstd_dict=trained)
        == raw
    )

    frame = piko.DataFrame({"x": samples})
    data = frame.write_parquet(
        compression="zstd", zstd_dict=trained.dict_content
    )
    with pytest.raises(ValueError, match="dictionary"):
        piko.read_parquet(data)
    assert (
        piko.scan_parquet(data, zstd_dict=trained.dict_content)
        .collect()
        .rows()
        == frame.rows()
    )


def test_parquet_external_column_chunks(piko):
    # PyArrow 26.0.1 metadata for pyarrow_v2.parquet with set_file_path("part.parquet").
    source = Path(__file__).with_name("pyarrow_external.parquet")
    data = source.with_name("pyarrow_v2.parquet").read_bytes()
    with pytest.raises(ValueError, match="external_files"):
        piko.read_parquet(source)
    query = piko.scan_parquet(source, external_files={"part.parquet": data})
    assert query.collect().rows() == piko.read_parquet(data).rows()


def test_parquet_unannotated_repeated_field(piko):
    from piko.parquet._nested import Levels, assemble, for_read

    # A legacy field declared as "repeated int32 xs" has no LIST wrapper.
    node = for_read([{5: 1}, {1: 1, 3: 2, 4: b"xs"}], (1, 0))
    assert node.dtype == piko.List(piko.Int32)
    levels = Levels()
    node.leaves[0].levels = levels
    levels.definitions = [1, 1, 0, 1]
    levels.repetitions = [0, 1, 0, 0]
    levels.values = [1, 2, 3]
    assert assemble(node, 3) == [(1, 2), (), (3,)]


def test_parquet_byte_array_decimals_and_bit_packed_levels(piko):
    from decimal import Decimal

    from piko.parquet._compact import Reader
    from piko.parquet._encoding import BIT_PACKED, PLAIN, decode_values
    from piko.parquet._reader import _levels
    from piko.parquet._types import BYTE_ARRAY

    data = b"\x01\0\0\0\xff\x02\0\0\0\0\x80"
    assert decode_values(
        data, 2, BYTE_ARRAY, piko.Decimal(8, 2), PLAIN, None
    ) == [Decimal("-0.01"), Decimal("1.28")]
    assert _levels(Reader(b"\x1b"), 3, 4, encoding=BIT_PACKED) == [0, 1, 2, 3]


def test_parquet_gzip_blocks():
    import gzip
    from random import Random

    from piko.parquet import _gzip

    random = Random(42)
    raw = random.randbytes(1024) + b"table" * 6000
    for level in (0, 1, 9):
        member = gzip.compress(raw, compresslevel=level)
        assert _gzip.decompress(member * 2, len(raw) * 2) == raw * 2
        with pytest.raises(ValueError, match="checksum"):
            _gzip.decompress(member[:-1] + b"\x01", len(raw))
    assert gzip.decompress(_gzip.compress(raw)) == raw


def test_parquet_gzip_read_ahead_across_blocks_and_members():
    import gzip
    import zlib
    from random import Random

    from piko.parquet import _gzip

    random = Random(534)
    # A sync flush inserts a byte-aligned stored block. The following
    # codes, trailer and next member can already be in the read buffer.
    prefix = b"abc" * 800
    suffix = random.randbytes(1024) + prefix
    encoder = zlib.compressobj(wbits=31)
    first = (
        encoder.compress(prefix)
        + encoder.flush(zlib.Z_SYNC_FLUSH)
        + encoder.compress(suffix)
        + encoder.flush()
    )
    for n in range(63, 69):
        raw = prefix + suffix + suffix[:n]
        payload = first + gzip.compress(suffix[:n])
        assert _gzip.decompress(payload, len(raw)) == raw
        with pytest.raises(ValueError):
            _gzip.decompress(payload[:-1], len(raw))
        with pytest.raises(ValueError):
            _gzip.decompress(payload, len(raw) - 1)


def test_parquet_zstandard_short_huffman_tail():
    from piko.parquet._compact import Reader
    from piko.parquet._entropy import huffman

    # Codes 0, 10 and 11. One bit is enough for the first symbol, even
    # though the table uses two bits for its index.
    tree = (2, [(65, 1), (65, 1), (66, 2), (67, 2)])
    assert huffman(Reader(b"\x02"), 1, False, tree) == b"A"
    with pytest.raises(ValueError, match="truncated"):
        huffman(Reader(b"\x03"), 1, False, tree)
    with pytest.raises(ValueError, match="trailing"):
        huffman(Reader(b"\x04"), 1, False, tree)


def test_parquet_physical_decode_validates_narrow_types(piko):
    from piko.parquet._nested import Levels, assemble, for_read

    # An INT32 physical value can overflow an INT8 logical annotation.
    node = for_read([{5: 1}, {1: 1, 3: 1, 4: b"x", 6: 15}], (1, 0))
    node.levels = Levels()
    node.levels.definitions = [1]
    node.levels.values = [128]
    with pytest.raises(OverflowError):
        assemble(node, 1)


def test_parquet_plain_runtime_paths_agree(piko, monkeypatch):
    from piko.parquet import _encoding
    from piko.parquet._compact import Reader
    from piko.parquet._types import INT32, INT96, physical_type

    cases = [
        (piko.Int32, [-(2**31), 0, 2**31 - 1]),
        (piko.UInt64, [0, 2**63, 2**64 - 1]),
        (piko.Float16, [2**-24, -0.0, 65504.0]),
        (piko.Float32, [2**-149, 1.25, float("inf")]),
        (piko.Float64, [5e-324, -0.0, 1.5]),
        (piko.DatetimeNs, [-1, 0, 1]),
    ]
    for dtype, values in cases:
        physical, size = physical_type(dtype)
        if dtype == piko.DatetimeNs:
            physical = INT96
        data = _encoding.encode_plain(values, dtype, physical)
        for runtime in (_encoding.struct, None):
            with monkeypatch.context() as patch:
                patch.setattr(_encoding, "struct", runtime)
                assert _encoding.encode_plain(values, dtype, physical) == data
                assert (
                    _encoding.decode_plain(
                        Reader(data), len(values), physical, dtype, size
                    )
                    == values
                )
                with pytest.raises(ValueError, match="truncated"):
                    _encoding.decode_plain(
                        Reader(data[:-1]), len(values), physical, dtype, size
                    )
    # TIME_MILLIS has a narrower physical width than Piko's time representation.
    assert _encoding.decode_plain(
        Reader(b"\x01\0\0\0"), 1, INT32, piko.TimeNs
    ) == [1]


def test_parquet_snappy_overlapping_and_truncated_copies():
    from piko.parquet import _snappy

    # One literal followed by an overlapping match of length four.
    for copy in (b"\x01\x01", b"\x0e\x01\0", b"\x0f\x01\0\0\0"):
        block = b"\x05\0a" + copy
        assert _snappy.decompress(block, 5) == b"aaaaa"
        with pytest.raises(ValueError):
            _snappy.decompress(block[:-1], 5)


def test_parquet_compressed_page_encodings(piko):
    from piko.parquet._encoding import DELTA_BINARY_PACKED, PLAIN
    from piko.parquet._reader import ParquetFile

    # The tail page is short. The second column has deltas that cannot
    # fit a signed 64-bit integer even though its values all fit.
    data = {
        "id": [2**63 - 16 + i for i in range(260)],
        "wide": [-(2**63), 2**63 - 1] * 130,
        "v": [i % 37 - i % 7 for i in range(260)],
    }
    schema = {"id": piko.UInt64, "wide": piko.Int64, "v": piko.Int32}
    frame = piko.DataFrame(data, schema=schema)
    payload = frame.write_parquet(compression="zstd", page_entries=129)
    chunks = ParquetFile(payload).groups[0][1]
    assert {DELTA_BINARY_PACKED, PLAIN} <= set(chunks[0][3][2])
    assert DELTA_BINARY_PACKED not in chunks[1][3][2]
    assert DELTA_BINARY_PACKED in chunks[2][3][2]
    assert pl.read_parquet(payload).to_dict(as_series=False) == data


def test_parquet_filter_without_stats_reads_columns_once(piko, monkeypatch):
    from piko.parquet import _reader

    stream = BytesIO()
    pl.DataFrame(
        {"label": ["a", "b", "c", "d"], "n": [1, 2, None, 4]}
    ).write_parquet(stream, statistics=False, row_group_size=2)
    data = stream.getvalue()
    reads = []
    read = _reader._range

    def track(source, start, size):
        reads.append(start)
        return read(source, start, size)

    chunks = [group[1] for group in _reader.ParquetFile(data).groups]
    monkeypatch.setattr(_reader, "_range", track)
    query = piko.scan_parquet([data, data])
    for predicate, expected in [
        (piko.col("n").gt(2), [("d", 4)]),
        (piko.col("n").is_null(), [("c", None)]),
    ]:
        reads.clear()
        assert query.filter(predicate).collect().rows() == expected * 2
        # The magic bytes and each needed column are read once per file.
        assert reads.count(0) == 2
        for i, group in enumerate(chunks):
            for j, chunk in enumerate(group):
                meta = chunk[3]
                start = meta.get(11, meta[9])
                assert reads.count(start) == (0 if i == j == 0 else 2)
