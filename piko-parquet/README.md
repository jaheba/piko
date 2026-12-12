# piko.parquet

Read and write Parquet tables in pure Python on CPython and Monty.
The only runtime dependency is the matching version of `piko-piko`.
The package implements Parquet metadata, page encodings, Snappy, Gzip,
LZ4 and Zstandard in Python.

Install `piko-parquet` on Python 3.14 or newer to use `piko.parquet`.

```sh
python -m pip install piko-parquet
```

```python
import piko as pk
import piko.parquet as pq

orders = pk.DataFrame({"team": ["A", "B", None], "count": [1, 2, 3]})
data = pq.write_parquet(orders, compression="zstd")
assert pq.read_parquet(data, columns=["count"], n_rows=2).rows() == [(1,), (2,)]
```

Piko also exposes `frame.write_parquet()`, `pk.read_parquet()`
and `pk.scan_parquet()`. Use a lazy scan to select columns, filter row
groups using their statistics or group rows across several files.

```python
query = pq.scan_parquet(data).filter(pk.col("count").gt(1)).select("team")
assert query.collect().rows() == [("B",), (None,)]
```

- **Read** from a path, binary stream or bytes. Seekable inputs support
  reading the footer and selected column chunks. Other streams are buffered.
  Lazy scans accept paths, bytes and seekable streams, including
  [remote Parquet files in the browser notebook](https://jaheba.github.io/piko/browser/#scan-remote-parquet).
- **Write** to a path or binary stream, or omit the destination to get bytes.
  Choose `"uncompressed"` (default), `"snappy"`, `"gzip"`, `"lz4"` or `"zstd"`.
  Row groups and pages default to 65,536 rows and 65,536 entries respectively.
- **Types** include signed and unsigned integers, floating-point values,
  decimals, Boolean, UTF-8 strings, arbitrary bytes, Date, Datetime, Duration,
  nanosecond timestamps and times, Null, nested lists, structs and maps.
- **Format** support covers V1 and V2 reads, including dictionary, delta and
  byte-stream-split encodings. The writer emits V1 pages with automatic
  dictionaries for repeated text and bytes. Compressed integer and time
  columns can use delta encoding. Legacy list and INT96 writes are opt-in. See the [API reference](https://jaheba.github.io/piko/api/#parquet-input-and-output)
  for type representations, dictionary inputs and format limits.

From the Piko repository root, run `uv sync --locked` to install the
workspace. Use `uv build --package piko-parquet` to build this package alone.
For Monty, mount `piko-parquet/src/piko/parquet` at `/data/piko/parquet`
alongside `piko/src` mounted at `/data`.

## Benchmarks

Run from the workspace root. PyArrow, Polars and Monty are benchmark tools
and are optional for applications using the package.

```sh
uv run --locked --with pydantic-monty==1.7.0 python benchmarks/parquet.py --monty --output codecs.csv
uv run --locked --with pyarrow --with pydantic-monty==1.7.0 python benchmarks/parquet.py --types --monty --output types.csv
```

The first command compares invoice reads, writes, projections and lazy
queries against Polars. The second isolates individual types and encodings
against PyArrow and Polars. Both check decoded values before timing and
report byte counts, individual samples and median milliseconds. Defaults
are 1,000 and 10,000 rows, 1,000 rows per group and five samples.
Use `--rows`, `--row-group-size` and `--repeat` to change them.

Readers share the same in-memory bytes. Fixture construction, result checks
and transfers into Monty are outside the timer. The typed benchmark uses
Snappy except for the trained Zstandard dictionary workload. It omits runs
where another engine changes the values or cannot emit the requested
layout. The explicit delta and byte-stream-split cases measure reads from
PyArrow files. The invoice writes exercise automatic encoding selection.
