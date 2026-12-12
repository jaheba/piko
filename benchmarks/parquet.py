"""Measure in-memory Parquet I/O and scans on Polars, Piko and optional Monty.

uv run --locked --with pydantic-monty==1.7.0 python benchmarks/parquet.py --monty

uv run --locked --with pyarrow --with pydantic-monty==1.7.0 python benchmarks/parquet.py --types --monty

--types compares single-column Snappy files against PyArrow, including
native maps, exact decimals, binary, INT96 and legacy two-level lists.

The four invoice columns include sorted IDs, repeated vendors and nullable
charges. Reads use Polars output except for read-piko. Filtered scans group
the last 10% of IDs by vendor. With the default row groups, the 1,000-row
case cannot skip any groups and the 10,000-row case can skip nine of ten.

Use --output results.csv to save all samples in milliseconds per operation.
The byte count is the output size for writes and the input size otherwise.
"""

import argparse
import csv
import platform
from contextlib import ExitStack
from inspect import getsource
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl
from _workload import invoice_columns

import piko

ROOT = Path(__file__).resolve().parents[1]


def operation(api, frame, data, case, codec, group_size, cutoff, polars):
    if case == "write":

        def write():
            if codec == "csv":
                return frame.write_csv().encode("utf-8")
            if polars:
                from io import BytesIO

                stream = BytesIO()
                frame.write_parquet(
                    stream, compression=codec, row_group_size=group_size
                )
                return stream.getvalue()
            return frame.write_parquet(
                compression=codec, row_group_size=group_size
            )

        return write

    if case == "read" or case == "read-piko":
        if codec == "csv":
            return lambda: api.read_csv(data)
        return lambda: api.read_parquet(data)
    if case == "project":
        return lambda: api.read_parquet(
            data, columns=["vendor", "charged_cents"]
        )

    def aggregate():
        query = api.scan_parquet(data)
        if case != "group":
            query = query.filter(api.col("invoice_id").ge(cutoff))
        return (
            query.group_by("vendor")
            .agg(total=api.col("charged_cents").sum())
            .sort("vendor")
            .collect()
        )

    return aggregate


def measure(run, repeat):
    # Warm up imports and workers, then amortize the clock on small operations.
    run()
    calls = 1
    while True:
        start = perf_counter()
        for _ in range(calls):
            run()
        if perf_counter() - start >= 0.01:
            break
        calls *= 2

    samples = []
    for _ in range(repeat):
        start = perf_counter()
        for _ in range(calls):
            run()
        samples.append((perf_counter() - start) * 1000 / calls)
    return samples


def fixtures(directory, frame, group_size):
    # All three readers get the very same bytes. Disabling statistics changes
    # only the metadata, so both filtered queries must return identical totals.
    for codec in ("csv", "uncompressed", "snappy", "zstd", "gzip", "lz4"):
        payload = operation(
            pl, frame, None, "write", codec, group_size, 0, True
        )()
        (directory / codec).write_bytes(payload)
        yield "write", codec, codec
        yield "read", codec, codec

    piko_frame = piko.DataFrame(frame.to_dict(as_series=False))
    (directory / "piko").write_bytes(
        piko_frame.write_parquet(compression="zstd", row_group_size=group_size)
    )
    frame.write_parquet(
        directory / "no-stats",
        compression="zstd",
        statistics=False,
        row_group_size=group_size,
    )
    for case, name in [
        ("read-piko", "piko"),
        ("project", "zstd"),
        ("group", "zstd"),
        ("filter-no-stats", "no-stats"),
        ("filter-stats", "zstd"),
    ]:
        yield case, "zstd", name


def check(result, case, codec, expected):
    if case == "write":
        size = len(result)
        decoded = (
            pl.read_csv(result) if codec == "csv" else pl.read_parquet(result)
        )
        rows = decoded.rows()
    else:
        size = None
        rows = result
    assert rows == expected, (case, codec)
    return size


def compare(directory, size, group_size, repeat, session, mounts, writer):
    columns = invoice_columns(size)
    frame = pl.DataFrame(columns)
    local = piko.DataFrame(columns)
    cutoff = size * 9 // 10
    cases = list(fixtures(directory, frame, group_size))
    if session is not None:
        # Keep setup and result transfers outside the sandbox's clock.
        session.feed_run(
            "import piko as pk\nfrom time import perf_counter\nfrom pathlib import Path\n"
            + getsource(operation)
            + getsource(measure)
            + "\nframe = pk.read_parquet(Path('/input/uncompressed').read_bytes())",
            mount=mounts,
        )

    for case, codec, name in cases:
        data = (directory / name).read_bytes()
        args = (case, codec, group_size, cutoff)
        if case in ("read", "read-piko", "write"):
            expected = frame.rows()
        elif case == "project":
            expected = frame.select("vendor", "charged_cents").rows()
        else:
            subset = (
                frame
                if case == "group"
                else frame.filter(pl.col("invoice_id") >= cutoff)
            )
            expected = (
                subset.group_by("vendor")
                .agg(total=pl.col("charged_cents").sum())
                .sort("vendor")
                .rows()
            )

        for backend, api, table in [
            ("Polars", pl, frame),
            ("Piko", piko, local),
            ("Monty", None, None),
        ]:
            if api is None:
                if session is None:
                    continue
                code = (
                    f"data = Path('/input/{name}').read_bytes()\n"
                    f"run = operation(pk, frame, data, *{args!r}, False)\n"
                    + ("run()" if case == "write" else "run().rows()")
                )
                result = session.feed_run(code, mount=mounts)
                output_size = check(result, case, codec, expected)
                samples = session.feed_run(
                    f"measure(run, {repeat})", mount=mounts
                )
            else:
                run = operation(api, table, data, *args, api is pl)
                result = run() if case == "write" else run().rows()
                output_size = check(result, case, codec, expected)
                samples = measure(run, repeat)

            row = [
                size,
                group_size,
                case,
                codec,
                backend,
                output_size or len(data),
                round(median(samples), 4),
            ]
            print(*row, flush=True)
            if writer is not None:
                writer.writerow([*row, *samples])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[1000, 10000])
    parser.add_argument("--row-group-size", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--types",
        action="store_true",
        help="compare typed Parquet with PyArrow",
    )
    parser.add_argument("--monty", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(*args.rows, args.row_group_size, args.repeat) < 1:
        parser.error("rows, row group size and repeat must be positive")

    with ExitStack() as stack:
        directory = Path(stack.enter_context(TemporaryDirectory()))
        mounts = []
        pool = None
        writer = None
        print(
            "CPython",
            platform.python_version(),
            "Polars",
            pl.__version__,
            "threads",
            pl.thread_pool_size(),
        )
        benchmark = compare
        if args.types:
            from functools import partial

            import _parquet_types

            print("PyArrow", _parquet_types.pa.__version__)
            benchmark = partial(_parquet_types.compare, measure=measure)
        if args.monty:
            import pydantic_monty as monty

            print("Monty", monty.__version__)
            for path, target in [
                (ROOT / "piko/src", "/data"),
                (ROOT / "piko-parquet/src/piko/parquet", "/data/piko/parquet"),
                (directory, "/input"),
            ]:
                mounts.append(
                    stack.enter_context(
                        monty.MountDir(
                            host_path=path,
                            virtual_path=target,
                            mode="read-only",
                        )
                    )
                )
            pool = stack.enter_context(monty.Monty())

        header = [
            "rows",
            "group_size",
            "operation",
            "codec",
            "runtime",
            "bytes",
            "median_ms",
        ]
        print(*header)
        if args.output:
            writer = csv.writer(
                stack.enter_context(args.output.open("w", newline=""))
            )
            writer.writerow(
                [*header, *[f"ms_{i + 1}" for i in range(args.repeat)]]
            )
        for size in args.rows:
            if pool:
                with pool.checkout(
                    limits={
                        "max_memory": 256000000,
                        "max_feed_duration_secs": 120,
                    }
                ) as session:
                    benchmark(
                        directory,
                        size,
                        args.row_group_size,
                        args.repeat,
                        session,
                        mounts,
                        writer,
                    )
            else:
                benchmark(
                    directory,
                    size,
                    args.row_group_size,
                    args.repeat,
                    None,
                    mounts,
                    writer,
                )


if __name__ == "__main__":
    main()
