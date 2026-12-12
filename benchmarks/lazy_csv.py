"""Measure Monty CSV queries against both ordinary and tuned eager reads."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pydantic_monty as monty

ROOT = Path(__file__).resolve().parents[1]
GROUP = """
.filter(pk.col("status") == "paid")
.select("country", "amount")
.group_by("country").agg(total=pk.col("amount").sum())
.sort("country")
"""
REPORT = """
.group_by("country").agg(
    low=pk.col("amount").min(), high=pk.col("amount").max(),
    first=pk.col("amount").first(), last=pk.col("amount").last(),
)
.join(
    pk.{constructor}(dict(country=["DE", "GB"], currency=["EUR", "GBP"])),
    on="country", how="left", validate="m:1",
)
.sort("country")
"""
TOP_K = (
    '.select("country", "amount")'
    '.sort("amount", descending=True, nulls_last=True).head(10)'
)
PREVIEW = '.select("country", "amount").head(10)'
FILTERED = '.filter(pk.col("status") == "paid")' + PREVIEW


def compare(pool, mounts, filename, query, expected, limit, repeats):
    columns = ["country", "amount"]
    if query in (GROUP, FILTERED):
        columns.append("status")
    tuned = f", columns={columns!r}"
    if query == PREVIEW:
        tuned += ", n_rows=10"
    elif query == FILTERED:
        # The tenth paid order is record 14 in this fixture. Give eager
        # the exact prefix to measure against its best possible read.
        tuned += ", n_rows=14"
    cases = {
        "eager": ("read_csv", ""),
        "tuned": ("read_csv", tuned),
        "lazy": ("scan_csv", ""),
    }
    samples = {name: [] for name in cases}
    failed = set()
    for iteration in range(repeats + 1):
        # Rotate the starting position and discard each variant's warmup.
        order = list(cases)
        start = iteration % len(order)
        for name in order[start:] + order[:start]:
            if name in failed:
                continue
            reader, options = cases[name]
            collect = ".collect()" if name == "lazy" else ""
            operation = query.format(
                constructor="LazyFrame" if name == "lazy" else "DataFrame"
            )
            if name == "tuned" and query == TOP_K:
                operation = '.top_k(10, by="amount")'
            code = f"""
import piko as pk
frame = pk.{reader}("/input/{filename}", schema_overrides={{
    "country": pk.String, "status": pk.String, "amount": pk.Int64,
}}{options})
(frame{operation}{collect}).rows()
"""
            with pool.checkout(limits={"max_memory": limit}) as session:
                before = perf_counter()
                try:
                    result = session.feed_run(code, mount=mounts)
                except monty.MontyRuntimeError as exc:
                    if "MemoryError" not in str(exc):
                        raise
                    failed.add(name)
                    continue
                elapsed = perf_counter() - before
                assert result == expected, (name, result)
                if iteration:
                    samples[name].append(elapsed)
    label = {
        REPORT: "group and join",
        TOP_K: "top-k",
        GROUP: "group",
        PREVIEW: "preview",
        FILTERED: "filtered preview",
    }
    print(filename, label[query], limit)
    for name, times in samples.items():
        print(
            name,
            "memory limit exceeded"
            if name in failed
            else f"{median(times) * 1000:.2f} ms",
        )


def check_partitions(pool, mounts, directory):
    """Check that the 22 MB cap holds across a 20 MB set of mounted CSVs."""
    paths = []
    rows = b"A,1,true\nA,999,false\nB,5,true\nA,2,true\n" * 32768
    for i in range(16):
        name = f"part{i}.csv"
        tail = b"Z,99,true\n" if i == 15 else b""
        (Path(directory) / name).write_bytes(b"k,n,ok\n" + rows + tail)
        paths.append(f"/input/{name}")
    code = f"""
import piko as pk
schema = dict(k=pk.String, n=pk.Int64, ok=pk.Boolean)
q = pk.scan_csv({paths!r}, schema=schema).filter("ok")
assert q.head(3).collect().rows() == [("A", 1, True), ("B", 5, True), ("A", 2, True)]
assert q.top_k(1, by="n").collect().rows() == [("Z", 99, True)]
q.group_by("k", maintain_order=True).agg(
    low=pk.col("n").min(), high=pk.col("n").max(), count=pk.len()
).collect().rows()
"""
    with pool.checkout(limits={"max_memory": 22_000_000}) as session:
        result = session.feed_run(code, mount=mounts)
    assert result == [
        ("A", 1, 2, 1_048_576),
        ("B", 5, 5, 524_288),
        ("Z", 99, 99, 1),
    ]
    print("16 files, 2,097,153 rows, preview, top-k and grouping fit in 22 MB")


def main():
    with TemporaryDirectory(dir=ROOT / "benchmarks") as directory:
        for filename, extra, copies in (
            ("orders.csv", 1, 100_000),
            ("wide.csv", 21, 10_000),
        ):
            header = "country,status,amount" + "".join(
                f",extra{i}" for i in range(extra)
            )
            rows = "".join(
                row + ",12345" * extra + "\n"
                for row in ("DE,paid,10", "GB,paid,15", "DE,void,20")
            )
            (Path(directory) / filename).write_bytes(
                (header + "\n" + rows * copies).encode()
            )
        with (
            monty.MountDir(
                host_path=ROOT / "piko/src",
                virtual_path="/data",
                mode="read-only",
            ) as src,
            monty.MountDir(
                host_path=directory, virtual_path="/input", mode="read-only"
            ) as files,
            monty.Monty() as pool,
        ):
            mounts = [src, files]
            check_partitions(pool, mounts, directory)
            for limit in (22_000_000, 64_000_000):
                compare(
                    pool,
                    mounts,
                    "orders.csv",
                    TOP_K,
                    [("DE", 20)] * 10,
                    limit,
                    5,
                )
                compare(
                    pool,
                    mounts,
                    "orders.csv",
                    GROUP,
                    [("DE", 1_000_000), ("GB", 1_500_000)],
                    limit,
                    5,
                )
                compare(
                    pool,
                    mounts,
                    "orders.csv",
                    REPORT,
                    [
                        ("DE", 10, 20, 10, 20, "EUR"),
                        ("GB", 15, 15, 15, 15, "GBP"),
                    ],
                    limit,
                    5,
                )
            compare(
                pool,
                mounts,
                "wide.csv",
                GROUP,
                [("DE", 100_000), ("GB", 150_000)],
                64_000_000,
                5,
            )
            compare(
                pool,
                mounts,
                "orders.csv",
                PREVIEW,
                ([("DE", 10), ("GB", 15), ("DE", 20)] * 4)[:10],
                64_000_000,
                5,
            )

            compare(
                pool,
                mounts,
                "orders.csv",
                FILTERED,
                [("DE", 10), ("GB", 15)] * 5,
                64_000_000,
                5,
            )


if __name__ == "__main__":
    main()
