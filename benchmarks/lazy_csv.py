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
PREVIEW = '.select("country", "amount").head(10)'


FILTERED = '.filter(pk.col("status") == "paid")' + PREVIEW


def compare(pool, mounts, filename, query, expected, limit, repeats):
    columns = ["country", "amount"]
    if query != PREVIEW:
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
            code = f"""
import piko as pk
frame = pk.{reader}("/input/{filename}", schema_overrides={{
    "country": pk.String, "status": pk.String, "amount": pk.Int64,
}}{options})
(frame{query}{collect}).rows()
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
    label = {GROUP: "group", PREVIEW: "preview", FILTERED: "filtered preview"}
    print(filename, label[query], limit)
    for name, times in samples.items():
        print(
            name,
            "memory limit exceeded"
            if name in failed
            else f"{median(times) * 1000:.2f} ms",
        )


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
                host_path=ROOT / "src", virtual_path="/data", mode="read-only"
            ) as src,
            monty.MountDir(
                host_path=directory, virtual_path="/input", mode="read-only"
            ) as files,
            monty.Monty() as pool,
        ):
            mounts = [src, files]
            for limit in (22_000_000, 64_000_000):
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
