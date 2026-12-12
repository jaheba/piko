"""Measure wide joins, grouped windows and CSV typing on CPython and Monty."""

from inspect import getsource
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pydantic_monty as monty

import piko as pk

ROOT = Path(__file__).resolve().parents[1]


def workload(root, case, variant):
    from piko._io import _csv_column, _infer_csv_column

    if case == "decimals":
        raw = ["3.5"] * 30000
        start = perf_counter()
        dtype, parsed = _infer_csv_column(raw)
        assert dtype == pk.Float64 and parsed[-1] == 3.5
        return perf_counter() - start, None

    if case == "typing":
        # Time inference and conversion on identical, already parsed fields.
        raw = [str(i) for i in range(30000)]
        start = perf_counter()
        if variant == "infer":
            assert _infer_csv_column(raw, schema_only=True)[0] == pk.Int64
        elif variant == "combined":
            dtype, parsed = _infer_csv_column(raw)
            assert dtype == pk.Int64 and parsed[-1] == 29999
        else:
            assert _csv_column(raw, pk.Int64)[-1] == 29999
        return perf_counter() - start, None

    reader = pk.scan_csv if variant == "lazy" else pk.read_csv
    start = perf_counter()
    if case == "grouped-shift":
        q = (
            reader(
                root + "/grouped-shift.csv",
                schema={"g": pk.Int64, "v": pk.Int64},
            )
            .select("g", prev=pk.col("v").shift(3).over("g"))
            .group_by("g", maintain_order=True)
            .agg(total=pk.col("prev").sum())
        )
    elif case == "shift":
        q = (
            reader(root + "/shift.csv", schema={"g": pk.Int64, "v": pk.Int64})
            .select(
                "g", prev=pk.col("v").shift(3), after=pk.col("v").shift(-2)
            )
            .group_by("g", maintain_order=True)
            .agg(prev=pk.col("prev").sum(), after=pk.col("after").sum())
        )
    elif case == "window" or case.startswith("join"):
        if case == "join-partial":
            options = {"schema_overrides": {"id": pk.Int64}}
        elif case == "join-inferred":
            options = {}
        else:
            columns = ["id", "g", "v"] + [f"x{i}" for i in range(21)]
            options = {"schema": {name: pk.Int64 for name in columns}}
        tuned = variant == "tuned"
        names = ["id", "v"] if case.startswith("join") else ["g", "v"]
        left = reader(
            root + "/left.csv",
            **options,
            **({"columns": names} if tuned else {}),
        )
        if case.startswith("join"):
            right = reader(
                root + "/right.csv",
                **options,
                **({"columns": ["id", "g"]} if tuned else {}),
            )
            q = left.join(
                right, on="id", validate="1:1", maintain_order="left"
            ).select("v", g_right=pk.col("g" if tuned else "g_right"))
        else:
            q = left.select(
                previous=pk.col("v").shift().over("g"),
                total=pk.col("v").sum().over("g"),
            )
    else:
        types = {"g": pk.Int64, "v": pk.Int64}
        options = {}
        if variant == "typed":
            options["schema"] = types
        elif variant == "partial":
            options["schema_overrides"] = {"g": pk.Int64}
        q = (
            pk.scan_csv(root + "/" + case + ".csv", **options)
            .group_by("g", maintain_order=True)
            .agg(total=pk.col("v").sum())
        )
    result = q if variant in ("eager", "tuned") else q.collect()
    elapsed = perf_counter() - start
    return elapsed, (result.schema, result.rows())


def compare(pool, mounts, root, case, variants, cap):
    samples = {name: [] for name in variants}
    expected = None
    for i in range(6):
        offset = i % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            if samples[variant] is None:
                continue
            if pool is None:
                elapsed, rows = workload(root, case, variant)
            else:
                code = (
                    "import piko as pk\nfrom time import perf_counter\n"
                    + getsource(workload)
                )
                code += f"\nworkload('/input',{case!r},{variant!r})"
                with pool.checkout(
                    limits={"max_memory": cap * 1_000_000}
                ) as session:
                    try:
                        elapsed, rows = session.feed_run(code, mount=mounts)
                    except monty.MontyRuntimeError as exc:
                        if "MemoryError" not in str(exc):
                            raise
                        samples[variant] = None
                        continue
            if expected is None:
                expected = rows
            assert rows == expected, (case, variant)
            if i:
                samples[variant].append(elapsed * 1000)
    assert any(samples.values()), case
    print(
        "CPython" if not cap else f"Monty {cap}MB",
        case,
        {
            name: round(median(times), 2) if times else "exceeded"
            for name, times in samples.items()
        },
    )


def main():
    with TemporaryDirectory(dir=ROOT / "benchmarks") as directory:
        path = Path(directory)
        header = "id,g,v," + ",".join(f"x{i}" for i in range(21)) + "\n"
        for side, offset in (("left", 0), ("right", 3)):
            with (path / f"{side}.csv").open("w") as stream:
                stream.write(header)
                for i in range(12000):
                    stream.write(
                        f"{i},{(i + offset) % 17},{i % 101}"
                        + ",12345" * 21
                        + "\n"
                    )
        for case, rows in (("shift", 150000), ("grouped-shift", 300000)):
            with (path / f"{case}.csv").open("w") as stream:
                stream.write("g,v\n")
                for i in range(rows):
                    stream.write(f"{i % 17},{i}\n")
        for groups in (17, 15000):
            with (path / f"groups{groups}.csv").open("w") as stream:
                stream.write("g,v\n")
                for i in range(30000):
                    stream.write(f"{i % groups},{i}\n")
        with (
            monty.MountDir(
                host_path=ROOT / "piko/src",
                virtual_path="/data",
                mode="read-only",
            ) as src,
            monty.MountDir(
                host_path=path, virtual_path="/input", mode="read-only"
            ) as files,
            monty.Monty() as pool,
        ):
            for cap in (0, 22, 64):
                for case, variants in (
                    ("decimals", ["combined"]),
                    ("grouped-shift", ["eager", "lazy"]),
                    ("shift", ["eager", "lazy"]),
                    ("typing", ["infer", "convert", "combined"]),
                    ("join", ["eager", "tuned", "lazy"]),
                    ("join-partial", ["eager", "tuned", "lazy"]),
                    ("join-inferred", ["eager", "tuned", "lazy"]),
                    ("window", ["eager", "tuned", "lazy"]),
                    ("groups17", ["inferred", "partial", "typed"]),
                    ("groups15000", ["inferred", "partial", "typed"]),
                ):
                    compare(
                        pool if cap else None,
                        [src, files],
                        directory,
                        case,
                        variants,
                        cap,
                    )


if __name__ == "__main__":
    main()
