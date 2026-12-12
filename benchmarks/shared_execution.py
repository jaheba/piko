"""Compare two Piko source trees, including eager and lazy pipelines.

Pass the previous checkout's source root (piko/src or src) as the sole
argument. Both versions must support lazy queries. Each timed loop excludes
imports and input setup.
"""

import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import pydantic_monty as monty

SOURCE = Path(__file__).resolve().parents[1] / "piko/src"
# Execute the same code in a fresh interpreter for each version and round.
WORKLOAD = """
from time import perf_counter
import piko as pk

def measure(size):
    frame = pk.DataFrame({"n":list(range(size)), "k":[i%17 for i in range(size)]})
    keep = pk.col("k").ge(8)
    delta = pk.col("n") - pk.col("k")
    def pipeline(source):
        return (source.filter(keep).with_columns(delta=delta)
                .select("k","delta").sort("delta",descending=True).head(10))

    plan = pipeline(frame.lazy())
    expected = pipeline(frame)
    value = pk.col("n")
    totals = {"total":value.sum(), "avg":value.mean(), "valid":value.count(), "rows":pk.len()}
    derived = {f"x{i}": value+i for i in range(12)}
    wide = frame.lazy().with_columns(**derived).select("k","x3")
    tuned = derived["x3"].alias("x3")
    operations = {
        "wide eager": lambda: frame.with_columns(**derived).select("k","x3"),
        "wide tuned": lambda: frame.select("k",tuned),
        "wide lazy": lambda: wide.collect(),
        "group sum": lambda: frame.group_by("k").agg(total=totals["total"]),
        "group mixed": lambda: frame.group_by("k").agg(**totals),
        "filter": lambda: frame.filter(keep),
        "select": lambda: frame.select("k", "n"),
        "with_columns": lambda: frame.with_columns(delta=delta),
        "sort": lambda: frame.sort("k", descending=True),
        "head": lambda: frame.head(10),
        "eager": lambda: pipeline(frame),
        "collect": lambda: plan.collect(),
        "build+collect": lambda: pipeline(frame.lazy()).collect(),
    }
    results = {}
    for name, run in operations.items():
        result = run()
        if name.startswith("wide"):
            assert result.equals(frame.select("k",tuned))
        if name in ("collect", "build+collect"):
            assert result.rows() == expected.rows() and result.schema == expected.schema
        check = [result.shape, result.schema, result.head(10).rows()]
        calls = 500 if size == 16 or name == "head" else 4
        while True:
            start = perf_counter()
            for _ in range(calls):
                run()
            elapsed = perf_counter()-start
            if elapsed >= 0.008:
                break
            calls *= 2
        results[str(size)+" "+name] = [check, elapsed*1e6/calls]
    return results

samples = measure(16)
samples.update(measure(10000))
"""


def run(pool, source):
    if pool is None:
        code = (
            f"import sys,json\nsys.path.insert(0,{str(source)!r})\n" + WORKLOAD
        )
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-IB",
                    "-c",
                    code + "print(json.dumps(samples))",
                ]
            )
        )
    with (
        monty.MountDir(
            host_path=source, virtual_path="/data", mode="read-only"
        ) as mount,
        pool.checkout() as session,
    ):
        return session.feed_run(WORKLOAD + "samples", mount=[mount])


def compare(pool, baseline):
    timings = [{}, {}]
    checks = {}
    for i in range(8):
        for version in (i % 2, 1 - i % 2):
            for name, (result, elapsed) in run(
                pool, (baseline, SOURCE)[version]
            ).items():
                assert checks.setdefault(name, result) == result, name
                if i:
                    timings[version].setdefault(name, []).append(elapsed)
    print(
        "Monty" if pool is not None else "CPython",
        "median microseconds per call",
    )
    print(f"{'rows / operation':20} {'before':>9} {'after':>9} {'change':>6}")
    for name, old in timings[0].items():
        before, after = median(old), median(timings[1][name])
        print(
            f"{name:20} {before:9.2f} {after:9.2f} {after / before - 1:+6.1%}"
        )


if __name__ == "__main__":
    baseline = Path(sys.argv[1]).resolve(strict=True)
    compare(None, baseline)
    with monty.Monty() as pool:
        compare(pool, baseline)
