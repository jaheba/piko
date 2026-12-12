"""Measure Piko equality joins on CPython and one or more Monty builds."""

import argparse
import csv
import inspect
import sys
from pathlib import Path
from statistics import median

from compare_polars import execute


def measure(api, case, n, repeat):
    from time import perf_counter

    # Limit fan-out to four matches per key. A null on the lookup side
    # never matches, so larger inputs cannot cause a quadratic null join.
    keys = list(range(n))
    ids = keys
    lookup = keys
    left_type, right_type = api.Int64, api.Int64
    on = ["k"]
    how = "left"
    if case == "inner":
        lookup = keys[::2]
        how = "inner"
    elif case == "mixed":
        left_type, right_type = api.UInt32, api.Int64
    elif case == "duplicates":
        ids = lookup = [i // 4 for i in keys]
        how = "inner"
    elif case == "late duplicate":
        lookup = keys[:-1] + [0]
    elif case == "nullable":
        ids = [None if i % 5 == 0 else i for i in keys]
        lookup = [None if i % 7 == 0 else i for i in keys]
    elif case == "full":
        lookup = [i + n // 2 for i in keys]
        how = "full"
    elif case == "semi":
        lookup = keys[::2]
        how = "semi"
    elif case == "composite":
        ids = lookup = [i // 16 for i in keys]
        on.append("part")

    left = {"k": ids, "v": keys}
    right = {"k": lookup, "w": list(range(len(lookup)))}
    if case == "composite":
        left["part"] = right["part"] = [i % 16 for i in keys]
    a = api.DataFrame(left, schema_overrides={"k": left_type})
    b = api.DataFrame(right, schema_overrides={"k": right_type})

    def run():
        return a.join(
            b, on=on, how=how, maintain_order="left_right", coalesce=True
        )

    result = run()
    if not repeat:
        return [(k, str(v)) for k, v in result.schema.items()], result.rows()
    height = result.height
    result = None
    samples = []
    for _ in range(repeat):
        start = perf_counter()
        run()
        samples.append(perf_counter() - start)
    return height, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monty", type=Path, action="append", default=[])
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args()
    if min(args.rows, args.repeat) < 1:
        parser.error("rows and repeat must be positive")

    mount = f"{Path(__file__).resolve().parents[1] / 'piko/src'}::/data::ro"
    runtimes = [
        ("Polars", "polars", (sys.executable,)),
        ("CPython", "piko", (sys.executable,)),
    ]
    for path in args.monty:
        runtimes.append(
            (path.name, "piko", (str(path.resolve()), "--mount", mount))
        )

    writer = csv.writer(sys.stdout)
    writer.writerow(
        ["case", "runtime", "rows", "result_rows", "median_ms", "peak_mib"]
    )
    for case in (
        "unique",
        "inner",
        "mixed",
        "nullable",
        "duplicates",
        "late duplicate",
        "full",
        "composite",
        "semi",
    ):
        expected = None
        height = None
        for name, module, command in runtimes:
            source = f"import {module} as api\n" + inspect.getsource(measure)
            check = source + f"\nprint(measure(api, {case!r}, 257, 0))"
            actual, _ = execute(command, check)
            if expected is not None and actual != expected:
                raise ValueError(f"{name} disagrees with Polars for {case}")
            expected = actual

            script = (
                source
                + f"\nprint(measure(api, {case!r}, {args.rows}, {args.repeat}))"
            )
            (rows, samples), peak = execute(command, script, memory=True)
            if height is not None and rows != height:
                raise ValueError(
                    f"{name} returned {rows} rows instead of {height}"
                )
            height = rows
            writer.writerow(
                [
                    case,
                    name,
                    args.rows,
                    rows,
                    round(1000 * median(samples), 3),
                    round(peak, 2),
                ]
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
