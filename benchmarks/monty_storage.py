"""Compare two Monty CLIs on identical typed Piko columns.

Run with uv run --locked python benchmarks/monty_storage.py BASELINE PACKED.
Memory measures fresh processes. Timings exclude imports and input generation.
"""

import argparse
import csv
import sys
from pathlib import Path
from statistics import median

from compare_polars import execute

CASES = {
    "UInt8": ("UInt8", "i % 128"),
    "Int64 small": ("Int64", "i % 128"),
    "Int64 wide": ("Int64", "1000 + i % 128"),
    "Int64 nullable": ("Int64", "None if i % 5 == 0 else i % 128"),
    "UInt64 high": ("UInt64", "2**63 + i % 128"),
    "Float32": ("Float32", "(i % 128) * 0.25"),
    "Float64": ("Float64", "(i % 128) * 0.25"),
    "Boolean": ("Boolean", "i % 2 == 0"),
}

# Run the clock inside the sandbox. Repeat a single typed batch for the
# memory test so that input generation doesn't dominate peak RSS.
WORKLOAD = """
from time import perf_counter
import piko as pk

def measure(n, dtype, copies, repeats):
    x = [VALUE for i in range(n)]
    schema = {"x": getattr(pk, dtype)}
    if copies:
        frame = pk.DataFrame({"x": x}, schema=schema)
        return pk.concat([frame] * copies).height

    data = {"x": x, "g": [i % 17 for i in range(n)]}
    schema["g"] = pk.Int64
    frame = pk.DataFrame(data, schema=schema)
    maximum = pk.col("x").max()
    window = maximum.over("g")
    rolling = pk.col("x").rolling_max(16, min_samples=1)
    results = []
    for run in (
        lambda: pk.DataFrame(data, schema=schema),
        lambda: frame.group_by("g").agg(maximum),
        lambda: frame.select(window),
        lambda: frame.select(rolling),
    ):
        result = run()
        if not repeats:
            results.append((result.schema, result.rows()))
            continue
        result = None
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            run()
            samples.append(perf_counter() - start)
        results.append(samples)
    return results
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--copies", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()
    if min(args.rows, args.copies, args.repeat, args.processes) < 1:
        parser.error("benchmark parameters must be positive")

    mount = f"{Path(__file__).resolve().parents[1] / 'piko/src'}::/data::ro"
    commands = [
        (str(path.resolve()), "--mount", mount)
        for path in (args.baseline, args.packed)
    ]
    imports = [
        median(
            execute(cmd, "import piko; print(0)", memory=True)[1]
            for _ in range(args.processes)
        )
        for cmd in commands
    ]
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "case",
            "build",
            "concat_peak_mib",
            "construct_ms",
            "group_max_ms",
            "over_max_ms",
            "rolling_max_ms",
        ]
    )
    for case, (dtype, expression) in CASES.items():
        source = WORKLOAD.replace("VALUE", expression)
        check = source + f"\nprint(measure(257, {dtype!r}, 0, 0))"
        reference = execute((sys.executable,), check)[0]
        for cmd in commands:
            if execute(cmd, check)[0] != reference:
                raise ValueError(f"{case} results differ for {cmd[0]}")

        peaks = [[], []]
        times = [[[] for _ in range(4)] for _ in commands]
        for trial in range(args.processes):
            # Alternate execution order to avoid favoring the first build.
            for index in (0, 1) if trial % 2 == 0 else (1, 0):
                cmd = commands[index]
                code = (
                    source
                    + f"\nprint(measure({args.rows}, {dtype!r}, {args.copies}, 0))"
                )
                height, peak = execute(cmd, code, memory=True)
                if height != args.rows * args.copies:
                    raise ValueError(f"unexpected concat height for {case}")
                peaks[index].append(peak - imports[index])
                code = (
                    source
                    + f"\nprint(measure({args.rows}, {dtype!r}, 0, {args.repeat}))"
                )
                samples, _ = execute(cmd, code)
                for dest, values in zip(times[index], samples, strict=True):
                    dest.extend(values)

        for index, name in enumerate(("base", "packed")):
            writer.writerow(
                [
                    case,
                    name,
                    round(median(peaks[index]), 3),
                    *[round(median(v) * 1000, 3) for v in times[index]],
                ]
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
