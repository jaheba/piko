"""Compare Piko and Polars on eager operations over Python column data."""

import argparse
import platform
import subprocess
import sys
from functools import partial
from importlib import import_module
from random import Random
from statistics import median
from timeit import Timer

WORKLOADS = (
    "construct",
    "filter",
    "select",
    "sort",
    "group_by",
    "to_dicts",
    "invoice_review",
)


def invoice_columns(size):
    rng = Random(42)
    expected = [rng.randrange(500, 100_000) for _ in range(size)]
    vendors = [f"vendor-{i:02}" for i in range(16)]
    return {
        "invoice_id": list(range(size)),
        "vendor": [rng.choice(vendors) for _ in range(size)],
        "expected_cents": expected,
        # Some invoices have no charge. Most present charges match the invoice.
        "charged_cents": [
            None if i % 20 == 19 else amount + rng.choice((0, 0, 0, -250, 500))
            for i, amount in enumerate(expected)
        ],
    }


def delta_cents(api):
    return (api.col("charged_cents") - api.col("expected_cents")).alias(
        "delta_cents"
    )


def invoice_review(api, columns, ordering):
    return (
        api.DataFrame(columns)
        .select("invoice_id", "vendor", delta_cents(api))
        .filter(api.col("delta_cents").ne(0))
        .sort("delta_cents", descending=True, **ordering)
        .to_dicts()
    )


def prepare(api, columns, name):
    # Piko already preserves ties and first-seen group order.
    ordering = {"maintain_order": True} if api.__name__ == "polars" else {}
    if name == "construct":
        return partial(api.DataFrame, columns)
    if name == "invoice_review":
        return partial(invoice_review, api, columns, ordering)

    frame = api.DataFrame(columns)
    match name:
        case "filter":
            return partial(frame.filter, api.col("charged_cents").ge(50_000))
        case "select":
            return partial(frame.select, "invoice_id", delta_cents(api))
        case "sort":
            return partial(frame.sort, "expected_cents", **ordering)
        case "group_by":
            expected = api.col("expected_cents").sum()
            charged = api.col("charged_cents").sum()

            def group_by():
                return frame.group_by("vendor", **ordering).agg(
                    expected_total=expected, charged_total=charged
                )

            return group_by
        case "to_dicts":
            return frame.to_dicts
        case _:
            raise ValueError(f"unknown workload {name}")


def comparable(result):
    if isinstance(result, list):
        return result
    schema = tuple((name, str(dtype)) for name, dtype in result.schema.items())
    return schema, result.rows()


def batch_size(timer: Timer) -> int:
    # Batch short calls so timer overhead is small relative to each sample.
    calls = 1
    while timer.timeit(number=calls) < 0.02:
        calls *= 2
    return calls


def timings(piko_call, polars_call, repeat: int) -> tuple[float, float]:
    piko_timer, polars_timer = Timer(piko_call), Timer(polars_call)
    piko_calls, polars_calls = batch_size(piko_timer), batch_size(polars_timer)
    piko_samples = []
    polars_samples = []
    for _ in range(repeat):
        piko_samples.append(piko_timer.timeit(number=piko_calls) / piko_calls)
        polars_samples.append(
            polars_timer.timeit(number=polars_calls) / polars_calls
        )
    return median(piko_samples), median(polars_samples)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def peak_rss_mib() -> float:
    from resource import RUSAGE_SELF, getrusage

    # macOS returns bytes, while Linux returns KiB.
    unit = 1024**2 if sys.platform == "darwin" else 1024
    return getrusage(RUSAGE_SELF).ru_maxrss / unit


def memory_worker(backend: str, workload: str, size: int) -> None:
    api = import_module(backend)
    columns = invoice_columns(size)
    run = prepare(api, columns, workload)
    setup_peak = peak_rss_mib()

    result = run()
    peak = peak_rss_mib()
    rows = len(result) if isinstance(result, list) else result.shape[0]
    print(setup_peak, peak, rows)


def memory_sample(backend: str, name: str, size: int) -> tuple[str, int]:
    # Restart the process because its RSS high-water mark cannot be reset.
    worker = subprocess.run(
        [
            sys.executable,
            __file__,
            "--memory-worker",
            backend,
            name,
            str(size),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    setup, peak, rows = worker.stdout.split()
    return f"{float(setup):.1f} -> {float(peak):.1f}", int(rows)


def report_memory(sizes, names) -> None:
    print("Peak RSS in MiB, from setup through one workload call")
    print()
    print(f"{'Rows':>10}  {'Workload':<16} {'Piko':>18} {'Polars':>18}")
    for size in sizes:
        for name in names:
            piko, piko_rows = memory_sample("piko", name, size)
            polars, polars_rows = memory_sample("polars", name, size)
            if piko_rows != polars_rows:
                raise RuntimeError(
                    f"Piko and Polars produced different row counts for {name} at {size} rows"
                )
            print(
                f"{size:10,}  {name:<16} {piko:>18} {polars:>18}", flush=True
            )


def report_timings(polars_api, sizes, names, repeat: int) -> None:
    piko_api = import_module("piko")
    print(f"Median of {repeat} samples, in microseconds per call")
    print()
    print(
        f"{'Rows':>10}  {'Workload':<16} {'Piko (us)':>12} {'Polars (us)':>12} {'Piko/Polars':>12}"
    )
    for size in sizes:
        columns = invoice_columns(size)
        for name in names:
            piko_call = prepare(piko_api, columns, name)
            polars_call = prepare(polars_api, columns, name)
            if comparable(piko_call()) != comparable(polars_call()):
                raise RuntimeError(
                    f"Piko and Polars disagree on {name} at {size} rows"
                )

            piko, polars = timings(piko_call, polars_call, repeat)
            print(
                f"{size:10,}  {name:<16} {piko * 1e6:12.2f} "
                f"{polars * 1e6:12.2f} {piko / polars:11.2f}x",
                flush=True,
            )


def main() -> None:
    if sys.argv[1:2] == ["--memory-worker"]:
        backend, workload, size = sys.argv[2:]
        memory_worker(backend, workload, int(size))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=positive_int,
        help="row counts (timing: 10 100 1000 10000, memory: 100000 1000000)",
    )
    parser.add_argument(
        "--workload",
        nargs="+",
        choices=WORKLOADS,
        default=WORKLOADS,
        help="workloads to run (default: all)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--repeat",
        type=positive_int,
        default=5,
        help="timed samples per case and backend (default: 5)",
    )
    mode.add_argument(
        "--memory",
        action="store_true",
        help="compare peak RSS (macOS and Linux)",
    )
    args = parser.parse_args()
    if args.memory and sys.platform not in ("darwin", "linux"):
        parser.error("--memory requires macOS or Linux")

    polars = import_module("polars")
    print(
        f"{platform.python_implementation()} {platform.python_version()} on {platform.platform()}"
    )
    print(f"Polars {polars.__version__}, {polars.thread_pool_size()} threads")
    if args.memory:
        report_memory(args.sizes or [100_000, 1_000_000], args.workload)
    else:
        report_timings(
            polars,
            args.sizes or [10, 100, 1_000, 10_000],
            args.workload,
            args.repeat,
        )


if __name__ == "__main__":
    main()
