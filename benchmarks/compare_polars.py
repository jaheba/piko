"""Benchmark Piko on CPython or Monty against Polars."""

import os
import platform
import shutil
import subprocess
import sys
from ast import literal_eval
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import median
from tempfile import TemporaryFile

import click
from click.core import ParameterSource
from rich import box
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text

HERE = Path(__file__).resolve().parent
WORKLOADS = {
    "construct": "construct.py",
    "filter": "filter_rows.py",
    "projection": "project_columns.py",
    "select": "select_columns.py",
    "sort": "sort_rows.py",
    "group_by": "group_totals.py",
    "to_dicts": "export_dicts.py",
    "invoice_review": "invoice_review.py",
    "rolling_charges": "rolling_charges.py",
    "big_data": "big_data.py",
}
STANDARD_SIZES = (10, 100, 1_000, 10_000)
LARGE_SIZES = (100_000, 1_000_000)


@dataclass(frozen=True)
class Backend:
    title: str
    command: tuple[str, ...]
    module: str = "piko"


def execute(command: tuple[str, ...], source: str, *, memory: bool = False):
    with (
        TemporaryFile(mode="w+t", encoding="utf-8") as stdout,
        TemporaryFile(mode="w+t", encoding="utf-8") as stderr,
        subprocess.Popen(
            [*command, "-c", source], stdout=stdout, stderr=stderr
        ) as child,
    ):
        peak = None
        if memory:
            # wait4 returns the peak of this child, including a standalone Monty.
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            # macOS returns bytes, while Linux returns KiB.
            unit = 1024**2 if sys.platform == "darwin" else 1024
            peak = usage.ru_maxrss / unit
        else:
            child.wait()

        if child.returncode:
            stderr.seek(0)
            raise RuntimeError(
                f"{command[0]} benchmark failed:\n{stderr.read()}"
            )
        stdout.seek(0)
        return literal_eval(stdout.read()), peak


def run_case(backend, source, size, phase, repeat=1, *, memory=False):
    code = (
        f"{source}\n"
        f"import {backend.module} as api\n"
        f"print(measure(api, prepare, {size}, {phase!r}, {repeat}))"
    )
    # Give the workload a module name so its standalone CLI stays inactive.
    script = f"exec({code!r}, {{'__name__': 'piko_benchmark'}})"
    return execute(backend.command, script, memory=memory)


def memory_cell(backend, source, size):
    _, import_peak = run_case(backend, source, size, "import", memory=True)
    _, setup_peak = run_case(backend, source, size, "setup", memory=True)
    rows, run_peak = run_case(backend, source, size, "memory", memory=True)
    setup = max(0, setup_peak - import_peak)
    peak = max(setup, run_peak - import_peak)
    return rows, f"{setup:.1f} → {peak:.1f}"


def timing_cell(backend, source, size, repeat):
    (rows, samples), _ = run_case(backend, source, size, "timing", repeat)
    return rows, median(samples)


def three_significant_digits(value):
    return Decimal(f"{value:#.3g}")


def format_duration(seconds):
    # Round before choosing a unit so 999.9 µs displays as 1.00 ms.
    rounded = three_significant_digits(seconds)
    for scale, unit in ((0, "s"), (3, "ms"), (6, "µs")):
        value = rounded.scaleb(scale)
        if value >= 1:
            return f"{value:,f} {unit}"
    return f"{rounded.scaleb(9):,f} ns"


def round_ratio(value):
    # The leading zero counts toward the three digits shown for speedups.
    if value < 1:
        return Decimal(f"{value:.2f}")
    return three_significant_digits(value)


def format_comparison(seconds, baseline, ratio_width):
    cell = Text(format_duration(seconds))
    # Color the rounded ratio so a displayed 1.00 always looks neutral.
    ratio = round_ratio(seconds / baseline)
    if ratio == 1:
        style = "dim"
    elif ratio < 1:
        style = "bold green" if ratio <= 0.5 else "green"
    else:
        style = "bold red" if ratio >= 2 else "yellow"
    label = f"({ratio})"
    cell.append(f" {label:>{ratio_width}}", style=style)
    return cell


def measure_case(backends, name, source, size, repeat, *, memory):
    reference = None
    expected_rows = None
    cells = []
    for backend in backends:
        if not memory:
            # Check actual values without serializing millions of rows.
            check_size = min(size, 1_000)
            result, _ = run_case(backend, source, check_size, "check")
            if reference is not None and result != reference:
                raise RuntimeError(
                    f"{backend.title} returned different values for {name} at {check_size:,} rows"
                )
            reference = result

        if memory:
            rows, cell = memory_cell(backend, source, size)
        else:
            rows, cell = timing_cell(backend, source, size, repeat)
        if expected_rows is not None and rows != expected_rows:
            raise RuntimeError(
                f"{backend.title} returned a different row count for {name} at {size:,} rows"
            )
        expected_rows = rows
        cells.append(cell)

    return cells


def report(backends, workload_sizes, repeat, *, memory):
    shared_source = (HERE / "_workload.py").read_text(encoding="utf-8")
    sources = {
        name: shared_source
        + "\n\n"
        + (HERE / WORKLOADS[name]).read_text(encoding="utf-8")
        for name in workload_sizes
    }
    console = Console(highlight=False)
    samples = "sample" if repeat == 1 else "samples"
    description = (
        "Peak RSS above import baseline in MiB (setup → workload)"
        if memory
        else f"Median time per call ({repeat} {samples}) · Ratios vs. Polars (1.00)"
    )
    console.print(description, style="bold")

    table = Table(
        box=box.SIMPLE, header_style="bold", padding=0, show_edge=False
    )
    table.add_column("Workload")
    table.add_column("Rows", justify="right")
    for backend in backends:
        table.add_column(
            backend.title.replace(" (", "\n(", 1), justify="right"
        )

    cases = []
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
        transient=True,
        disable=not console.is_interactive,
    ) as progress:
        task = progress.add_task(
            "Running benchmarks",
            total=sum(len(sizes) for sizes in workload_sizes.values()),
        )
        for name, source in sources.items():
            for size in workload_sizes[name]:
                progress.update(task, description=f"{name} · {size:,} rows")
                cells = measure_case(
                    backends, name, source, size, repeat, memory=memory
                )
                cases.append((name, size, cells))
                progress.advance(task)

    ratio_width = 0
    if not memory:
        # Use the final column (Polars) as the baseline for each row.
        ratio_width = max(
            (
                len(f"({round_ratio(time / times[-1])})")
                for _, _, times in cases
                for time in times[:-1]
            ),
            default=0,
        )

    previous_name = None
    for name, size, cells in cases:
        if name != previous_name:
            table.add_section()
            previous_name = name
        if not memory:
            *piko_times, baseline = cells
            comparisons = [
                format_comparison(time, baseline, ratio_width)
                for time in piko_times
            ]
            cells = [*comparisons, format_duration(baseline)]
        table.add_row(name, f"{size:,}", *cells)

    # Measure the full table so every case stays on one logical output line.
    table.width = console.measure(
        table, options=console.options.update_width(sys.maxsize)
    ).maximum
    console.print(table, crop=False)


class BenchmarkCommand(click.Command):
    def parse_args(self, ctx, args):
        # Expand the existing space-separated lists into repeatable Click options.
        expanded = []
        list_option = None
        for arg in args:
            if arg in ("--sizes", "--workload"):
                list_option = arg
            elif arg.startswith("-") and not arg[1:].isdigit():
                list_option = None
            elif list_option is not None and expanded[-1] != list_option:
                expanded.append(list_option)
            expanded.append(arg)
        return super().parse_args(ctx, expanded)


@click.command(cls=BenchmarkCommand, help=__doc__)
@click.option(
    "--sizes",
    type=click.IntRange(min=1),
    multiple=True,
    metavar="N...",
    help="Row counts. Defaults to 10 100 1000 10000, or 100000 1000000 for big_data and memory runs.",
)
@click.option(
    "--workload",
    "workloads",
    type=click.Choice(tuple(WORKLOADS)),
    multiple=True,
    default=tuple(name for name in WORKLOADS if name != "big_data"),
    help="Select workloads to run. The big_data workload is opt-in.",
)
@click.option(
    "--monty",
    multiple=True,
    is_flag=False,
    flag_value="monty",
    metavar="[PATH]",
    help="Also run Piko on Monty. Repeat to compare multiple builds.",
)
@click.option(
    "--repeat",
    type=click.IntRange(min=1),
    default=5,
    show_default=True,
    help="Timed samples per case and backend.",
)
@click.option(
    "--memory",
    is_flag=True,
    help="Compare peak RSS above the import baseline (macOS and Linux).",
)
@click.pass_context
def main(ctx, sizes, workloads, monty, repeat, memory) -> None:
    if (
        memory
        and ctx.get_parameter_source("repeat") == ParameterSource.COMMANDLINE
    ):
        raise click.UsageError("--repeat applies only to timing runs")
    if memory and sys.platform not in ("darwin", "linux"):
        raise click.UsageError("--memory requires macOS or Linux")

    backends = [Backend("Piko (CPython)", (sys.executable,))]
    versions = []
    for i, binary in enumerate(monty, start=1):
        path = shutil.which(binary)
        if path is None:
            raise click.BadParameter(
                f"Monty executable not found: {binary}", param_hint="--monty"
            )
        title = f"Piko (Monty {i})" if len(monty) > 1 else "Piko (Monty)"
        mount = f"{HERE.parent / 'piko/src'}::/data::ro"
        backends.append(Backend(title, (path, "--mount", mount)))
        version = subprocess.check_output(
            [path, "--version"], text=True
        ).strip()
        versions.append(f"{title} uses {version} at {path}")

    backends.append(Backend("Polars (CPython)", (sys.executable,), "polars"))

    polars, _ = execute(
        (sys.executable,),
        "import polars; print((polars.__version__, polars.thread_pool_size()))",
    )
    print(
        f"{platform.python_implementation()} {platform.python_version()} on {platform.platform()}"
    )
    print(f"Polars {polars[0]}, {polars[1]} threads")
    for version in versions:
        print(version)
    print()

    workload_sizes = {
        name: sizes
        or (LARGE_SIZES if memory or name == "big_data" else STANDARD_SIZES)
        for name in workloads
    }
    report(backends, workload_sizes, repeat, memory=memory)


if __name__ == "__main__":
    main()
