"""Benchmark Piko on CPython or Monty against Polars."""

import os
import platform
import shutil
import subprocess
import sys
from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import TemporaryFile

import click
from click.core import ParameterSource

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
}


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
    return rows, f"{setup:.1f} -> {peak:.1f}"


def timing_cell(backend, source, size, repeat):
    (rows, samples), _ = run_case(backend, source, size, "timing", repeat)
    return rows, median(samples) * 1e6


def report(backends, sizes, names, repeat, *, memory):
    shared_source = (HERE / "_workload.py").read_text(encoding="utf-8")
    sources = {
        name: shared_source
        + "\n\n"
        + (HERE / WORKLOADS[name]).read_text(encoding="utf-8")
        for name in names
    }
    if memory:
        print("Peak RSS above import baseline in MiB (setup -> workload)")
    else:
        print(f"Median of {repeat} samples, in microseconds per call")
    titles = " ".join(f"{backend.title:>18}" for backend in backends)
    show_ratio = not memory and len(backends) <= 3
    ratio_label = "Monty/Polars" if len(backends) == 3 else "Piko/Polars"
    ratio_title = f" {ratio_label:>12}" if show_ratio else ""
    print(f"{'Rows':>10}  {'Workload':<16} {titles}{ratio_title}", flush=True)

    for name, source in sources.items():
        for size in sizes:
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

            if memory:
                values = " ".join(f"{cell:>18}" for cell in cells)
            else:
                values = " ".join(f"{cell:18.2f}" for cell in cells)
                if show_ratio:
                    values += f" {cells[-2] / cells[-1]:11.2f}x"
            print(f"{size:10,}  {name:<16} {values}", flush=True)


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
    help="Row counts. Timing defaults to 10 100 1000 10000, memory to 100000 1000000.",
)
@click.option(
    "--workload",
    "workloads",
    type=click.Choice(tuple(WORKLOADS)),
    multiple=True,
    default=tuple(WORKLOADS),
    help="Select workloads to run.",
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
        mount = f"{HERE.parent / 'src'}::/data::ro"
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

    defaults = (100_000, 1_000_000) if memory else (10, 100, 1_000, 10_000)
    report(backends, sizes or defaults, workloads, repeat, memory=memory)


if __name__ == "__main__":
    main()
