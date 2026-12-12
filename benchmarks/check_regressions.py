"""Check join and window scaling and peak allocations on one runner."""

import tracemalloc
from functools import partial
from statistics import median
from timeit import repeat

import piko as pk


def check_cross_join():
    left = pk.DataFrame({"a": range(400)})
    right = pk.DataFrame({"b": range(400)})
    tracemalloc.start()
    try:
        result = left.join(right, how="cross", maintain_order="right")
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.shape == (160_000, 2)
    print(f"Cross join used {peak:,} bytes at peak, {retained:,} retained")
    # Two output columns dominate retained memory. A pair table or two
    # temporary index columns would take at least as much space again.
    assert peak < 1.75 * retained, (
        "cross join allocated excess temporary memory"
    )


def elapsed(operation, width):
    return median(repeat(lambda: operation(width), number=3, repeat=5))


def check_window_scaling():
    values = pk.Series([float(i % 99) / 17 for i in range(12_000)])
    for name in ("rolling_sum", "rolling_mean", "rolling_std"):
        operation = getattr(values, name)

        narrow = elapsed(operation, 8)
        wide = elapsed(operation, 512)
        print(
            f"{name} with a 64× wider window took {wide / narrow:.2f}× as long"
        )
        # Compare on the same host. Leave headroom for scheduling noise while
        # catching repeated full-window scans as window width increases.
        assert wide < 6 * narrow, f"{name} runtime grew with window width"


def check_top_k_memory():
    n = 100_000
    frame = pk.DataFrame({"v": [(i * 37) % n for i in range(n)]})
    for name, run in (
        ("top_k", lambda: frame.top_k(10, by="v")),
        (
            "lazy sort/head",
            lambda: frame.lazy().sort("v", descending=True).head(10).collect(),
        ),
    ):
        tracemalloc.start()
        try:
            top = run()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert top["v"].to_list() == list(range(n - 1, n - 11, -1))
        print(f"{name} on {n:,} rows used {peak:,} bytes at peak")
        # A full row-index list alone would need at least one pointer per row.
        assert peak < 4 * n, f"{name} allocated indices for the whole table"


def check_predicate_join_scaling():
    for op in ("eq", "gt"):
        samples = []
        for n in (500, 4_000):
            left = pk.DataFrame({"a": range(n)})
            start = 0 if op == "eq" else n - 1
            right = pk.DataFrame({"b": range(start, start + n)})
            expr = getattr(pk.col("a"), op)(pk.col("b"))

            run = partial(left.join_where, right, expr)

            assert run().height == (n if op == "eq" else 0)
            samples.append(median(repeat(run, number=3, repeat=5)))
        ratio = samples[1] / samples[0]
        print(
            f"8× more rows on each side of {op} join took {ratio:.2f}× as long"
        )
        # A pairwise scan would examine 64 times as many pairs.
        assert ratio < 32, f"{op} join scanned the cross product"


def check_ndjson_memory():
    raw = b'{"group":"blue","n":5}\n' * 30_000
    tracemalloc.start()
    try:
        table = pk.read_ndjson(raw)
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert table.shape == (30_000, 2)
    print(f"NDJSON used {peak:,} bytes at peak, {retained:,} retained")
    # Retaining every decoded record dictionary costs more than the output columns.
    assert peak < 2 * retained, "NDJSON retained excess intermediate records"


if __name__ == "__main__":
    check_cross_join()
    check_window_scaling()
    check_top_k_memory()
    check_predicate_join_scaling()
    check_ndjson_memory()
