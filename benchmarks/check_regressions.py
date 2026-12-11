"""Check cross-join allocation and rolling-window scaling on one runner."""

import tracemalloc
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


if __name__ == "__main__":
    check_cross_join()
    check_window_scaling()
