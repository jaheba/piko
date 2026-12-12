"""Time full sorting, explicit top_k and lazy sort/head on CPython and Monty."""

from random import Random
from time import perf_counter

import piko as pk


def operations(size, k):
    # Deterministic scores with ties, in neither ascending nor descending order.
    rng = Random(42)
    frame = pk.DataFrame(
        {
            "id": range(size),
            "score": [rng.randrange(4093) for _ in range(size)],
            "cost": [i % 43 for i in range(size)],
        }
    )
    plan = frame.lazy().sort("score", descending=True).head(k)
    return (
        lambda: frame.sort("score", descending=True).head(k),
        lambda: frame.top_k(k, by="score"),
        lambda: plan.collect(),
        lambda: frame.lazy().sort("score", descending=True).head(k).collect(),
    )


def measure(size, k):
    runs = operations(size, k)
    expected = runs[0]()
    for run in runs:
        assert run().equals(expected)
    times = [[] for _ in runs]
    calls = 100 if size < 1000 else 1
    for i in range(9):
        for offset in range(len(runs)):
            index = (i + offset) % len(runs)
            run = runs[index]
            start = perf_counter()
            for _ in range(calls):
                run()
            times[index].append((perf_counter() - start) * 1e6 / calls)
    return [sorted(t)[4] for t in times]


def main():
    import tracemalloc
    from pathlib import Path

    import pydantic_monty as monty

    root = Path(__file__).resolve().parents[1]
    workload = Path(__file__).read_text().split("def main():")[0]
    cases = [(100, 10), (100_000, 10), (100_000, 1000), (100_000, 50_000)]
    print(
        "runtime rows k full_sort eager_top_k collect build+collect (median us)"
    )
    for size, k in cases:
        print("CPython", size, k, *[round(x, 2) for x in measure(size, k)])
    with (
        monty.MountDir(
            host_path=root / "piko/src", virtual_path="/data", mode="read-only"
        ) as src,
        monty.Monty() as pool,
    ):
        for size, k in cases:
            with pool.checkout() as session:
                result = session.feed_run(
                    workload + f"measure({size},{k})",
                    mount=[src],
                )
            print("Monty", size, k, *[round(x, 2) for x in result])
    peaks = []
    for run in operations(100_000, 10):
        tracemalloc.start()
        try:
            run()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    print("CPython 100000 10 peak bytes", *peaks)


if __name__ == "__main__":
    main()
