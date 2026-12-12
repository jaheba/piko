"""Measure independent filters at four retention rates, including plan costs."""

from time import perf_counter

import piko as pk


def measure(size, retention, rounds):
    frame = pk.DataFrame(
        {
            "id": range(size),
            "price": [(i * 379) % 2000 for i in range(size)],
            "qty": [i % 7 + 1 for i in range(size)],
            "bucket": [(i * 73) % 100 for i in range(size)],
        }
    )
    amount = pk.col("price") * pk.col("qty")
    keep = pk.col("bucket").lt(retention)

    def pipeline(source):
        return (
            source.with_columns(total=amount)
            .filter(keep)
            .select("id", "total")
        )

    plan = pipeline(frame.lazy())
    runs = (
        lambda: pipeline(frame),
        lambda: frame.filter(keep).select("id", total=amount),
        lambda: plan.collect(),
        lambda: pipeline(frame.lazy()).collect(),
    )
    expected = runs[0]()
    for run in runs:
        assert run().equals(expected)
    times = [[] for _ in runs]
    calls = max(1, 10_000 // size)
    for i in range(rounds):
        for offset in range(len(runs)):
            index = (i + offset) % len(runs)
            run = runs[index]
            start = perf_counter()
            for _ in range(calls):
                run()
            times[index].append((perf_counter() - start) * 1e6 / calls)
    return [sorted(t)[rounds // 2] for t in times]


def main():
    from pathlib import Path

    import pydantic_monty as monty

    root = Path(__file__).resolve().parents[1]
    workload = Path(__file__).read_text().split("def main():")[0]
    cases = [
        (size, pct) for size in (100, 100_000) for pct in (1, 10, 50, 100)
    ]
    print(
        "runtime rows retention% eager tuned collect build+collect (median us)"
    )
    for size, pct in cases:
        print(
            "CPython", size, pct, *[round(x, 2) for x in measure(size, pct, 9)]
        )
    with (
        monty.MountDir(
            host_path=root / "piko/src", virtual_path="/data", mode="read-only"
        ) as src,
        monty.Monty() as pool,
    ):
        for size, pct in cases:
            with pool.checkout() as session:
                values = session.feed_run(
                    workload + f"measure({size},{pct},9)", mount=[src]
                )
            print("Monty", size, pct, *[round(x, 2) for x in values])


if __name__ == "__main__":
    main()
