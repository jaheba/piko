"""Common workload setup and measurements that also run inside Monty."""

from random import Random
from time import perf_counter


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


def comparable(result):
    if isinstance(result, list):
        return result
    schema = tuple((name, str(dtype)) for name, dtype in result.schema.items())
    return schema, result.rows()


def elapsed(run, calls):
    start = perf_counter()
    for _ in range(calls):
        run()
    return perf_counter() - start


def measure(api, prepare, size, phase, repeat):
    # Initialize Polars's worker pool before establishing the import baseline.
    is_polars = api.__name__ == "polars"
    if is_polars:
        api.thread_pool_size()
    if phase == "import":
        return None

    columns = invoice_columns(size)
    # Piko already preserves ties and first-seen group order.
    ordering = {"maintain_order": True} if is_polars else {}
    run = prepare(api, columns, ordering)
    if phase == "setup":
        return None

    result = run()
    if phase == "check":
        return comparable(result)

    rows = len(result) if isinstance(result, list) else result.shape[0]
    if phase == "memory":
        return rows

    # Release the warm-up result so each timed call starts with only its inputs.
    result = None

    # Time a batch inside the interpreter to amortize clock and loop overhead.
    calls = 1
    while elapsed(run, calls) < 0.02:
        calls *= 2
    return rows, [elapsed(run, calls) / calls for _ in range(repeat)]
