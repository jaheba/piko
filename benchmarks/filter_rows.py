"""Keep invoices with a charge of at least 50,000 cents."""

from functools import partial


def prepare(api, columns, _ordering):
    frame = api.DataFrame(columns)
    return partial(frame.filter, api.col("charged_cents").ge(50_000))


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("filter",)})
