"""Compute the difference between the expected and actual charge."""

from functools import partial


def prepare(api, columns, _ordering):
    frame = api.DataFrame(columns)
    delta = api.col("charged_cents") - api.col("expected_cents")
    return partial(frame.select, "invoice_id", delta.alias("delta_cents"))


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("select",)})
