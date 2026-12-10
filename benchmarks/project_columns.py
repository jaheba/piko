"""Select existing invoice columns by name, expression, and alias."""

from functools import partial


def prepare(api, columns, _ordering):
    frame = api.DataFrame(columns)
    return partial(
        frame.select,
        "invoice_id",
        api.col("vendor"),
        api.col("charged_cents").alias("actual_cents"),
    )


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("projection",)})
