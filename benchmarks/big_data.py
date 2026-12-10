"""Summarize invoice discrepancies by vendor over a large batch."""


def prepare(api, columns, _ordering):
    frame = api.DataFrame(columns)
    delta = (api.col("charged_cents") - api.col("expected_cents")).alias(
        "delta_cents"
    )
    discrepancy = api.col("delta_cents")
    is_discrepancy = discrepancy.ne(0)
    net = discrepancy.sum()
    smallest = discrepancy.min()
    largest = discrepancy.max()

    def run():
        # Sort the small result so both backends can group in any order.
        return (
            frame.select("vendor", delta)
            .filter(is_discrepancy)
            .group_by("vendor")
            .agg(net_delta=net, min_delta=smallest, max_delta=largest)
            .sort("vendor")
        )

    return run


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("big_data",)})
