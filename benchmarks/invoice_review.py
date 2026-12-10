"""Find invoice discrepancies in a batch and export them for review."""


def prepare(api, columns, ordering):
    def run():
        delta = api.col("charged_cents") - api.col("expected_cents")
        return (
            api.DataFrame(columns)
            .select("invoice_id", "vendor", delta.alias("delta_cents"))
            .filter(api.col("delta_cents").ne(0))
            .sort("delta_cents", descending=True, **ordering)
            .to_dicts()
        )

    return run


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("invoice_review",)})
