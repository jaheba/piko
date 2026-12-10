"""Sum expected and actual charges by vendor."""


def prepare(api, columns, ordering):
    frame = api.DataFrame(columns)
    expected = api.col("expected_cents").sum()
    charged = api.col("charged_cents").sum()

    def run():
        return frame.group_by("vendor", **ordering).agg(
            expected_total=expected, charged_total=charged
        )

    return run


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("group_by",)})
