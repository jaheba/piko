"""Track the median and range of charges for the most recent 512 invoices."""


def prepare(api, columns, _ordering):
    frame = api.DataFrame(columns)
    charge = api.col("charged_cents")
    median, low, high = charge.median(), charge.min(), charge.max()

    def run():
        return frame.rolling("invoice_id", period="512i").agg(
            median_charge=median,
            lowest_charge=low,
            highest_charge=high,
        )

    return run


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("rolling_charges",)})
