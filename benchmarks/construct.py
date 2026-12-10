"""Construct an invoice frame from Python columns."""

from functools import partial


def prepare(api, columns, _ordering):
    return partial(api.DataFrame, columns)


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("construct",)})
