"""Sort by the expected charge while preserving ties."""

from functools import partial


def prepare(api, columns, ordering):
    frame = api.DataFrame(columns)
    return partial(frame.sort, "expected_cents", **ordering)


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("sort",)})
