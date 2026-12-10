"""Export all invoice rows as Python dictionaries."""


def prepare(api, columns, _ordering):
    return api.DataFrame(columns).to_dicts


if __name__ == "__main__":
    from compare_polars import main

    main(default_map={"workloads": ("to_dicts",)})
