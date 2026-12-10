"""Schema-aware column selections in frame order."""

from piko._expr import _HORIZONTAL, Expr, _column, _unpack


def all() -> Expr:
    return Expr("selector", "all")


def by_dtype(*dtypes) -> Expr:
    return Expr("selector", "dtype", *_unpack(dtypes))


def numeric() -> Expr:
    return by_dtype("Int64", "Float64")


def string() -> Expr:
    return by_dtype("String")


def boolean() -> Expr:
    return by_dtype("Boolean")


def exclude(*names) -> Expr:
    return all().exclude(*names)


def _expand(expr, schema):
    if expr._op == "selector":
        kind, *values = expr._args
        if kind == "names":
            return [_column(name) for name in values]
        return [
            _column(name)
            for name, dtype in schema.items()
            if kind == "all" or dtype in values
        ]
    if expr._op in (
        *_HORIZONTAL,
        "coalesce",
        "concat_list",
        "struct_pack",
        "sort_keys",
        "window_keys",
    ):
        # These operations combine all the selected columns into one output.
        sources = expr._args[:-1] if expr._op in _HORIZONTAL else expr._args
        inputs = [
            column for source in sources for column in _expand(source, schema)
        ]
        if not inputs and expr._op != "window_keys":
            raise ValueError(
                f"{expr._op} requires at least one column or value"
            )
        metadata = expr._args[-1:] if expr._op in _HORIZONTAL else ()
        return [Expr(expr._op, *inputs, *metadata)]
    if expr._op == "exclude":
        source, *names = expr._args
        return [
            value
            for value in _expand(source, schema)
            if value._args[0] not in names
        ]
    # Expand selectors inside expressions, broadcasting ordinary operands.
    from piko._expr import _contains_op

    if not _contains_op(expr, ("selector", "exclude")):
        return [expr]
    operands = [
        _expand(arg, schema) if isinstance(arg, Expr) else [arg]
        for arg in expr._args
    ]
    if any(not items for items in operands):
        return []
    width = max(len(items) for items in operands)
    if any(len(items) not in (1, width) for items in operands):
        raise ValueError("selectors expand to incompatible widths")
    return [
        Expr(
            expr._op,
            *(items[0] if len(items) == 1 else items[i] for items in operands),
        )
        for i in range(width)
    ]
