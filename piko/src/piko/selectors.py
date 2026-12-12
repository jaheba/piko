"""Schema-aware column selections in frame order."""

import re

from piko._expr import _HORIZONTAL, Expr, _column, _unpack
from piko._schema import _NUMBERS


class Selector(Expr):
    """A selection that supports column set operations."""

    def __init__(self, kind, *args):
        """Build a column selection from its kind and operands."""
        Expr.__init__(self, "selector", kind, *args)

    def as_expr(self) -> Expr:
        """Expand the selected columns as ordinary expression operands."""
        return Expr(self._op, *self._args)

    def __sub__(self, other):
        """Exclude another selection or subtract from each selected column."""
        if isinstance(other, Selector):
            return Selector("difference", self, other)
        return Expr.__sub__(self, other)

    def __and__(self, other):
        """Intersect two selections or apply Boolean AND to their values."""
        if isinstance(other, Selector):
            return Selector("intersection", self, other)
        return Expr.__and__(self, other)

    def __or__(self, other):
        """Unite two selections or apply Boolean OR to their values."""
        if isinstance(other, Selector):
            return Selector("union", self, other)
        return Expr.__or__(self, other)

    def __xor__(self, other):
        """Select columns belonging to exactly one of the two selections."""
        if isinstance(other, Selector):
            return Selector("symmetric_difference", self, other)
        return NotImplemented

    def __invert__(self):
        """Select all columns outside this selection."""
        return Selector("complement", self)

    def exclude(self, *names) -> Selector:
        """Remove columns matching the given names or anchored patterns."""
        return Selector("exclude", self, *_unpack(names))


def all() -> Selector:
    """Select every column in frame order."""
    return Selector("all")


def by_dtype(*dtypes) -> Selector:
    """Select columns whose dtype matches any of the supplied dtypes."""
    return Selector("dtype", *_unpack(dtypes))


def numeric() -> Selector:
    """Select integer and floating-point columns in frame order."""
    return by_dtype(*_NUMBERS)


def string() -> Selector:
    """Select columns with the String dtype."""
    return by_dtype("String")


def boolean() -> Selector:
    """Select columns with the Boolean dtype."""
    return by_dtype("Boolean")


def exclude(*names) -> Selector:
    """Select all columns except the named columns or anchored matches."""
    return all().exclude(*names)


def _excluded(source, names, schema):
    patterns = [
        re.compile(name)
        for name in names
        if isinstance(name, str)
        and name.startswith("^")
        and name.endswith("$")
    ]
    return [
        expr
        for expr in _expand(source, schema)
        if expr._args[0] not in names
        and not any(pattern.search(expr._args[0]) for pattern in patterns)
    ]


def _set_selection(kind, values, schema):
    left = {expr._args[0] for expr in _expand(values[0], schema)}
    if kind == "complement":
        chosen = set(schema) - left
    else:
        right = {expr._args[0] for expr in _expand(values[1], schema)}
        if kind == "difference":
            chosen = left - right
        elif kind == "intersection":
            chosen = left & right
        elif kind == "union":
            chosen = left | right
        else:
            chosen = left ^ right

    # Set operations always emit columns in frame order.
    return [_column(name) for name in schema if name in chosen]


def _expand(expr, schema):
    if expr._op == "selector":
        kind, *values = expr._args
        if kind == "names":
            return [_column(name) for name in values]
        if kind == "exclude":
            return _excluded(values[0], values[1:], schema)
        if kind in (
            "difference",
            "intersection",
            "union",
            "symmetric_difference",
            "complement",
        ):
            return _set_selection(kind, values, schema)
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
        return _excluded(source, names, schema)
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
