"""Compile expressions into typed readers for rows or groups."""

from piko._schema import _check_int, _scalar_type

_COMPARISONS = ('eq', 'ne', 'lt', 'le', 'gt', 'ge')

# All-null columns can participate in arithmetic and numeric reductions.
_NUMERIC = ('Int64', 'Float64', 'Null')


def _binary_type(op, left, right):
    """Resolve the result dtype or reject incompatible operand dtypes."""
    if op in ('and', 'or'):
        if left in ('Boolean', 'Null') and right in ('Boolean', 'Null'):
            return 'Boolean'
    elif op in _COMPARISONS:
        if (
            left == right
            or 'Null' in (left, right)
            or (left in _NUMERIC and right in _NUMERIC)
        ):
            return 'Boolean'
    elif op in ('add', 'sub', 'mul', 'div') and left in _NUMERIC and right in _NUMERIC:
        if op == 'div' or 'Float64' in (left, right):
            return 'Float64'
        if 'Int64' in (left, right):
            return 'Int64'
        return 'Null'
    raise TypeError(f'cannot apply {op} to {left} and {right}')


def _binary(op, left, right):
    """Apply a validated binary operation to two scalar values."""
    # A decisive Boolean operand takes precedence over null propagation.
    if op == 'and' and (left is False or right is False):
        return False
    if op == 'or' and (left is True or right is True):
        return True
    if left is None or right is None:
        return None

    if op == 'add':
        result = left + right
    elif op == 'sub':
        result = left - right
    elif op == 'mul':
        result = left * right
    elif op == 'div':
        return left / right
    elif op == 'eq':
        return left == right
    elif op == 'ne':
        return left != right
    elif op == 'lt':
        return left < right
    elif op == 'le':
        return left <= right
    elif op == 'gt':
        return left > right
    elif op == 'ge':
        return left >= right
    elif op == 'and':
        return left and right
    else:
        return left or right

    if type(result) is int:
        return _check_int(result)
    return result


def _reduce(op, read, columns, rows, dtype):
    """Reduce the non-null values read from the rows in a group."""
    total = 0.0 if dtype == 'Float64' else 0
    count = 0
    for row in rows:
        value = read(columns, row)
        if value is not None:
            total += value
            count += 1
    if op == 'mean':
        return total / count if count else None
    if type(total) is int:
        return _check_int(total)
    return total


def _compile(expr, schema, grouped=False):
    """Return the inferred dtype and a callable for a schema-checked expression.

    The callable takes the frame's column data and either a single row index
    or, when grouped, the list of row indices for one group.
    """
    op = expr._op
    args = expr._args
    if op == 'col':
        name = args[0]
        if name not in schema:
            raise ValueError(
                f'unknown column {name!r}. Available columns: {list(schema)}'
            )
        if grouped:
            raise ValueError(f'column {name!r} in agg() needs sum() or mean()')
        return schema[name], lambda columns, row: columns[name][row]
    if op == 'lit':
        value = args[0]
        return _scalar_type(value), lambda columns, row: value
    if op == 'alias':
        return _compile(args[0], schema, grouped)
    if op in ('sum', 'mean'):
        if not grouped:
            raise ValueError(f'{op}() requires group_by().agg()')
        dtype, read = _compile(args[0], schema)
        if dtype not in _NUMERIC:
            raise TypeError(f'{op}() requires a numeric expression')
        dtype = 'Float64' if op == 'mean' or dtype == 'Float64' else 'Int64'
        return dtype, lambda columns, rows: _reduce(op, read, columns, rows, dtype)
    if op == 'not':
        dtype, read = _compile(args[0], schema, grouped)
        if dtype not in ('Boolean', 'Null'):
            raise TypeError(f'cannot invert {dtype}')
        return 'Boolean', lambda columns, row: _invert(read(columns, row))
    if op == 'is_null':
        _, read = _compile(args[0], schema, grouped)
        return 'Boolean', lambda columns, row: read(columns, row) is None
    left_type, left = _compile(args[0], schema, grouped)
    right_type, right = _compile(args[1], schema, grouped)
    dtype = _binary_type(op, left_type, right_type)
    return dtype, lambda columns, row: _binary(
        op, left(columns, row), right(columns, row)
    )


def _invert(value):
    """Negate a Boolean scalar while preserving null."""
    return None if value is None else not value
