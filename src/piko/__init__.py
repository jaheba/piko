"""Dataframes and column expressions for CPython and Monty."""

__all__ = ['DataFrame', 'Expr', 'GroupBy', 'col']

_MAX_ROWS = 100
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_COMPARISONS = ('eq', 'ne', 'lt', 'le', 'gt', 'ge')
_NUMERIC = ('Int64', 'Float64', 'Null')


class Expr:
    """A column expression evaluated by a dataframe operation."""

    def __init__(self, op, *args):
        self._op = op
        self._args = args

    def _binary(self, op, other):
        if not isinstance(other, Expr):
            other = Expr('lit', other)
        return Expr(op, self, other)

    def __add__(self, other):
        return self._binary('add', other)

    def __sub__(self, other):
        return self._binary('sub', other)

    def __mul__(self, other):
        return self._binary('mul', other)

    def __truediv__(self, other):
        return self._binary('div', other)

    def eq(self, other):
        return self._binary('eq', other)

    def ne(self, other):
        return self._binary('ne', other)

    def lt(self, other):
        return self._binary('lt', other)

    def le(self, other):
        return self._binary('le', other)

    def gt(self, other):
        return self._binary('gt', other)

    def ge(self, other):
        return self._binary('ge', other)

    def __and__(self, other):
        return self._binary('and', other)

    def __or__(self, other):
        return self._binary('or', other)

    def __invert__(self):
        return Expr('not', self)

    def alias(self, name):
        return Expr('alias', self, _name(name))

    def is_null(self):
        return Expr('is_null', self)

    def sum(self):
        return Expr('sum', self)

    def mean(self):
        return Expr('mean', self)


def col(name):
    """Refer to a column by its exact name."""
    return Expr('col', _name(name))


def _name(value):
    if not isinstance(value, str) or not value:
        raise ValueError('column names must be non-empty strings')
    return value


def _check_int(value):
    if not _INT64_MIN <= value <= _INT64_MAX:
        raise OverflowError('Piko integers must fit in signed 64 bits')
    return value


def _scalar_type(value):
    if value is None:
        return 'Null'
    if type(value) is bool:
        return 'Boolean'
    if type(value) is int:
        _check_int(value)
        return 'Int64'
    if type(value) is float:
        return 'Float64'
    if type(value) is str:
        return 'String'
    raise TypeError('expected a bool, int, float, str, or None')


def _output_name(expr):
    if expr._op == 'col':
        return expr._args[0]
    if expr._op == 'alias':
        return expr._args[1]
    return _output_name(expr._args[0])


def _binary_type(op, left, right):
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
    total = 0.0 if dtype == 'Float64' else 0
    count = 0
    for row in rows:
        value = read(columns, row)
        if value is not None:
            total += value
            count += 1
    if op == 'mean':
        return total / count if count else None
    if dtype == 'Int64':
        return _check_int(total)
    return total


def _compile(expr, schema, grouped=False):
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
    return None if value is None else not value


def _frame(columns, schema, height):
    frame = DataFrame({})
    frame._columns = columns
    frame._schema = schema
    frame._height = height
    return frame


class DataFrame:
    """An eager dataframe with ordered, homogeneous columns."""

    def __init__(self, data):
        if not isinstance(data, dict):
            raise TypeError(
                'DataFrame expects a dict of column names to lists or tuples'
            )
        self._columns = {}
        self._schema = {}
        self._height = 0
        for name, values in data.items():
            _name(name)
            if not isinstance(values, (list, tuple)):
                raise TypeError(f'column {name!r} must be a list or tuple')
            if self._columns and len(values) != self._height:
                raise ValueError('Piko columns must all have the same length')
            self._height = len(values)
            dtype = 'Null'
            for value in values:
                current = _scalar_type(value)
                if current != 'Null':
                    if dtype != 'Null' and dtype != current:
                        raise ValueError(f'column {name!r} contains mixed types')
                    dtype = current
            self._schema[name] = dtype
            self._columns[name] = list(values)

    def _keys(self, columns):
        if not columns:
            raise ValueError('expected at least one column name')
        for name in columns:
            _name(name)
            if name not in self._schema:
                raise ValueError(
                    f'unknown column {name!r}. Available columns: {list(self._schema)}'
                )

    def _project(self, expressions, columns, schema):
        if not expressions:
            raise ValueError('expected at least one column expression')
        seen = set()
        for expr in expressions:
            if isinstance(expr, str):
                expr = col(expr)
            if not isinstance(expr, Expr):
                raise TypeError('expected a column name or Piko expression')
            name = _output_name(expr)
            if name in seen:
                raise ValueError(f'duplicate output column {name!r}')
            seen.add(name)
            dtype, read = _compile(expr, self._schema)
            columns[name] = [read(self._columns, i) for i in range(self._height)]
            schema[name] = dtype
        return _frame(columns, schema, self._height)

    def select(self, *columns):
        return self._project(columns, {}, {})

    def with_columns(self, *columns):
        return self._project(columns, self._columns.copy(), self._schema.copy())

    def _take(self, rows):
        columns = {
            name: [values[i] for i in rows] for name, values in self._columns.items()
        }
        return _frame(columns, self._schema, len(rows))

    def filter(self, predicate):
        if not isinstance(predicate, Expr):
            raise TypeError(
                'filter expects a Piko expression. Use eq(), gt(), or another expression method.'
            )
        dtype, read = _compile(predicate, self._schema)
        if dtype not in ('Boolean', 'Null'):
            raise TypeError('filter expects a Boolean expression')
        return self._take(
            [i for i in range(self._height) if read(self._columns, i) is True]
        )

    def sort(self, *columns, descending=False):
        self._keys(columns)
        if type(descending) is not bool:
            raise TypeError('descending must be a bool')
        rows = list(range(self._height))
        for name in reversed(columns):
            values = self._columns[name]
            present = [i for i in rows if values[i] is not None]
            missing = [i for i in rows if values[i] is None]
            present.sort(key=lambda i: values[i], reverse=descending)
            rows = present + missing
        return self._take(rows)

    def head(self, n=5):
        if type(n) is not int or n < 0:
            raise ValueError('head expects a non-negative integer')
        return self._take(range(min(n, self._height)))

    def group_by(self, *columns):
        self._keys(columns)
        if len(set(columns)) != len(columns):
            raise ValueError('group_by expects distinct column names')
        return GroupBy(self, columns)

    def schema(self):
        return self._schema.copy()

    def rows(self):
        if self._height > _MAX_ROWS:
            raise ValueError(
                f'Piko results are limited to {_MAX_ROWS} rows. Use head() to request a preview.'
            )
        return [
            {name: values[i] for name, values in self._columns.items()}
            for i in range(self._height)
        ]


class GroupBy:
    """A dataframe grouped by one or more columns in first-seen order."""

    def __init__(self, frame, keys):
        self._frame = frame
        self._keys = keys

    def agg(self, **columns):
        if not columns:
            raise ValueError('expected at least one named aggregation')
        frame = self._frame
        schema = {name: frame._schema[name] for name in self._keys}
        readers = {}
        for name, expr in columns.items():
            _name(name)
            if name in schema:
                raise ValueError(f'duplicate output column {name!r}')
            if not isinstance(expr, Expr):
                raise TypeError('agg expects a Piko expression')
            schema[name], readers[name] = _compile(expr, frame._schema, grouped=True)

        groups = {}
        for i in range(frame._height):
            key = tuple(frame._columns[name][i] for name in self._keys)
            groups.setdefault(key, []).append(i)
        data = {name: [] for name in schema}
        for key, rows in groups.items():
            for name, value in zip(self._keys, key):
                data[name].append(value)
            for name, read in readers.items():
                data[name].append(read(frame._columns, rows))
        return _frame(data, schema, len(groups))
