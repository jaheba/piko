"""Evaluate column expressions and compile typed readers for rows or groups."""

from datetime import date, datetime, timedelta
from itertools import repeat, zip_longest
from math import ceil, copysign, floor, isfinite, isnan, sqrt

# Monty exposes Callable and Iterable through typing.
from typing import Callable, Iterable, cast  # noqa: UP035

from piko._expr import (
    _REDUCTIONS,
    _UNSET,
    Expr,
    _contains_op,
    _quantile_fraction,
)
from piko._interpolate import _linear_step
from piko._schema import (
    _BOUNDS,
    _DIRECT_KEY_TYPES,
    _DTYPES,
    _FLOATS,
    _INTEGERS,
    _NUMBERS,
    _NUMERIC_TYPES,
    Cell,
    Columns,
    Scalar,
    _cell_key,
    _check_int,
    _datetime_key,
    _direct_datetime_order,
    _enumerate_rows,
    _float_type,
    _float_value,
    _is_list,
    _is_struct,
    _ListOrderKey,
    _literal_operand,
    _number,
    _numeric_supertype,
    _order_key,
    _signed_target,
    _signed_values,
    _sum_type,
    _validate_filter_dtype,
)
from piko._values import _cast

_Rows = list[int] | range
_Reader = Callable[[Columns, int | _Rows], Cell]
_NumericReader = Callable[[Columns, int], int | float | None]

# Python operators keep the table portable across Monty versions.
_COMPARISONS = {
    "eq": lambda left, right: left == right,
    "ne": lambda left, right: left != right,
    "lt": lambda left, right: left < right,
    "le": lambda left, right: left <= right,
    "gt": lambda left, right: left > right,
    "ge": lambda left, right: left >= right,
}
_NULL_EQUALITY = {"eq_missing": "eq", "ne_missing": "ne"}
_REVERSED_ORDER = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}
_ARITHMETIC = ("add", "sub", "mul", "div", "floordiv", "mod")

# All-null columns can participate in arithmetic and numeric reductions.
_NUMERIC = (*_NUMBERS, "Null")


def _binary_type(op: str, left: str, right: str, *, eager=False) -> str:
    """Resolve the result dtype or reject incompatible operand dtypes."""
    if op in _ARITHMETIC:
        return _arithmetic_type(op, left, right, coerce_text=eager)
    if op in ("and", "or"):
        if left in ("Boolean", "Null") and right in ("Boolean", "Null"):
            return "Boolean"
    elif op in _COMPARISONS or op in _NULL_EQUALITY:
        numeric = _NUMERIC_TYPES if eager or op in _NULL_EQUALITY else _NUMERIC
        compatible = (
            left == right
            or "Null" in (left, right)
            or (left in numeric and right in numeric)
        )
        # Ordering predicates operate on scalars. Lists support equality.
        if compatible and (
            op in ("eq", "ne")
            or op in _NULL_EQUALITY
            or (left in _DTYPES and right in _DTYPES)
        ):
            return "Boolean"
    raise TypeError(f"cannot apply {op} to {left} and {right}")


def _comparison(
    op: str, left_type: str, right_type: str
) -> Callable[[Cell, Cell], bool]:
    if op in _NULL_EQUALITY:
        ordinary = _NULL_EQUALITY[op]
        compare_values = _comparison(ordinary, left_type, right_type)

        def compare_nullable(left: Cell, right: Cell) -> bool:
            if left is None or right is None:
                both_null = left is None and right is None
                return both_null if ordinary == "eq" else not both_null
            return compare_values(left, right)

        return compare_nullable

    compare = _COMPARISONS[op]
    if left_type == right_type == "Datetime":
        return lambda left, right: compare(
            _datetime_key(cast(datetime, left)),
            _datetime_key(cast(datetime, right)),
        )
    if left_type in _FLOATS or right_type in _FLOATS:

        def compare_numbers(left: float, right: float) -> bool:
            # NaNs tie with each other and sort above every ordinary number.
            left_nan, right_nan = isnan(left), isnan(right)
            if left_nan or right_nan:
                return compare(left_nan, right_nan)
            # Numeric expressions compare in the common float type.
            return compare(float(left), float(right))

        return cast("Callable[[Cell, Cell], bool]", compare_numbers)
    if any(
        _is_list(dtype) or _is_struct(dtype)
        for dtype in (left_type, right_type)
    ):
        # Match NaNs within lists using the same keys as unique().
        return lambda left, right: compare(_cell_key(left), _cell_key(right))
    return compare


def _shift_datetime(value: datetime, delta: timedelta, op: str) -> datetime:
    # Freeze the starting offset so arithmetic advances by elapsed time across
    # DST transitions. Convert the result back to recover its local offset and fold.
    instant = _datetime_key(value)
    if instant.tzinfo is None:
        instant = value
    result = instant + delta if op == "add" else instant - delta
    return result if instant is value else result.astimezone(value.tzinfo)


def _binary(
    op: str, left: Scalar, right: Scalar, dtype: str = "Int64"
) -> Scalar:
    """Apply a validated arithmetic or logical operation to two scalar values."""
    # A decisive Boolean operand takes precedence over null propagation.
    if op == "and" and (left is False or right is False):
        return False
    if op == "or" and (left is True or right is True):
        return True
    if left is None or right is None:
        return None

    # Compilation validates the operand pair before these operators run.
    if op == "add":
        if isinstance(left, datetime) and isinstance(right, timedelta):
            return _shift_datetime(left, right, op)
        if isinstance(right, datetime) and isinstance(left, timedelta):
            return _shift_datetime(right, left, op)
        result = left + right  # type: ignore
    elif op == "sub":
        if isinstance(left, datetime) and isinstance(right, datetime):
            return _datetime_key(left) - _datetime_key(right)
        if isinstance(left, datetime) and isinstance(right, timedelta):
            return _shift_datetime(left, right, op)
        if type(left) is date and isinstance(right, timedelta):
            # Floor the signed offset at midnight, including fractional days.
            days = -right.days - bool(right.seconds or right.microseconds)
            return left + timedelta(days=days)
        result = left - right  # type: ignore
    elif op == "mul":
        result = left * right  # type: ignore
    elif op == "and":
        return left and right
    else:
        return left or right

    if dtype in _FLOATS:
        return _float_value(result, dtype)
    if type(result) is int:
        return _check_int(result, dtype)
    return result


def _arithmetic_type(
    op: str, left: str, right: str, *, coerce_text: bool = False
) -> str:
    """Resolve the output type shared by grouped, row, and eager arithmetic."""
    if "Null" in (left, right):
        dtype = right if left == "Null" else left
        if dtype == "Null":
            return "Float64" if op == "div" else dtype
        if _is_list(dtype):
            inner = _arithmetic_type(op, dtype[5:-1], "Null")
            return f"List({inner})"
        if dtype in _NUMERIC_TYPES or op == "add":
            if op == "div" and dtype in _NUMERIC_TYPES:
                return _float_type(dtype)
            return "UInt32" if dtype == "Boolean" else dtype

    if _is_list(left) and _is_list(right):
        # Lists pair numeric elements within each row.
        numeric = (*_NUMERIC_TYPES, "Null")
        if left[5:-1] in numeric and right[5:-1] in numeric:
            inner = _arithmetic_type(op, left[5:-1], right[5:-1])
            return f"List({inner})"
    if left in _NUMERIC_TYPES and right in _NUMERIC_TYPES:
        if op not in ("add", "div") and left == right == "Boolean":
            raise TypeError(f"cannot apply {op} to two Boolean columns")
        common = _numeric_supertype(left, right)
        if op == "div":
            return _float_type(common)
        return "UInt32" if common == "Boolean" else common
    if (
        op == "add"
        and "String" in (left, right)
        and (
            left == right
            or (
                coerce_text
                and any(dtype in _NUMERIC_TYPES for dtype in (left, right))
            )
        )
    ):
        return "String"
    if (
        op == "sub"
        and left == right
        and left in ("Date", "Datetime", "Duration")
    ):
        return "Duration"
    if (
        op in ("add", "sub")
        and left in ("Date", "Datetime", "Duration")
        and right == "Duration"
    ):
        return left
    if op == "add" and left == "Duration" and right in ("Date", "Datetime"):
        return right
    raise TypeError(f"cannot apply {op} to {left} and {right}")


def _float_quotient(left, right):
    if right != 0:
        return left / right
    if left == 0 or isnan(left):
        return float("nan")
    return copysign(float("inf"), copysign(1.0, left) * copysign(1.0, right))


def _reciprocal(op, dtype, divisor):
    # Polars multiplies by a rounded reciprocal when broadcasting a divisor.
    # This can change the integer part of the quotient near a boundary.
    if (
        op in ("div", "floordiv", "mod")
        and dtype in _FLOATS
        and divisor is not None
    ):
        divisor = _float_value(divisor, dtype)
        return _float_value(_float_quotient(1.0, divisor), dtype)
    return None


def _eager_arithmetic(
    op: str, left: Cell, right: Cell, dtype: str, reciprocal=None
) -> Cell:
    if left is None or right is None:
        return None
    if isinstance(left, tuple) and isinstance(right, tuple):
        if len(left) != len(right):
            operation = "addition" if op == "add" else op
            raise ValueError(f"list lengths differ in {operation}")
        return tuple(
            _eager_arithmetic(op, a, b, dtype[5:-1])
            for a, b in zip(left, right)
        )
    if dtype == "String":
        return _cast(left, dtype) + _cast(right, dtype)

    if dtype in ("Float16", "Float32"):
        # Round scalar operands before the operation as well as the result.
        left, right = _float_value(left, dtype), _float_value(right, dtype)
    if op in ("div", "floordiv", "mod"):
        if dtype in _FLOATS:
            quotient = (
                _float_quotient(float(left), float(right))
                if reciprocal is None
                else left * reciprocal
            )
            quotient = _float_value(quotient, dtype)
            if op == "div":
                return quotient

            # Keep IEEE signed zero and nonfinite results, which math.floor
            # cannot represent. Round the product before subtracting it.
            if quotient != 0 and isfinite(quotient):
                quotient = float(floor(quotient))
            if op == "floordiv":
                return quotient
            product = _float_value(quotient * right, dtype)
            return _float_value(left - product, dtype)
        if right == 0:
            return None
        result = left // right if op == "floordiv" else left % right
        return _check_int(result, dtype)
    return _binary(op, cast("Scalar", left), cast("Scalar", right), dtype)


def _signed_reader(read, target):
    # Polars nulls an unrepresentable operand during implicit conversion.
    # Overflow of the arithmetic result itself is still checked separately.
    limit = _BOUNDS[target][1]

    def read_signed(columns, row):
        value = read(columns, row)
        return None if value is not None and value > limit else value

    return read_signed


def _eager_column(op, left, left_type, right, right_type, *, scalar=None):
    if op != "div" and "UInt128" in (left_type, right_type):
        # Eager Series division converts directly to floats.
        if _signed_target(left_type, right_type):
            left = _signed_values(left, "Int128")
        elif _signed_target(right_type, left_type):
            right = _signed_values(right, "Int128")

    dtype = _binary_type(op, left_type, right_type, eager=True)
    if op in _NULL_EQUALITY:
        compare = _comparison(op, left_type, right_type)
        return dtype, [compare(a, b) for a, b in zip(left, right)]
    if op in _COMPARISONS:
        compare = _comparison(op, left_type, right_type)
        return "Boolean", [
            None if a is None or b is None else compare(a, b)
            for a, b in zip(left, right)
        ]
    if op in ("and", "or"):
        return dtype, [_binary(op, a, b) for a, b in zip(left, right)]
    return dtype, _arithmetic_column(
        op, left, right, dtype, _reciprocal(op, dtype, scalar)
    )


def _reduce(
    op: str,
    read: _NumericReader,
    columns: Columns,
    rows: _Rows,
    dtype: str,
) -> int | float | None:
    """Reduce the non-null values read from the rows in a group."""
    # Keep integer totals exact until the final division for a mean.
    total = 0.0 if dtype in _FLOATS else 0
    count = 0
    for row in rows:
        value = read(columns, row)
        if value is not None:
            total += value
            count += 1
    if op == "mean":
        return (
            _float_value(total / count, _float_type(dtype)) if count else None
        )
    return _number(total, _sum_type(dtype))


def _reduction_type(op, dtype):
    if op == "count":
        return "UInt32"
    return _float_type(dtype) if op == "mean" else _sum_type(dtype)


def _column_reduction(op, name, dtype, *, partial=False):
    """Compile a whole-group reader or resume it from a previous batch."""
    if op == "len":
        return lambda columns, rows, total=0: total + len(rows)

    if op == "count":

        def count_values(columns, rows, total=0):
            values = columns[name]
            for row in rows:
                if values[row] is not None:
                    total += 1
            return total

        return count_values

    initial = 0.0 if dtype in _FLOATS else 0
    if op == "sum":

        def sum_values(columns, rows, total=initial):
            values = columns[name]
            for row in rows:
                value = values[row]
                if value is not None:
                    total += value
            # Later batches can bring a running sum back into range.
            return total if partial else _number(total, _sum_type(dtype))

        return sum_values

    def mean_values(columns, rows, state=(initial, 0)):
        total, count = state
        values = columns[name]
        for row in rows:
            value = values[row]
            if value is not None:
                total += value
                count += 1
        if partial:
            return total, count
        return (
            _float_value(total / count, _float_type(dtype)) if count else None
        )

    return mean_values


def _batch_reduction(expr, name, schema):
    """Continue a direct column reduction on the next nonempty group."""
    op = expr._op
    if op in ("sum", "mean", "count", "len"):
        return _column_reduction(op, name, schema.get(name), partial=True)

    dtype, read = _compile(expr._args[0], schema)
    if op in ("min", "max"):
        if dtype in _INTEGERS:
            return _int_column_extremum(op, name)
        return lambda columns, rows, best=None: _extremum(
            op, read, columns, rows, best
        )

    ignore_nulls = expr._args[1]

    def endpoint(columns, rows, previous=_UNSET):
        # A previous null is a real first value unless ignore_nulls is set.
        if (
            op == "first"
            and previous is not _UNSET
            and (previous is not None or not ignore_nulls)
        ):
            return previous
        value = _endpoint(op, read, columns, rows, ignore_nulls)
        if ignore_nulls and value is None and previous is not _UNSET:
            return previous
        return value

    return endpoint


def _int_column_extremum(op: str, name: str) -> _Reader:
    extremum = min if op == "min" else max

    def read_extremum(
        columns: Columns, rows: int | _Rows, previous: int | None = None
    ) -> int | None:
        values = cast("list[int | None]", columns[name])
        current = extremum(
            (
                value
                for row in cast("_Rows", rows)
                if (value := values[row]) is not None
            ),
            default=previous,
        )
        if previous is None:
            return current
        return extremum(previous, current)

    return read_extremum


def _reduce_boolean(
    read: _Reader,
    columns: Columns,
    rows: _Rows,
    identity: bool,
    ignore_nulls: bool,
) -> bool | None:
    has_nulls = False
    result = identity
    for row in rows:
        # A decisive value must not suppress errors in later computed operands.
        value = read(columns, row)
        if value is None:
            has_nulls = True
        elif bool(value) != identity:
            result = not identity
    if not ignore_nulls and has_nulls and result == identity:
        return None
    return result


def _variance(
    read: _NumericReader, columns: Columns, rows: _Rows, ddof: int
) -> float | None:
    """Accumulate the variance in one pass using Welford's algorithm."""
    count = 0
    origin: int | float = 0
    mean = sum_squares = 0.0
    nonfinite = False
    for row in rows:
        value = read(columns, row)
        if value is None:
            continue
        count += 1
        if not isfinite(value):
            nonfinite = True
        if nonfinite:
            continue

        # Subtract integer offsets before floating-point arithmetic rounds them.
        if count == 1:
            origin = value
        centered = value - origin
        delta = centered - mean
        mean += delta / count
        sum_squares += delta * (centered - mean)

    if count <= ddof:
        return None
    if nonfinite:
        return float("nan")
    if not isfinite(sum_squares):
        # Keep accumulator overflow distinct from non-finite inputs.
        return float("inf")
    return sum_squares / (count - ddof)


def _extremum(
    op: str, read: _Reader, columns: Columns, rows: _Rows, best: Cell = None
) -> Cell:
    best_key: Scalar | _ListOrderKey = None
    if best is not None and not (isinstance(best, float) and isnan(best)):
        best_key = _order_key(best)[1]
    for row in rows:
        value = read(columns, row)
        if value is None:
            continue
        if isinstance(value, float) and isnan(value):
            # A scalar NaN is a fallback when all non-null values are NaN.
            if best is None:
                best = value
            continue
        key = _order_key(value)[1]
        # The input expression has one type, so the non-null keys are comparable.
        if best_key is None or (
            key < best_key if op == "min" else key > best_key  # ty: ignore[unsupported-operator]
        ):
            best, best_key = value, key
    return best


def _endpoint(
    op: str, read: _Reader, columns: Columns, rows: _Rows, ignore_nulls: bool
) -> Cell:
    ordered = rows if op == "first" else reversed(rows)
    for row in ordered:
        value = read(columns, row)
        if value is not None or not ignore_nulls:
            return value
    return None


def _quantile_at(
    values: list[int | float], quantile: float | None, interpolation: str
) -> float | None:
    if not values or quantile is None:
        return None
    if interpolation == "equiprobable":
        # Equiprobable uses the inverse empirical distribution, including at ties.
        return float(values[max(0, ceil(len(values) * quantile) - 1)])

    rank = (len(values) - 1) * quantile
    lower = int(rank)
    upper = ceil(rank)
    weight = rank - lower
    if interpolation == "nearest":
        return float(values[upper if weight >= 0.5 else lower])
    if interpolation == "lower":
        return float(values[lower])
    if interpolation == "higher":
        return float(values[upper])

    low, high = values[lower], values[upper]
    if lower == upper or low == high:
        return float(low)
    if interpolation == "linear" and not (isfinite(low) and isfinite(high)):
        # Preserve the IEEE result of linear interpolation with infinite endpoints.
        return low + weight * (high - low)
    if interpolation == "midpoint" or weight == 0.5:
        total = low + high
        if isfinite(total):
            return total / 2
        # Large same-sign endpoints can overflow before division.
        return low / 2 + high / 2

    return _linear_step(low, high, weight)


def _sorted_window_values(values):
    from bisect import bisect_left, bisect_right

    ordered = []
    start = stop = 0

    def read(_columns, rows):
        nonlocal start, stop
        if not rows:
            return []
        first, end = rows[0], rows[-1] + 1
        if first < start or end < stop or first >= stop:
            ordered[:] = sorted(v for v in values[first:end] if v is not None)
        else:
            for i in range(start, first):
                value = values[i]
                if value is not None:
                    ordered.pop(bisect_left(ordered, value))
            for i in range(stop, end):
                value = values[i]
                if value is not None:
                    ordered.insert(bisect_right(ordered, value), value)
        start, stop = first, end
        return ordered

    return read


def _compile_quantile(
    expr: Expr, schema: dict[str, str], window_columns: Columns | None = None
) -> tuple[str, _Reader]:
    operand = cast(Expr, expr._args[0])
    dtype, read = _compile(operand, schema)
    if dtype not in _NUMERIC and dtype != "Boolean":
        raise TypeError(
            f"{expr._op}() requires a numeric or Boolean expression"
        )
    result_type = "Null" if dtype == "Null" else _float_type(dtype)
    scalar = not _contains_op(operand, ("col",))

    read_number = cast("_NumericReader", read)

    def sorted_values(
        columns: Columns, rows: int | _Rows
    ) -> list[int | float]:
        values: list[int | float] = []
        nans: list[float] = []
        for row in range(1) if scalar else cast("_Rows", rows):
            value = read_number(columns, row)
            if value is not None:
                # Sort numbers directly and retain NaNs in their input order at the end.
                if isinstance(value, float) and isnan(value):
                    nans.append(value)
                else:
                    values.append(value)
        values.sort()
        values.extend(nans)
        return values

    if window_columns is not None and operand._op == "col":
        source = window_columns[cast(str, operand._args[0])]
        # Bisect needs an ordering. The general reader puts NaNs last.
        if dtype not in _FLOATS or not any(
            v is not None and isnan(v) for v in source
        ):
            sorted_values = _sorted_window_values(source)

    def quantile_at(values, q, interpolation):
        result = _quantile_at(values, q, interpolation)
        return None if result is None else _float_value(result, result_type)

    if expr._op == "median":
        return result_type, lambda columns, rows: quantile_at(
            sorted_values(columns, rows), 0.5, "linear"
        )

    fraction = cast(Expr, expr._args[1])
    interpolation = cast(str, expr._args[2])
    if fraction._op == "quantile_list":
        fractions = cast("tuple[float | None, ...]", fraction._args)

        def read_quantiles(columns: Columns, rows: int | _Rows) -> Cell:
            values = sorted_values(columns, rows)
            return tuple(
                quantile_at(values, q, interpolation) for q in fractions
            )

        return f"List({result_type})", read_quantiles

    fraction_type, read_fraction = _compile(fraction, schema, grouped=True)
    if fraction_type not in _NUMERIC:
        raise TypeError("quantile requires a numeric fraction expression")

    def read_quantile(columns: Columns, rows: int | _Rows) -> float | None:
        quantile = _quantile_fraction(read_fraction(columns, rows))
        if quantile is None:
            return None
        return quantile_at(
            sorted_values(columns, rows), quantile, interpolation
        )

    return result_type, read_quantile


def _compile_literal(expr, other=None):
    if len(expr._args) == 1:
        dtype, value = _literal_operand(expr._args[0], other)
    else:
        value, dtype = expr._args
    return dtype, lambda columns, row: value


def _compile(
    expr: Expr, schema: dict[str, str], grouped: bool = False
) -> tuple[str, _Reader]:
    """Return the inferred dtype and a callable for a schema-checked expression.

    The callable takes the column data and either a row index or the indices of
    the rows being reduced. Whole-frame reductions use the same readers.
    """
    op = expr._op
    args = expr._args
    if op == "col":
        name = cast(str, args[0])
        if name not in schema:
            raise ValueError(
                f"unknown column {name!r}. Available columns: {list(schema)}"
            )
        if grouped:
            raise ValueError(f"column {name!r} must be inside a reduction")

        def read_column(columns: Columns, row: int) -> Cell:
            return columns[name][row]

        # A column reference can only be evaluated in row mode.
        return schema[name], cast("_Reader", read_column)
    if op == "lit":
        return _compile_literal(expr)
    if op == "alias":
        return _compile(cast(Expr, args[0]), schema, grouped)
    if op in _REDUCTIONS:
        if not grouped:
            raise ValueError(f"{op}() requires select() or group_by().agg()")
        if op == "len":
            return "UInt32", _column_reduction(op, None, None)
        if op in ("median", "quantile"):
            return _compile_quantile(expr, schema)
        operand = cast(Expr, args[0])
        dtype, read = _compile(operand, schema)
        if operand._op == "col":
            name = cast(str, operand._args[0])
            if dtype in _INTEGERS and op in ("min", "max"):
                return dtype, _int_column_extremum(op, name)
            if op == "count" or (
                op in ("sum", "mean")
                and (dtype in _NUMERIC or dtype == "Boolean")
            ):
                result_type = _reduction_type(op, dtype)
                return result_type, _column_reduction(op, name, dtype)
        scalar = not _contains_op(operand, ("col",))

        def operand_rows(rows: int | _Rows) -> _Rows:
            # A row-independent operand contributes one value, even on an empty frame.
            return range(1) if scalar else cast("_Rows", rows)

        if op == "count":
            return "UInt32", lambda columns, rows: sum(
                read(columns, row) is not None for row in operand_rows(rows)
            )
        if op in ("all", "any"):
            if dtype not in _NUMERIC and dtype != "Boolean":
                raise TypeError(
                    f"{op}() requires a Boolean or numeric expression"
                )
            ignore_nulls = cast(bool, args[1])
            identity = op == "all"

            def read_boolean(
                columns: Columns, rows: int | _Rows
            ) -> bool | None:
                return _reduce_boolean(
                    read, columns, operand_rows(rows), identity, ignore_nulls
                )

            return "Boolean", read_boolean
        if op == "n_unique":
            if operand._op == "col" and dtype in _DIRECT_KEY_TYPES:
                name = cast(str, operand._args[0])

                def count_column(columns, rows):
                    values = columns[name]
                    return len({values[i] for i in rows})

                return "UInt32", count_column

            def count_distinct(columns: Columns, rows: int | _Rows) -> int:
                indices = operand_rows(rows)
                return len({_cell_key(read(columns, row)) for row in indices})

            return "UInt32", count_distinct
        if op in ("min", "max"):
            return dtype, lambda columns, rows: _extremum(
                op, read, columns, operand_rows(rows)
            )
        if op in ("first", "last"):
            ignore_nulls = cast(bool, args[1])
            return dtype, lambda columns, rows: _endpoint(
                op, read, columns, operand_rows(rows), ignore_nulls
            )
        if op in ("std", "var"):
            if dtype not in _NUMERIC and dtype != "Boolean":
                raise TypeError(
                    f"{op}() requires a numeric or Boolean expression"
                )
            ddof = cast(int, args[1])
            read_number = cast("_NumericReader", read)

            def read_variance(
                columns: Columns, rows: int | _Rows
            ) -> float | None:
                variance = _variance(
                    read_number, columns, operand_rows(rows), ddof
                )
                if op == "std" and variance is not None:
                    variance = sqrt(variance)
                return (
                    None
                    if variance is None
                    else _float_value(variance, _float_type(dtype))
                )

            output = "Null" if dtype == "Null" else _float_type(dtype)
            return output, read_variance
        if dtype not in _NUMERIC and dtype != "Boolean":
            raise TypeError(f"{op}() requires a numeric expression")
        result_type = _reduction_type(op, dtype)
        read_number = cast("_NumericReader", read)

        def read_group(columns: Columns, rows: int | _Rows) -> Scalar:
            return _reduce(op, read_number, columns, operand_rows(rows), dtype)

        return result_type, read_group
    if op == "not":
        dtype, read = _compile(cast(Expr, args[0]), schema, grouped)
        if dtype not in ("Boolean", "Null"):
            raise TypeError(f"cannot invert {dtype}")
        return "Boolean", lambda columns, row: _invert(
            cast("Scalar", read(columns, row))
        )
    if op == "is_null":
        _, read = _compile(cast(Expr, args[0]), schema, grouped)
        return "Boolean", lambda columns, row: read(columns, row) is None

    # Resolve the column first so an untyped scalar can adopt its width.
    a, b = cast("tuple[Expr, Expr]", args)
    if a._op == "lit" and b._op != "lit":
        right_type, right = _compile(b, schema, grouped)
        left_type, left = _compile_literal(a, right_type)
    else:
        left_type, left = _compile(a, schema, grouped)
        if b._op == "lit" and a._op != "lit":
            right_type, right = _compile_literal(b, left_type)
        else:
            right_type, right = _compile(b, schema, grouped)

    if left_type in ("UInt64", "UInt128") or right_type in (
        "UInt64",
        "UInt128",
    ):
        # Only arithmetic narrows UInt64 for an untyped negative literal.
        # Comparisons preserve its full range by promoting to Int128.
        target = _signed_target(
            left_type,
            right_type,
            literal=op in _ARITHMETIC and b._op == "lit" and len(b._args) == 1,
        )
        if target:
            left_type, left = target, _signed_reader(left, target)
        target = _signed_target(
            right_type,
            left_type,
            literal=op in _ARITHMETIC and a._op == "lit" and len(a._args) == 1,
        )
        if target:
            right_type, right = target, _signed_reader(right, target)

    dtype = _binary_type(op, left_type, right_type)
    if op in _COMPARISONS or op in _NULL_EQUALITY:
        comparison = _comparison(op, left_type, right_type)
        propagate_null = op not in _NULL_EQUALITY

        def compare(columns: Columns, row: int | _Rows) -> bool | None:
            # Evaluate both operands so nulls do not suppress operand errors.
            left_value = left(columns, row)
            right_value = right(columns, row)
            if propagate_null and (left_value is None or right_value is None):
                return None
            return comparison(left_value, right_value)

        return dtype, compare

    if op in ("div", "floordiv", "mod") or (
        op in _ARITHMETIC
        and (dtype in ("String", "Float16", "Float32") or _is_list(dtype))
    ):
        reciprocal = None
        if not grouped and b._op == "lit" and a._op != "lit":
            reciprocal = _reciprocal(op, dtype, b._args[0])
        return dtype, lambda columns, row: _eager_arithmetic(
            op, left(columns, row), right(columns, row), dtype, reciprocal
        )

    return dtype, lambda columns, row: _binary(
        op,
        cast("Scalar", left(columns, row)),
        cast("Scalar", right(columns, row)),
        dtype,
    )


def _invert(value: Scalar) -> bool | None:
    """Negate a Boolean scalar while preserving null."""
    return None if value is None else not value


def _filter_int_column(
    op: str, values: list[int | None], target: int
) -> list[int]:
    # Integer comparisons can run inline without dispatching a reader per value.
    rows = _enumerate_rows(values, len(values))
    if op == "eq":
        return [i for i, value in rows if value == target]
    if op == "ne":
        return [
            i for i, value in rows if value is not None and value != target
        ]
    if op == "lt":
        return [i for i, value in rows if value is not None and value < target]
    if op == "le":
        return [
            i for i, value in rows if value is not None and value <= target
        ]
    if op == "gt":
        return [i for i, value in rows if value is not None and value > target]
    return [i for i, value in rows if value is not None and value >= target]


def _needs_signed_reader(left, right, schema):
    # Use the compiled readers when an implicit conversion can insert nulls.
    for expr, other in ((left, right), (right, left)):
        if expr._op == "col":
            dtype = schema[expr._args[0]]
            if dtype == "UInt128" or (
                dtype == "UInt64"
                and other._op == "lit"
                and len(other._args) == 1
                and type(other._args[0]) is int
                and other._args[0] < 0
            ):
                return True
        elif expr._op == "lit":
            value = expr._args[0]
            if type(value) is int and value > _BOUNDS["Int128"][1]:
                return True
    return False


def _filter_indices(
    predicate: Expr, columns: Columns, schema: dict[str, str], height: int
) -> list[int]:
    """Return the indices of rows whose predicate evaluates to true."""
    while predicate._op == "alias":
        predicate = cast(Expr, predicate._args[0])
    dtype, read = _compile(predicate, schema)
    _validate_filter_dtype(dtype)

    if predicate._op in _COMPARISONS:
        left, right = cast("tuple[Expr, Expr]", predicate._args)
        if _needs_signed_reader(left, right, schema):
            return [i for i in range(height) if read(columns, i) is True]
        if left._op == right._op == "col":
            a, b = left._args[0], right._args[0]
            compare = _comparison(predicate._op, schema[a], schema[b])
            left_values, right_values = columns[a], columns[b]
            return [
                i
                for i in range(height)
                if (x := left_values[i]) is not None
                and (y := right_values[i]) is not None
                and compare(x, y)
            ]
        literal_first = left._op == "lit"
        column, literal = (right, left) if literal_first else (left, right)
        if column._op == "col" and literal._op == "lit":
            # Compilation validates both operands before the direct scan.
            target = cast("Scalar", literal._args[0])
            if target is None:
                return []
            name = cast(str, column._args[0])
            values = columns[name]
            op = predicate._op
            if literal._args[1:]:
                target_type = literal._args[1]
            else:
                target_type, target = _literal_operand(target, schema[name])
            if schema[name] in _INTEGERS and target_type in _INTEGERS:
                if literal_first:
                    op = _REVERSED_ORDER.get(op, op)
                return _filter_int_column(
                    op, cast("list[int | None]", values), cast(int, target)
                )
            comparison = _comparison(op, schema[name], target_type)
            rows = _enumerate_rows(values, height)
            if literal_first:
                return [
                    i
                    for i, value in rows
                    if value is not None and comparison(target, value)
                ]
            return [
                i
                for i, value in rows
                if value is not None and comparison(value, target)
            ]

    return [i for i in range(height) if read(columns, i) is True]


def _column_operand(
    expr: Expr, columns: Columns, height: int
) -> Iterable[Cell]:
    # Compilation has already validated each column reference and literal.
    if expr._op == "col":
        name = cast(str, expr._args[0])
        return columns[name]
    return repeat(cast("Cell", expr._args[0]), height)


def _arithmetic_column(
    op: str,
    left: Iterable[Cell],
    right: Iterable[Cell],
    dtype: str,
    reciprocal=None,
) -> list[Cell]:
    # Monty materializes zip. Unequal frame heights already require null padding.
    pairs = zip_longest(left, right)
    if (
        dtype in ("String", "Null", "Float16", "Float32")
        or _is_list(dtype)
        or op in ("floordiv", "mod")
    ):
        return [
            _eager_arithmetic(op, a, b, dtype, reciprocal) for a, b in pairs
        ]

    if dtype == "Datetime" or (op == "sub" and dtype in ("Date", "Duration")):
        # Column projections and grouped reads share the temporal arithmetic rules.
        return [_binary(op, a, b) for a, b in pairs]

    values: list[Cell]
    if op == "add":
        values = [
            a + b if a is not None and b is not None else None
            for a, b in pairs
        ]
    elif op == "sub":
        values = [
            a - b if a is not None and b is not None else None
            for a, b in pairs
        ]
    elif op == "mul":
        values = [
            a * b if a is not None and b is not None else None
            for a, b in pairs
        ]
    elif reciprocal is not None:
        return [None if a is None else a * reciprocal for a, _ in pairs]
    else:
        return [
            None
            if a is None or b is None
            else float(a) / float(b)
            if b
            else _float_quotient(a, b)
            for a, b in pairs
        ]

    if dtype in _INTEGERS:
        # With no nested operands, check overflow without a function call per row.
        lower, upper = _BOUNDS[dtype]
        for value in cast("list[int | None]", values):
            if value is not None and not lower <= value <= upper:
                _check_int(value, dtype)
    return values


def _compile_column(expr: Expr, schema: dict[str, str]):
    """Compile a row expression that can run against multiple column batches."""
    dtype, read = _compile(expr, schema)
    op = expr._op
    if op == "lit":
        return dtype, lambda columns, height: [expr._args[0]] * height
    if op in _ARITHMETIC:
        left, right = cast("tuple[Expr, Expr]", expr._args)
        if (
            left._op in ("col", "lit")
            and right._op in ("col", "lit")
            and not _needs_signed_reader(left, right, schema)
        ):
            reciprocal = None
            if right._op == "lit" and left._op == "col":
                reciprocal = _reciprocal(op, dtype, right._args[0])

            def project(columns, height):
                return _arithmetic_column(
                    op,
                    _column_operand(left, columns, height),
                    _column_operand(right, columns, height),
                    dtype,
                    reciprocal,
                )

            return dtype, project

    # Nested expressions still evaluate in row order, including their errors.
    return dtype, lambda columns, height: [
        read(columns, row) for row in range(height)
    ]


def _evaluate_column(
    expr: Expr, columns: Columns, schema: dict[str, str], height: int
) -> tuple[str, list[Cell]]:
    dtype, project = _compile_column(expr, schema)
    return dtype, project(columns, height)


def _compile_group(
    expr: Expr, schema: dict[str, str], window_columns: Columns | None = None
) -> tuple[str, _Reader]:
    """Compile a scalar reduction or collect a row expression's values per group."""
    if window_columns is not None:
        while expr._op == "alias":
            expr = expr._args[0]
        op = expr._op
        if op in ("median", "quantile"):
            return _compile_quantile(expr, schema, window_columns)
        if op in ("min", "max") and expr._args[0]._op == "col":
            from piko._order import _window_extremum_reader

            name = expr._args[0]._args[0]
            dtype = schema.get(name)
            if dtype in _DTYPES and (
                dtype != "Datetime"
                or _direct_datetime_order((window_columns[name],))
            ):
                return dtype, _window_extremum_reader(
                    window_columns[name], op == "min"
                )
        if op in ("sum", "count", "mean") and expr._args[0]._op == "col":
            name = expr._args[0]._args[0]
            dtype = schema.get(name)
            if dtype is not None and (
                op == "count" or dtype in (*_INTEGERS, "Boolean")
            ):
                # Differences between prefix totals stay exact for integer inputs.
                prefix = [0]
                present = [0]
                total = count = 0
                for value in window_columns[name]:
                    if value is not None:
                        total += 1 if op == "count" else value
                        count += 1
                    prefix.append(total)
                    if op == "mean":
                        present.append(count)

                def read_window(_columns, rows):
                    if not rows:
                        return None if op == "mean" else 0
                    # Monty 1.7 provides indexing but lacks range.start/stop.
                    start, stop = rows[0], rows[-1] + 1
                    value = prefix[stop] - prefix[start]
                    if op == "mean":
                        n = present[stop] - present[start]
                        return value / n if n else None
                    return _check_int(value, output)

                output = _reduction_type(op, dtype)
                return output, read_window

    if _contains_op(expr, _REDUCTIONS) or not _contains_op(expr, ("col",)):
        return _compile(expr, schema, grouped=True)

    dtype, read = _compile(expr, schema)

    def collect(columns: Columns, rows: _Rows) -> Cell:
        return tuple(read(columns, row) for row in rows)

    return f"List({dtype})", cast("_Reader", collect)


def _extra_reduce(op, dtype, values, by=None):
    if op in ("expr_len", "is_empty", "has_nulls", "null_count"):
        if op == "expr_len":
            return "UInt32", len(values)
        if op == "null_count":
            return "UInt32", values.count(None)
        return "Boolean", (not values if op == "is_empty" else None in values)
    if op == "implode":
        return f"List({dtype})", tuple(values)
    if op == "approx_n_unique":
        # Exact counting is economical for the small tables Piko targets.
        return "UInt32", len({_cell_key(v) for v in values})
    if op in ("arg_min", "arg_max", "min_by", "max_by"):
        keys = values if by is None else by
        indices = [i for i, v in enumerate(keys) if v is not None]
        if indices:
            numbers = [
                i
                for i in indices
                if not isinstance(keys[i], float) or not isnan(keys[i])
            ]
            indices = numbers or indices
        choose = min if op in ("arg_min", "min_by") else max
        index = (
            choose(indices, key=lambda i: _order_key(keys[i]))
            if indices
            else None
        )
        if by is None:
            return "UInt32", index
        return dtype, values[index] if index is not None else None
    present = [v for v in values if v is not None]
    if op in ("nan_min", "nan_max"):
        for value in present:
            if isinstance(value, float) and isnan(value):
                return dtype, value
        choose = min if op == "nan_min" else max
        return dtype, choose(present, key=_order_key) if present else None
    if op == "product":
        if dtype not in ("Null", *_NUMERIC_TYPES):
            raise TypeError("product requires numeric values")
        if dtype in ("Float16", "Float32"):
            # Polars accumulates products at the input precision.
            result = 1.0
            for value in present:
                result = _float_value(result * value, dtype)
            return dtype, result
        result = 1.0 if dtype in _FLOATS else 1
        for value in present:
            result *= value
        output = (
            dtype
            if dtype in (*_FLOATS, "UInt64", "Int128", "UInt128")
            else "Int64"
        )
        return output, _number(result, output)
    if dtype not in ("Null", "Boolean", *_INTEGERS):
        raise TypeError(f"{op} requires Boolean or integer values")
    if not present:
        return dtype, None
    result = present[0]
    for value in present[1:]:
        if op == "bitwise_and":
            result &= value
        elif op == "bitwise_or":
            result |= value
        else:
            result ^= value
    return dtype, result
