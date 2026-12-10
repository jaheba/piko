"""Typed element-wise cleaning, string, temporal, and list operations."""

import re
from datetime import date, datetime
from math import isnan

from piko._schema import (
    _DTYPES,
    _LIST_DTYPES,
    _cell_key,
    _check_int,
    _common,
    _promote_cell,
    _scalar_type,
)


def _cast(value, dtype):
    if value is None:
        return None
    if dtype == "String":
        return str(value).lower() if isinstance(value, bool) else str(value)
    if dtype == "Int64":
        return _check_int(int(value))
    if dtype == "Float64":
        return float(value)
    if dtype == "Boolean":
        if isinstance(value, str):
            raise ValueError("cannot cast String to Boolean")
        return bool(value)
    if dtype == "Date":
        if isinstance(value, datetime):
            return value.date()
        return value if isinstance(value, date) else date.fromisoformat(value)
    if dtype == "Datetime":
        return (
            value
            if isinstance(value, datetime)
            else datetime.fromisoformat(str(value))
        )
    if dtype in _LIST_DTYPES and isinstance(value, tuple):
        return tuple(_cast(v, dtype[5:-1]) for v in value)
    if _scalar_type(value) == dtype:
        return value
    raise ValueError(f"cannot cast value to {dtype}")


def _elementwise(expr, operands, arrays):
    op, args = expr._op, expr._args
    types = [dtype for dtype, _, _ in operands]
    dtype = types[0]
    values = arrays[0]
    if op in ("when", "coalesce", "fill_nan"):
        if op == "when" and dtype not in ("Boolean", "Null"):
            raise TypeError("when requires a Boolean predicate")
        if op == "fill_nan" and dtype not in ("Float64", "Int64", "Null"):
            raise TypeError("fill_nan requires a numeric expression")
        output = _common(types[1:] if op == "when" else types)
        result = []
        for row in zip(*arrays):
            if op == "when":
                value = row[1] if row[0] is True else row[2]
            elif op == "fill_nan":
                value = (
                    row[1]
                    if isinstance(row[0], float) and isnan(row[0])
                    else row[0]
                )
            else:
                value = None
                for candidate in row:
                    if candidate is not None:
                        value = candidate
                        break
            result.append(_promote_cell(value, output))
        return output, result
    if op == "cast":
        target, strict = args[1:]
        if target not in _DTYPES and target not in _LIST_DTYPES:
            raise ValueError(f"unknown dtype {target!r}")
        result = []
        for value in values:
            try:
                result.append(_cast(value, target))
            except TypeError, ValueError, OverflowError:
                if strict:
                    raise
                result.append(None)
        return target, result
    if op == "is_in":
        keys = {_cell_key(v) for v in args[1]}
        return "Boolean", [
            None if v is None and not args[2] else _cell_key(v) in keys
            for v in values
        ]
    if op in ("is_nan", "round", "abs", "clip"):
        if dtype not in ("Null", "Int64", "Float64"):
            raise TypeError(f"{op} requires numeric values")
        if op == "is_nan":
            return "Boolean", [None if v is None else isnan(v) for v in values]
        if op == "clip":
            result = []
            for v, lo, hi in zip(*arrays):
                if v is not None:
                    if lo is not None and v < lo:
                        v = lo
                    if hi is not None and v > hi:
                        v = hi
                result.append(_cast(v, dtype))
            return dtype, result
        if op == "round":
            return dtype, [
                None if v is None else round(v, args[1]) for v in values
            ]
        return dtype, [
            None if v is None else _cast(abs(v), dtype) for v in values
        ]
    return _namespace(op, args[1:], dtype, values)


def _namespace(op, args, dtype, values):
    if op.startswith("str_"):
        if dtype not in ("String", "Null"):
            raise TypeError(f"{op} requires String values")
        output = {
            "str_len_chars": "Int64",
            "str_contains": "Boolean",
            "str_starts_with": "Boolean",
            "str_ends_with": "Boolean",
            "str_split": "List(String)",
            "str_to_date": "Date",
            "str_to_datetime": "Datetime",
        }.get(op, "String")
    elif op.startswith("dt_"):
        if dtype not in ("Date", "Datetime", "Null"):
            raise TypeError(f"{op} requires temporal values")
        if dtype == "Date" and op in ("dt_hour", "dt_minute", "dt_second"):
            raise TypeError(f"{op} requires Datetime values")
        output = "Date" if op == "dt_date" else "Int64"
    else:
        if dtype not in _LIST_DTYPES:
            raise TypeError(f"{op} requires list values")
        output = (
            "Boolean"
            if op == "list_contains"
            else "Int64"
            if op == "list_len"
            else dtype[5:-1]
        )
    if op == "list_sum":
        if output not in ("Int64", "Float64", "Null", "Boolean"):
            raise TypeError("list.sum requires numeric or Boolean elements")
        if output == "Boolean":
            output = "Int64"
    result = []
    for value in values:
        if value is None:
            result.append(None)
            continue
        if op == "str_to_lowercase":
            item = value.lower()
        elif op == "str_to_uppercase":
            item = value.upper()
        elif op == "str_strip_chars":
            item = value.strip(args[0])
        elif op == "str_contains":
            item = (
                args[0] in value
                if args[1]
                else re.search(args[0], value) is not None
            )
        elif op == "str_starts_with":
            item = value.startswith(args[0])
        elif op == "str_ends_with":
            item = value.endswith(args[0])
        elif op == "str_len_chars":
            item = len(value)
        elif op == "str_replace_all":
            item = (
                value.replace(args[0], args[1])
                if args[2]
                else re.sub(args[0], args[1], value)
            )
        elif op == "str_split":
            item = tuple(value.split(args[0])) if args[0] else tuple(value)
        elif op in ("str_to_date", "str_to_datetime"):
            try:
                if args[0] is None:
                    item = _cast(value, output)
                else:
                    parsed = datetime.strptime(value, args[0])
                    item = parsed.date() if output == "Date" else parsed
            except ValueError:
                if args[1]:
                    raise
                item = None
        elif op == "dt_date":
            item = value.date() if isinstance(value, datetime) else value
        elif op == "dt_weekday":
            item = value.isoweekday()
        elif op.startswith("dt_"):
            item = getattr(value, op[3:])
        elif op == "list_len":
            item = len(value)
        elif op == "list_contains":
            item = (
                None
                if args[0] is None and not args[1]
                else _cell_key(args[0]) in [_cell_key(v) for v in value]
            )
        elif op in ("list_first", "list_last", "list_get"):
            index = (
                args[0]
                if op == "list_get"
                else 0
                if op == "list_first"
                else -1
            )
            if -len(value) <= index < len(value):
                item = value[index]
            elif op == "list_get" and not args[1]:
                raise IndexError("list index out of bounds")
            else:
                item = None
        else:
            present = [v for v in value if v is not None]
            if op == "list_sum":
                item = (
                    None if output == "Null" else _cast(sum(present), output)
                )
            else:
                item = (
                    (min(present) if op == "list_min" else max(present))
                    if present
                    else None
                )
        result.append(item)
    return output, result
