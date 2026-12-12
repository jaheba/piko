"""Typed element-wise cleaning, string, temporal, and list operations."""

import re
from datetime import datetime, timedelta
from itertools import zip_longest
from math import isnan

from piko._decimal import _fixed
from piko._expr import _HORIZONTAL, _output_name
from piko._schema import (
    _DTYPES,
    _FLOATS,
    _INTEGERS,
    _NUMBERS,
    _NUMERIC_TYPES,
    _TEXT_TYPES,
    _UNSIGNED,
    Struct,
    _cell_key,
    _check_int,
    _common,
    _datetime_key,
    _float_type,
    _is_list,
    _is_struct,
    _list_contains,
    _map_entries,
    _nanoseconds,
    _number,
    _order_key,
    _promote_cell,
    _scalar_type,
    _struct_fields,
    _sum_type,
    _text_value,
    _valid_dtype,
)
from piko._time import (
    _from_temporal_number,
    _parse_iso_temporal,
    _temporal_number,
)

_TEMPORAL = ("Date", "Datetime", "Duration")


def _cast(value, dtype, *, strict=True):
    if strict:
        return _cast_value(value, dtype, strict=True)
    try:
        return _cast_value(value, dtype, strict=False)
    except TypeError, ValueError, OverflowError:
        return None


def _cast_value(value, dtype, *, strict):
    if value is None:
        return None
    if dtype in ("DatetimeNs", "DatetimeNsUTC", "TimeNs"):
        return _nanoseconds(value, dtype)
    if dtype.startswith("Decimal("):
        return _fixed(value, dtype)
    if dtype.startswith("Map("):
        value = _map_entries(value)
        dtype = "List(" + dtype[4:-1] + ")"
    if _is_list(dtype):
        if not isinstance(value, (tuple, list)):
            raise TypeError(f"cannot cast scalar to {dtype}")
        return tuple(_cast(v, dtype[5:-1], strict=strict) for v in value)
    if _is_struct(dtype):
        if not isinstance(value, dict):
            raise TypeError(f"cannot cast scalar to {dtype}")
        fields = _struct_fields(dtype)
        if strict and any(name not in fields for name in value):
            raise ValueError(f"unknown fields in value for {dtype}")
        # A non-strict cast projects the target fields and nulls failed
        # children independently, preserving the rest of the struct.
        return {
            name: _cast(value.get(name), field, strict=strict)
            for name, field in fields.items()
        }
    if isinstance(value, (list, tuple, dict)):
        raise TypeError(f"cannot cast nested value to {dtype}")
    source = _scalar_type(value)
    if source in _TEMPORAL and dtype in _NUMBERS:
        number = _temporal_number(value, source)
        return _number(number, dtype)
    if source in _NUMERIC_TYPES and dtype in _TEMPORAL:
        return _from_temporal_number(_check_int(int(value)), dtype)
    if dtype == "String":
        return str(value).lower() if isinstance(value, bool) else str(value)
    if dtype in _NUMBERS:
        # Python accepts digit separators, whitespace and Unicode decimal
        # digits. Polars numeric string casts use plain ASCII tokens.
        if isinstance(value, str) and (
            value.strip() != value
            or "_" in value
            or not value.isascii()
            or (dtype in _UNSIGNED and value.startswith("-"))
        ):
            raise ValueError(f"cannot cast {value!r} to {dtype}")
        return _number(value, dtype)
    if dtype == "Boolean":
        if isinstance(value, str):
            raise ValueError("cannot cast String to Boolean")
        return bool(value)
    if source == dtype:
        return value
    if dtype == "Date" and source == "Datetime":
        return value.date()
    if dtype == "Datetime" and source == "Date":
        return datetime(value.year, value.month, value.day)
    if source == "String" and dtype in ("Date", "Datetime"):
        return _parse_iso_temporal(value, dtype)
    raise ValueError(f"cannot cast value to {dtype}")


def _replacement_sequence(values):
    dtype = _common([_scalar_type(value) for value in values])
    return dtype, [_promote_cell(value, dtype) for value in values]


def _replace_values(
    dtype,
    values,
    old,
    new,
    default_type,
    fallbacks,
    strict,
    has_default,
    return_dtype,
    *,
    schema_only=False,
):
    _, keys, _ = old
    new_type, replacements, _ = new
    output = dtype
    if strict:
        if return_dtype is not None:
            if not _valid_dtype(return_dtype):
                raise ValueError(f"unknown dtype {return_dtype!r}")
            output = return_dtype
        elif has_default:
            # As with Polars, a text fallback promotes scalar replacements to text.
            if (
                "String" in (new_type, default_type)
                and new_type in _DTYPES
                and default_type in _DTYPES
            ):
                output = "String"
            else:
                output = _common((new_type, default_type))
        else:
            output = new_type

    if schema_only:
        return output, []
    if not keys and strict and not has_default:
        raise ValueError(
            "replace_strict requires at least one key or a default"
        )
    if len(replacements) not in (1, len(keys)):
        raise ValueError(
            "replacement values must match the number of keys or have length one"
        )

    mapping = {}
    if len(replacements) == 1:
        replacements = replacements * len(keys)
    for key, value in zip(keys, replacements):
        key = _cell_key(_cast(key, dtype))
        if key in mapping:
            raise ValueError("replacement keys must be distinct")
        mapping[key] = _cast(value, output)

    result = []
    for value, fallback in zip(values, fallbacks):
        key = _cell_key(value)
        if key in mapping:
            result.append(mapping[key])
        elif not strict:
            result.append(value)
        elif has_default:
            result.append(_cast(fallback, output))
        elif value is None:
            result.append(None)
        else:
            raise ValueError("incomplete mapping for replace_strict")
    return output, result


def _horizontal_boolean(op, types, arrays):
    if any(dtype not in (*_NUMERIC_TYPES, "Null") for dtype in types):
        raise TypeError(f"{op} requires Boolean or numeric values")

    decisive = op == "any_horizontal"
    result = []
    for row in zip_longest(*arrays):
        # A true value resolves OR and a false value resolves AND, even with nulls.
        if any(value is not None and bool(value) == decisive for value in row):
            result.append(decisive)
        else:
            result.append(None if None in row else not decisive)
    return "Boolean", result


def _horizontal_extreme(op, types, arrays):
    if any(dtype not in _DTYPES for dtype in types):
        raise TypeError(f"{op} requires compatible scalar values")
    output = _common(types)
    choose = min if op == "min_horizontal" else max

    key = _datetime_key if output == "Datetime" else None
    promote = any(dtype not in (output, "Null") for dtype in types)
    result = []
    for row in zip_longest(*arrays):
        observed = [value for value in row if value is not None]
        if output in _FLOATS:
            # Keep NaN only when no ordered value is available.
            observed = [
                value for value in observed if not isnan(value)
            ] or observed
        best = choose(observed, key=key, default=None)
        result.append(_promote_cell(best, output) if promote else best)
    return output, result


def _horizontal_values(op, types, arrays, options):
    if op in ("all_horizontal", "any_horizontal"):
        return _horizontal_boolean(op, types, arrays)
    if op in ("min_horizontal", "max_horizontal"):
        return _horizontal_extreme(op, types, arrays)
    if op == "concat_str":
        if any(dtype not in _TEXT_TYPES for dtype in types):
            raise TypeError(
                "concat_str requires text-compatible scalar values"
            )
        separator, ignore_nulls = options
        return "String", [
            None
            if not ignore_nulls and None in row
            else separator.join(
                _text_value(value) for value in row if value is not None
            )
            for row in zip_longest(*arrays)
        ]

    ignore_nulls = options
    numeric = (*_NUMERIC_TYPES, "Null")
    if op == "mean_horizontal":
        if any(dtype not in numeric for dtype in types):
            raise TypeError(
                "mean_horizontal requires numeric or Boolean values"
            )
        output = _float_type(_common(types))
    elif "String" in types and all(
        dtype in (*numeric, "String") for dtype in types
    ):
        output = "String"
    elif "Duration" in types and all(
        dtype in ("Duration", "Null") for dtype in types
    ):
        output = "Duration"
    else:
        if any(dtype not in numeric for dtype in types):
            raise TypeError(
                "sum_horizontal requires numeric, Boolean, String, or Duration values"
            )
        output = _common(types)
        if output in _NUMERIC_TYPES:
            output = _sum_type(output)

    result = []
    for row in zip_longest(*arrays):
        if output == "Null" or (not ignore_nulls and None in row):
            value = None
        else:
            observed = [value for value in row if value is not None]
            if op == "mean_horizontal":
                value = (
                    _number(sum(observed) / len(observed), output)
                    if observed
                    else None
                )
            elif output == "String":
                value = "".join(_cast(value, output) for value in observed)
            elif output == "Duration":
                value = sum(observed, timedelta(0))
            else:
                value = _cast(sum(observed), output)
        result.append(value)
    return output, result


def _struct_field(dtype, values, field):
    if not _is_struct(dtype):
        raise TypeError("struct.field requires a Struct column")
    fields = _struct_fields(dtype)
    if field not in fields:
        raise ValueError(f"unknown struct field {field!r}")
    return fields[field], [
        None if value is None else value[field] for value in values
    ]


def _concat_list_values(types, arrays):
    lists = [_is_list(dtype) for dtype in types]
    inner = _common(
        [
            dtype[5:-1] if is_list else dtype
            for dtype, is_list in zip(types, lists)
        ],
        widen_scalars=True,
    )
    result = []
    for row in zip(*arrays):
        # A null list is unknown. A null scalar is a known element of a list.
        if any(
            is_list and value is None for is_list, value in zip(lists, row)
        ):
            result.append(None)
            continue
        items = []
        for value, is_list in zip(row, lists):
            values = value if is_list else (value,)
            items.extend(_promote_cell(item, inner) for item in values)
        result.append(tuple(items))
    return f"List({inner})", result


def _slice_list(value, offset, length):
    if value is None or offset is None:
        return None
    start = offset if offset >= 0 else len(value) + offset
    stop = len(value) if length is None or length < 0 else start + length
    # Clamp both ends so an offset before the list doesn't wrap the stop index.
    return value[max(0, start) : max(0, stop)]


def _list_transform(op, types, arrays, option):
    dtype = types[0]
    if not _is_list(dtype):
        raise TypeError(f"{op} requires list values")
    inner = dtype[5:-1]
    if op == "list_contains":
        operand = types[1]
        if (
            inner != operand
            and "Null" not in (inner, operand)
            and not (inner in _NUMBERS and operand in _NUMBERS)
        ):
            raise TypeError(
                f"list.contains cannot check {operand} values in {dtype}"
            )
        result = []
        for value, item in zip(*arrays):
            if value is None or (item is None and not option):
                result.append(None)
            else:
                result.append(_list_contains(inner, value, item))
        return "Boolean", result
    if any(operand not in (*_INTEGERS, "Null") for operand in types[1:]):
        raise TypeError(f"{op} requires integer positions and lengths")
    if op == "list_slice":
        return dtype, [
            _slice_list(value, offset, length)
            for value, offset, length in zip(*arrays)
        ]

    result = []
    for value, index in zip(*arrays):
        if value is None or index is None:
            result.append(None)
        elif -len(value) <= index < len(value):
            result.append(value[index])
        elif option:
            result.append(None)
        else:
            raise IndexError("list index out of bounds")
    return inner, result


def _between(types, arrays, closed):
    from piko._eval import _binary, _binary_type, _comparison

    value_type, lower_type, upper_type = types
    lower = "ge" if closed in ("left", "both") else "gt"
    upper = "le" if closed in ("right", "both") else "lt"
    _binary_type(lower, value_type, lower_type)
    _binary_type(upper, value_type, upper_type)
    if "Null" in (lower_type, upper_type):
        return "Boolean", [None] * len(arrays[0])

    above = _comparison(lower, value_type, lower_type)
    below = _comparison(upper, value_type, upper_type)
    return "Boolean", [
        _binary(
            "and",
            None if value is None or lo is None else above(value, lo),
            None if value is None or hi is None else below(value, hi),
        )
        for value, lo, hi in zip(*arrays)
    ]


def _elementwise(expr, operands, arrays):
    op, args = expr._op, expr._args
    types = [dtype for dtype, _, _ in operands]
    if op in _HORIZONTAL:
        return _horizontal_values(op, types, arrays, args[-1])
    if op == "concat_list":
        return _concat_list_values(types, arrays)
    if op in ("list_contains", "list_get", "list_slice"):
        return _list_transform(op, types, arrays, args[-1])
    dtype = types[0]
    values = arrays[0]
    if op == "struct_pack":
        names = [_output_name(arg) for arg in args]
        if len(set(names)) != len(names):
            raise ValueError("struct fields must have distinct names")
        return Struct(dict(zip(names, types))), [
            dict(zip(names, row)) for row in zip(*arrays)
        ]
    if op == "struct_field":
        return _struct_field(dtype, values, args[1])
    if op in ("when", "coalesce", "fill_null", "fill_nan"):
        if op == "when" and dtype not in ("Boolean", "Null"):
            raise TypeError("when requires a Boolean predicate")
        if op == "fill_nan" and dtype not in (*_NUMBERS, "Null"):
            raise TypeError("fill_nan requires a numeric expression")
        outputs = types[1:] if op == "when" else types
        if "String" in outputs and all(
            dtype in _TEXT_TYPES for dtype in outputs
        ):
            output = "String"
        else:
            output = _common(outputs)
        promote = any(dtype not in (output, "Null") for dtype in outputs)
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
            result.append(_promote_cell(value, output) if promote else value)
        return output, result
    if op == "cast":
        target, strict = args[1:]
        if not _valid_dtype(target):
            raise ValueError(f"unknown dtype {target!r}")
        if target == dtype:
            return target, values
        return target, [
            _cast(value, target, strict=strict) for value in values
        ]
    if op == "is_between":
        return _between(types, arrays, args[3])
    if op in ("is_nan", "round", "abs", "clip"):
        if dtype not in (*_NUMBERS, "Null"):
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
                None if v is None else _number(round(v, args[1]), dtype)
                for v in values
            ]
        return dtype, [
            None if v is None else _cast(abs(v), dtype) for v in values
        ]
    return _namespace(op, args[1:], dtype, values)


def _namespace(op, args, dtype, values):
    if op == "dt_truncate":
        from piko._time import _truncate_values

        if dtype not in ("Date", "Datetime", "Null"):
            raise TypeError("dt.truncate requires Date or Datetime values")
        return _truncate_values(dtype, values, args[0])
    if op.startswith("str_"):
        if dtype not in ("String", "Null"):
            raise TypeError(f"{op} requires String values")
        output = {
            "str_len_chars": "UInt32",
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
        output = {"dt_date": "Date", "dt_year": "Int32"}.get(op, "Int8")
    else:
        if not _is_list(dtype):
            raise TypeError(f"{op} requires list values")
        output = "UInt32" if op == "list_len" else dtype[5:-1]
    if op == "list_sum":
        if output not in (*_NUMERIC_TYPES, "Null"):
            raise TypeError("list.sum requires numeric or Boolean elements")
        if output != "Null":
            output = _sum_type(output)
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
                    item = _parse_iso_temporal(value, output)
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
        elif op in ("list_first", "list_last"):
            index = 0 if op == "list_first" else -1
            item = value[index] if value else None
        else:
            present = [v for v in value if v is not None]
            if op == "list_sum":
                item = (
                    None if output == "Null" else _cast(sum(present), output)
                )
            else:
                choose = min if op == "list_min" else max
                if output in _FLOATS and present:
                    # NaN is the fallback only when every observed value is NaN.
                    present = [v for v in present if not isnan(v)] or present
                item = choose(present, key=_order_key, default=None)
        result.append(item)
    return output, result
