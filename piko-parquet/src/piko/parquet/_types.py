"""Physical Parquet types and their logical annotations."""

from piko.parquet._compact import BYTE, FALSE, I32, STRUCT, TRUE, record

import piko as pk
from piko._decimal import _decimal_spec

BOOLEAN, INT32, INT64, INT96, FLOAT, DOUBLE, BYTE_ARRAY, FIXED = range(8)
_INTEGERS = (
    pk.UInt8,
    pk.UInt16,
    pk.UInt32,
    pk.UInt64,
    pk.Int8,
    pk.Int16,
    pk.Int32,
    pk.Int64,
)
_PHYSICAL = {
    pk.Boolean: BOOLEAN,
    pk.Int64: INT64,
    pk.Int32: INT32,
    pk.Float64: DOUBLE,
    pk.Float32: FLOAT,
    pk.Float16: FIXED,
    pk.String: BYTE_ARRAY,
    pk.Binary: BYTE_ARRAY,
    pk.Date: INT32,
    pk.Null: INT32,
    pk.Datetime: INT64,
    pk.DatetimeNs: INT64,
    pk.DatetimeNsUTC: INT64,
    pk.TimeNs: INT64,
    pk.Duration: INT64,
    pk.Int128: FIXED,
    pk.UInt128: FIXED,
}


def physical_type(dtype):
    if dtype.startswith("Decimal("):
        precision, _ = _decimal_spec(dtype)
        return FIXED, ((10**precision - 1).bit_length() + 8) // 8
    if dtype in _INTEGERS:
        return (INT64 if dtype in (pk.Int64, pk.UInt64) else INT32), None
    if dtype not in _PHYSICAL:
        raise NotImplementedError(f"unsupported Parquet dtype {dtype!r}")
    size = (
        2
        if dtype == pk.Float16
        else 16
        if dtype in (pk.Int128, pk.UInt128)
        else None
    )
    return _PHYSICAL[dtype], size


def annotation(leaf):
    dtype = leaf.dtype
    if leaf.physical == INT96:
        return None, None
    if dtype.startswith("Decimal("):
        precision, scale = _decimal_spec(dtype)
        decimal = record((1, I32, scale), (2, I32, precision))
        return 5, record((5, STRUCT, decimal))
    if dtype in _INTEGERS and dtype not in (pk.Int32, pk.Int64):
        index = _INTEGERS.index(dtype)
        signed = index >= 4
        integer = record(
            (1, BYTE, 8 << (index % 4)), (2, TRUE if signed else FALSE, signed)
        )
        return 11 + index, record((10, STRUCT, integer))
    if dtype in (pk.Datetime, pk.DatetimeNs, pk.DatetimeNsUTC, pk.TimeNs):
        utc = (
            bool(leaf.utc)
            if dtype == pk.Datetime
            else dtype == pk.DatetimeNsUTC
        )
        unit = record((2 if dtype == pk.Datetime else 3, STRUCT, record()))
        temporal = record((1, TRUE if utc else FALSE, utc), (2, STRUCT, unit))
        converted = 10 if dtype == pk.Datetime and utc else None
        return converted, record(
            (7 if dtype == pk.TimeNs else 8, STRUCT, temporal)
        )
    tag = {pk.String: 1, pk.Date: 6, pk.Null: 11, pk.Float16: 15}.get(dtype)
    if tag is None:
        return None, None
    return {pk.String: 0, pk.Date: 6}.get(dtype), record(
        (tag, STRUCT, record())
    )


def read_type(field, node, int96_ns):
    physical = field[1]
    converted = field.get(6)
    logical = field.get(10, {})
    node.size = field.get(2)
    if physical == FIXED and (not node.size or node.size < 0):
        raise ValueError("invalid Parquet fixed binary width")
    if 11 in logical:
        return pk.Null
    if 5 in logical or converted == 5:
        decimal = logical.get(5, {})
        precision = decimal.get(2, field.get(8))
        scale = decimal.get(1, field.get(7, 0))
        dtype = pk.Decimal(precision, scale)
        if physical not in (BYTE_ARRAY, FIXED, INT32, INT64):
            raise ValueError("invalid Parquet decimal storage")
        if (
            (physical == INT32 and precision > 9)
            or (physical == INT64 and precision > 18)
            or (physical == FIXED and node.size < physical_type(dtype)[1])
        ):
            raise ValueError("decimal precision exceeds Parquet storage")
        return dtype
    if physical == INT96:
        return pk.DatetimeNs if int96_ns else pk.Datetime
    if physical == BYTE_ARRAY and (1 in logical or converted == 0):
        return pk.String
    if physical == INT32 and (6 in logical or converted == 6):
        return pk.Date
    if physical in (INT32, INT64) and (
        7 in logical or 8 in logical or converted in (7, 8, 9, 10)
    ):
        clock = 7 in logical or converted in (7, 8)
        stamp = logical.get(7 if clock else 8)
        if stamp is None:
            node.utc = True
            node.unit = 1 if converted in (7, 9) else 2
        else:
            node.utc = stamp[1]
            if len(stamp[2]) != 1 or next(iter(stamp[2])) not in (1, 2, 3):
                raise ValueError("unknown Parquet time unit")
            node.unit = next(iter(stamp[2]))
        if clock:
            if (node.unit == 1) != (physical == INT32):
                raise ValueError("invalid Parquet time width")
            return pk.TimeNs
        if physical != INT64:
            raise ValueError("invalid Parquet timestamp width")
        if node.unit == 3:
            return pk.DatetimeNsUTC if node.utc else pk.DatetimeNs
        return pk.Datetime
    if physical in (INT32, INT64):
        if 10 in logical:
            width, signed = logical[10][1], logical[10][2]
            if width not in (8, 16, 32, 64) or (width == 64) != (
                physical == INT64
            ):
                raise ValueError("invalid Parquet integer annotation")
            return ("Int" if signed else "UInt") + str(width)
        if not logical and converted in range(11, 19):
            dtype = _INTEGERS[converted - 11]
            if physical_type(dtype)[0] != physical:
                raise ValueError("invalid Parquet integer annotation")
            return dtype
    if physical == FIXED and 15 in logical and node.size == 2:
        return pk.Float16
    if physical in (BYTE_ARRAY, FIXED):
        return pk.Binary
    if (
        physical in (BOOLEAN, INT32, INT64, FLOAT, DOUBLE)
        and not logical
        and converted is None
    ):
        return {
            BOOLEAN: pk.Boolean,
            INT32: pk.Int32,
            INT64: pk.Int64,
            FLOAT: pk.Float32,
            DOUBLE: pk.Float64,
        }[physical]
    raise NotImplementedError(f"unsupported Parquet type for {field[4]!r}")
