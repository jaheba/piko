"""Dataframes and column expressions for CPython and Monty."""

# Monty 1.7 needs absolute imports when loading Piko from a mounted directory.
from piko import selectors as selectors
from piko._concat import concat as concat
from piko._construct import from_dicts as from_dicts
from piko._construct import from_numpy as from_numpy
from piko._decimal import Decimal as Decimal
from piko._expr import Expr as Expr
from piko._expr import all_horizontal as all_horizontal
from piko._expr import any_horizontal as any_horizontal
from piko._expr import coalesce as coalesce
from piko._expr import col as col
from piko._expr import concat_list as concat_list
from piko._expr import concat_str as concat_str
from piko._expr import element as element
from piko._expr import len as len
from piko._expr import lit as lit
from piko._expr import max_horizontal as max_horizontal
from piko._expr import mean_horizontal as mean_horizontal
from piko._expr import min_horizontal as min_horizontal
from piko._expr import struct as struct
from piko._expr import sum_horizontal as sum_horizontal
from piko._expr import when as when
from piko._frame import DataFrame as DataFrame
from piko._group import GroupBy as GroupBy
from piko._io import read_csv as read_csv
from piko._io import read_json as read_json
from piko._io import read_ndjson as read_ndjson
from piko._io import read_parquet as read_parquet
from piko._lazy import LazyFrame as LazyFrame
from piko._lazy import scan_csv as scan_csv
from piko._lazy import scan_parquet as scan_parquet
from piko._schema import Binary as Binary
from piko._schema import Boolean as Boolean
from piko._schema import Date as Date
from piko._schema import Datetime as Datetime
from piko._schema import DatetimeNs as DatetimeNs
from piko._schema import DatetimeNsUTC as DatetimeNsUTC
from piko._schema import Duration as Duration
from piko._schema import Float16 as Float16
from piko._schema import Float32 as Float32
from piko._schema import Float64 as Float64
from piko._schema import Int8 as Int8
from piko._schema import Int16 as Int16
from piko._schema import Int32 as Int32
from piko._schema import Int64 as Int64
from piko._schema import Int128 as Int128
from piko._schema import List as List
from piko._schema import Map as Map
from piko._schema import Null as Null
from piko._schema import Scalar as Scalar
from piko._schema import String as String
from piko._schema import Struct as Struct
from piko._schema import TimeNs as TimeNs
from piko._schema import UInt8 as UInt8
from piko._schema import UInt16 as UInt16
from piko._schema import UInt32 as UInt32
from piko._schema import UInt64 as UInt64
from piko._schema import UInt128 as UInt128
from piko._series import Series as Series
from piko.selectors import Selector as Selector
from piko.selectors import all as all
from piko.selectors import exclude as exclude

# Editable installs put piko.np and piko.parquet under separate roots.
# Monty uses a nested mount and resolves the subpackage directly.
try:
    from pkgutil import extend_path as _extend_path
except ModuleNotFoundError:
    pass
else:
    __path__ = _extend_path(__path__, __name__)

__all__ = [
    "Binary",
    "Boolean",
    "DataFrame",
    "Date",
    "Datetime",
    "DatetimeNs",
    "DatetimeNsUTC",
    "Decimal",
    "Duration",
    "Expr",
    "Float16",
    "Float32",
    "Float64",
    "GroupBy",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Int128",
    "LazyFrame",
    "List",
    "Map",
    "Null",
    "Selector",
    "Series",
    "String",
    "Struct",
    "TimeNs",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "UInt128",
    "all",
    "all_horizontal",
    "any_horizontal",
    "coalesce",
    "col",
    "concat",
    "concat_list",
    "concat_str",
    "element",
    "exclude",
    "from_dicts",
    "from_numpy",
    "len",
    "lit",
    "max_horizontal",
    "mean_horizontal",
    "min_horizontal",
    "read_csv",
    "read_json",
    "read_ndjson",
    "read_parquet",
    "scan_csv",
    "scan_parquet",
    "selectors",
    "struct",
    "sum_horizontal",
    "when",
]


def _np():
    # Keep array operations optional, including on core-only Monty mounts.
    try:
        import piko.np
    except ModuleNotFoundError as error:
        if getattr(error, "name", None) not in (None, "piko.np"):
            raise
        raise ImportError(
            "Numeric arrays require the piko-np package"
        ) from error
    return piko.np


def __getattr__(name):
    if name == "np":
        return _np()
    raise AttributeError(f"module 'piko' has no attribute {name!r}")
