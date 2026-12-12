"""Conservative row-group pruning for flat scalar comparisons."""

import piko as pk
from piko_parquet._compact import BINARY, I64, Reader, record
from piko_parquet._encoding import decode_plain, encode_plain


def statistics(leaf):
    if len(leaf.path) != 1:
        return None
    entries = leaf.levels
    values = entries.values
    nulls = len(entries.definitions) - len(values)
    low = high = None
    # Floating-point min/max cannot rule out NaNs, which Piko orders last.
    if values and leaf.dtype in (pk.Boolean, pk.Int64, pk.String, pk.Date):
        low = encode_plain([min(values)], leaf.dtype)
        high = encode_plain([max(values)], leaf.dtype)
        if leaf.dtype == pk.String:
            low, high = low[4:], high[4:]
            if max(len(low), len(high)) > 4096:
                low = high = None
    return record((3, I64, nulls), (5, BINARY, high), (6, BINARY, low))


def _bound(data, leaf):
    if leaf.dtype == pk.String:
        return data.decode("utf-8")
    return decode_plain(Reader(data), 1, leaf.physical, leaf.dtype)[0]


def _excluded(expr, roots, group):
    if not isinstance(expr, pk.Expr):
        return False
    op = expr._op
    if op in ("and", "or"):
        left = _excluded(expr._args[0], roots, group)
        right = _excluded(expr._args[1], roots, group)
        return left or right if op == "and" else left and right
    if op not in ("eq", "ne", "lt", "le", "ge", "gt", "is_null"):
        return False
    column = expr._args[0]
    if column._op != "col":
        return False
    leaf = roots.get(column._args[0])
    if leaf is None or leaf.children:
        return False
    stats = group[1][leaf.index][3].get(12, {})
    if op == "is_null":
        return stats.get(3) == 0
    literal = expr._args[1]
    if literal._op != "lit" or 5 not in stats or 6 not in stats:
        return False
    value = literal._args[0]
    if leaf.dtype not in (pk.Int64, pk.Boolean, pk.Date, pk.String):
        return False
    low = _bound(stats[6], leaf)
    high = _bound(stats[5], leaf)
    if type(value) is not type(low):
        return False
    if op == "eq":
        return value < low or value > high
    if op == "ne":
        return low == high == value
    if op == "lt":
        return low >= value
    if op == "le":
        return low > value
    if op == "gt":
        return high <= value
    return high < value


def excluded(predicates, roots, group):
    # Decoding is skipped only on proof of no matches. The full predicate
    # is still evaluated by Piko on every candidate row group.
    return any(_excluded(expr, roots, group) for expr in predicates)
