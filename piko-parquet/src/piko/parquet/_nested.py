"""Parquet schema trees, definition levels and repetition levels."""

from datetime import datetime, timedelta, timezone

from piko.parquet._compact import BINARY, I32, STRUCT, record
from piko.parquet._types import INT96, annotation, physical_type, read_type

import piko as pk
from piko._decimal import _decimal_spec
from piko._schema import _input_column, _name, _nanoseconds, _struct_fields


def _epoch(utc):
    return datetime(1970, 1, 1, tzinfo=timezone.utc if utc else None)  # noqa: UP017 - Monty lacks datetime.UTC.


def _micros(value, utc):
    delta = value - _epoch(utc)
    return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds


def _datetime(value, unit, utc):
    if unit == 1:
        value *= 1000
    elif unit == 3:
        if value % 1000:
            raise ValueError(
                "use int96_as_ns=True to preserve sub-microsecond INT96 timestamps"
            )
        value //= 1000
    return _epoch(utc) + timedelta(microseconds=value)


class Node:
    """One logical field. LIST's repeated wrapper is folded into its parent."""

    def __init__(self, path, definition, repetition):
        self.name = path[-1].decode("utf-8")
        self.path = path
        self.definition = definition
        self.repetition = repetition
        self.children = []
        self.leaves = []
        self.is_list = False
        self.is_map = False
        self.mode = 1
        self.size = None
        self.utc = None
        self.unit = 2

    def group(self, children, is_list):
        self.children = children
        self.leaves = [leaf for child in children for leaf in child.leaves]
        self.is_list = is_list
        if is_list:
            self.dtype = pk.List(children[0].dtype)
        else:
            fields = {child.name: child.dtype for child in children}
            if len(fields) != len(children) or not fields:
                raise ValueError(
                    "expected distinct fields in a nonempty Parquet struct"
                )
            self.dtype = pk.Struct(fields)

    def column(self, index, physical, dtype):
        self.index = index
        self.physical = physical
        self.dtype = dtype
        self.leaves = [self]

    def schema(self, elements):
        converted = None
        logical = None
        precision = scale = None
        if self.is_list:
            converted = 1 if self.is_map else 3
            logical = record((2 if self.is_map else 3, STRUCT, record()))
        elif not self.children:
            converted, logical = annotation(self)
            if self.dtype.startswith("Decimal("):
                precision, scale = _decimal_spec(self.dtype)

        elements.append(
            record(
                (1, I32, None if self.children else self.physical),
                (2, I32, self.size),
                (3, I32, self.mode),
                (4, BINARY, self.path[-1]),
                (5, I32, len(self.children) if self.children else None),
                (6, I32, converted),
                (7, I32, scale),
                (8, I32, precision),
                (10, STRUCT, logical),
            )
        )
        if self.is_list and self.children[0].mode != 2:
            elements.append(
                record((3, I32, 2), (4, BINARY, b"list"), (5, I32, 1))
            )
        for child in self.children:
            child.schema(elements)


def for_write(
    name,
    dtype,
    int96,
    legacy_lists,
    path=None,
    definition=1,
    repetition=0,
    mode=1,
):
    path = (path or []) + [name.encode("utf-8")]
    node = Node(path, definition, repetition)
    node.mode = mode
    if dtype.startswith("Map("):
        fields = _struct_fields(dtype[4:-1])
        entries = Node(path + [b"key_value"], definition + 1, repetition + 1)
        entries.mode = 2
        entries.group(
            [
                for_write(
                    k,
                    v,
                    int96,
                    legacy_lists,
                    entries.path,
                    entries.definition + i,
                    entries.repetition,
                    i,
                )
                for i, (k, v) in enumerate(fields.items())
            ],
            False,
        )
        node.group([entries], True)
        node.is_map = True
        node.dtype = dtype
    elif dtype.startswith("List("):
        # The old two-level layout has a required repeated element. The
        # name "array" disambiguates single-field struct elements.
        child = for_write(
            "array" if legacy_lists else "element",
            dtype[5:-1],
            int96,
            legacy_lists,
            path if legacy_lists else path + [b"list"],
            definition + (1 if legacy_lists else 2),
            repetition + 1,
            2 if legacy_lists else 1,
        )
        node.group([child], True)
    elif dtype.startswith("Struct("):
        fields = _struct_fields(dtype)
        node.group(
            [
                for_write(
                    k, v, int96, legacy_lists, path, definition + 1, repetition
                )
                for k, v in fields.items()
            ],
            False,
        )
    else:
        physical, node.size = physical_type(dtype)
        if int96 and dtype in (pk.Datetime, pk.DatetimeNs):
            physical = INT96
        node.column(0, physical, dtype)
    return node


def _parse(
    fields, index, path, definition, repetition, leaf_index, element=False
):
    if index >= len(fields) or len(path) >= 32:
        raise ValueError("invalid or excessively deep Parquet schema")
    field = fields[index]
    mode = field.get(3)
    if mode not in (0, 1, 2):
        raise ValueError("invalid Parquet repetition type")

    current = path + [field[4]]
    if mode == 2 and not element:
        # An unannotated repeated field is a required list of required items.
        node = Node(current, definition, repetition)
        child, index = _parse(
            fields,
            index,
            path,
            definition + 1,
            repetition + 1,
            leaf_index,
            True,
        )
        node.group([child], True)
        return node, index

    definition += int(mode == 1)
    node = Node(current, definition, repetition)
    node.mode = mode
    index += 1
    if 1 in field:
        dtype = read_type(field, node, field.get("int96_ns", False))
        hint = field.get("piko")
        if (
            hint in (pk.Int128, pk.UInt128, pk.Duration)
            and physical_type(hint) == (field[1], node.size)
            and not field.get(10)
            and 6 not in field
        ):
            dtype = hint
        if field[1] == INT96:
            node.unit = 3
        node.column(leaf_index, field[1], dtype)
        return node, index

    converted = field.get(6)
    logical = field.get(10, {})
    is_list = converted == 3 or 3 in logical
    is_map = converted == 1 or 2 in logical or (converted == 2 and not element)
    if is_map or is_list:
        if field[5] != 1 or index >= len(fields) or fields[index].get(3) != 2:
            raise ValueError("invalid Parquet repeated group")
        wrapper = fields[index]
        # Legacy LIST writers may omit the wrapper. Follow Parquet's
        # backward-compatibility rules, including Avro and Thrift names.
        direct = (
            is_map
            or 1 in wrapper
            or wrapper.get(5) != 1
            or wrapper[4] in (b"array", field[4] + b"_tuple")
            or (index + 1 < len(fields) and fields[index + 1].get(3) == 2)
        )
        if not direct:
            current += [wrapper[4]]
            index += 1
        child, index = _parse(
            fields,
            index,
            current,
            definition + 1,
            repetition + 1,
            leaf_index,
            direct,
        )
        node.group([child], True)
        if is_map:
            if (
                child.is_list
                or len(child.children) not in (1, 2)
                or child.children[0].mode != 0
            ):
                raise ValueError("invalid Parquet map entries")
            node.is_map = True
            key = child.children[0]
            key.name = "key"
            value_type = pk.Null
            if len(child.children) == 2:
                child.children[1].name = "value"
                value_type = child.children[1].dtype
            node.dtype = pk.Map(key.dtype, value_type)
        return node, index

    if (converted is not None and converted != 2) or logical:
        raise NotImplementedError("unsupported annotated Parquet group")
    children = []
    for _ in range(field[5]):
        child, index = _parse(
            fields, index, current, definition, repetition, leaf_index
        )
        children.append(child)
        leaf_index += len(child.leaves)
    node.group(children, False)
    return node, index


def schema_roots(fields):
    """Locate top-level subtrees before resolving types so projection can skip unsupported fields."""
    roots = {}
    index = 1
    leaves = 0
    for _ in range(fields[0][5]):
        if index >= len(fields):
            raise ValueError("truncated Parquet schema")
        name = _name(fields[index][4].decode("utf-8"))
        if name in roots:
            raise ValueError("duplicate Parquet column")
        roots[name] = (index, leaves)
        pending = 1
        while pending:
            if index >= len(fields):
                raise ValueError("truncated Parquet field")
            item = fields[index]
            pending += item.get(5, 0) - 1
            if 1 in item:
                leaves += 1
            index += 1
    if index != len(fields) or not roots:
        raise ValueError("invalid Parquet schema")
    return roots, leaves


def for_read(fields, location):
    index, leaf_index = location
    return _parse(fields, index, [], 0, 0, leaf_index)[0]


class Levels:
    def __init__(self):
        self.definitions = []
        self.repetitions = []
        self.values = []
        self.pos = 0
        self.value_pos = 0

    def marker(self, definition, repetition):
        self.definitions.append(definition)
        self.repetitions.append(repetition)


def _shred(node, value, repetition):
    if value is None and node.mode != 1:
        raise ValueError("required Parquet elements cannot be null")
    if value is None or (node.is_list and not value):
        # A null container and an empty list each occupy one marker per
        # descendant column. Only the empty list reaches the list's level.
        definition = node.definition - int(value is None)
        for leaf in node.leaves:
            leaf.levels.marker(definition, repetition)
    elif node.is_list:
        for i, item in enumerate(value):
            _shred(
                node.children[0],
                item,
                repetition if i == 0 else node.repetition + 1,
            )
    elif node.children:
        for child in node.children:
            _shred(child, value[child.name], repetition)
    else:
        if node.dtype == pk.Datetime:
            utc = value.utcoffset() is not None
            if node.utc is not None and node.utc != utc:
                raise ValueError(
                    "cannot mix naive and aware Parquet timestamps"
                )
            node.utc = utc
            value = _micros(value, utc)
            if node.physical == INT96:
                if utc:
                    raise ValueError("INT96 cannot retain timezone awareness")
                value *= 1000
        elif node.dtype == pk.Duration:
            value = (
                value.days * 86400 + value.seconds
            ) * 1000000 + value.microseconds
            if not -(1 << 63) <= value < 1 << 63:
                raise OverflowError("duration exceeds 64-bit microseconds")
        node.levels.marker(node.definition, repetition)
        node.levels.values.append(value)


def shred(node, values):
    for leaf in node.leaves:
        leaf.levels = Levels()
    # Flat columns have one marker per row and never repeat. Leave the
    # unused repetition stream empty, and reuse dense physical values.
    if not node.children and node.dtype not in (pk.Datetime, pk.Duration):
        levels = node.levels
        if None in values:
            levels.definitions = [int(v is not None) for v in values]
            levels.values = [v for v in values if v is not None]
        else:
            levels.definitions = [1] * len(values)
            levels.values = values
        return

    for value in values:
        _shred(node, value, 0)


def _assemble(node, repetition):
    first = node.leaves[0].levels
    if (
        first.pos >= len(first.definitions)
        or first.repetitions[first.pos] != repetition
    ):
        raise ValueError("inconsistent Parquet repetition levels")
    level = first.definitions[first.pos]
    if level < node.definition or (node.is_list and level == node.definition):
        for leaf in node.leaves:
            column = leaf.levels
            if (
                column.pos >= len(column.definitions)
                or column.definitions[column.pos] != level
                or column.repetitions[column.pos] != repetition
            ):
                raise ValueError("inconsistent Parquet definition levels")
            column.pos += 1
        return None if level < node.definition else ()

    if node.is_list:
        items = [_assemble(node.children[0], repetition)]
        while (
            first.pos < len(first.definitions)
            and first.repetitions[first.pos] == node.repetition + 1
        ):
            items.append(_assemble(node.children[0], node.repetition + 1))
        if node.is_map and len(node.children[0].children) == 1:
            for item in items:
                item["value"] = None
        return tuple(items)
    if node.children:
        return {
            child.name: _assemble(child, repetition) for child in node.children
        }

    first.pos += 1
    value = first.values[first.value_pos]
    first.value_pos += 1
    if node.dtype == pk.Datetime:
        return _datetime(value, node.unit, node.utc)
    if node.dtype == pk.Duration:
        return timedelta(microseconds=value)
    if node.dtype == pk.TimeNs:
        factor = 1_000_000 if node.unit == 1 else 1000 if node.unit == 2 else 1
        return _nanoseconds(value * factor, pk.TimeNs)
    return value


def _aligned(leaf, rows):
    """Expand a physical column to one slot per definition marker."""
    levels = leaf.levels
    if len(levels.values) == len(levels.definitions):
        return (
            levels.values
            if rows == len(levels.values)
            else levels.values[:rows]
        )
    if not levels.values:
        return [None] * rows
    present = iter(levels.values)
    maximum = leaf.definition
    return [
        next(present) if level == maximum else None
        for level in levels.definitions[:rows]
    ]


def _repeated(node, rows):
    # A single repeated layer has one marker per element or absent
    # container. Repetition zero is exactly the start of a new row.
    first = node.leaves[0].levels
    definitions = first.definitions
    repetitions = first.repetitions
    count = len(definitions)
    # Different page sizes can leave keys and values with different
    # amounts of lookahead after a limited read. Stop at the same row.
    if repetitions.count(0) > rows:
        count = 0
        for _ in range(rows):
            count = repetitions.index(0, count + 1)
    items = _aligned(node.leaves[0], count)
    if node.is_map:
        value = node.leaves[1]
        other = value.levels
        if other.repetitions[:count] != repetitions[:count]:
            raise ValueError("inconsistent Parquet map repetition levels")
        values = _aligned(value, count)
        # Both leaves must agree on which map entries exist. Only the
        # value leaf may carry an additional level for a nullable value.
        for i in range(count):
            if (
                min(other.definitions[i], node.definition + 1)
                != definitions[i]
            ):
                raise ValueError("inconsistent Parquet map definition levels")

    result = []
    pos = 0
    for _ in range(rows):
        if pos >= count or repetitions[pos] != 0:
            raise ValueError("inconsistent Parquet repetition levels")
        start = pos
        pos += 1
        if definitions[start] <= node.definition:
            result.append(None if definitions[start] < node.definition else ())
        else:
            while pos < count and repetitions[pos]:
                if definitions[pos] <= node.definition:
                    raise ValueError("invalid Parquet repeated element")
                pos += 1
            if node.is_map:
                result.append(
                    tuple(
                        {"key": items[i], "value": values[i]}
                        for i in range(start, pos)
                    )
                )
            else:
                result.append(tuple(items[start:pos]))
    return result


def assemble(node, rows):
    # The physical decoder already produces typed scalars. Validate the
    # annotations whose domain is narrower than their physical storage
    # before building tuples and structs in Piko's internal representation.
    for leaf in node.leaves:
        dtype = leaf.dtype
        if (
            dtype in (pk.Int8, pk.Int16, pk.UInt8, pk.UInt16)
            or dtype.startswith("Decimal(")
            or (leaf.physical == INT96 and dtype == pk.DatetimeNs)
        ):
            _, leaf.levels.values = _input_column(
                leaf.name, leaf.levels.values, dtype
            )

    if not any(
        leaf.dtype in (pk.Datetime, pk.Duration, pk.TimeNs)
        for leaf in node.leaves
    ):
        if not node.children:
            return _aligned(node, rows)
        if node.is_list and not node.children[0].children:
            return _repeated(node, rows)
        if (
            node.is_map
            and len(node.children[0].children) == 2
            and all(not child.children for child in node.children[0].children)
        ):
            return _repeated(node, rows)
    return [_assemble(node, 0) for _ in range(rows)]
