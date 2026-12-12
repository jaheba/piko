"""Little-endian values and the Thrift Compact subset used by Parquet metadata."""

# Monty lacks struct. Keep bytewise paths for that runtime.
try:
    import struct
except ModuleNotFoundError:
    struct = None


TRUE, FALSE, BYTE, I32, I64, BINARY, LIST, STRUCT = 1, 2, 3, 5, 6, 8, 9, 12

try:
    buffer = bytearray
except NameError:
    # Monty 1.7 can construct bytes from a list of octets.
    buffer = list


# Monty main has both methods. Released 1.7 still needs the shift fallback.
_INT_BYTES = hasattr(int, "to_bytes") and hasattr(int, "from_bytes")


def word32(data, pos):
    """Read four little-endian bytes from a bounds-checked bitstream."""
    if struct is not None:
        return struct.unpack_from("<I", data, pos)[0]
    return (
        data[pos]
        | (data[pos + 1] << 8)
        | (data[pos + 2] << 16)
        | (data[pos + 3] << 24)
    )


def little(value, size):
    if _INT_BYTES:
        return value.to_bytes(size, "little", signed=value < 0)
    if size == 2:
        return bytes([value & 255, (value >> 8) & 255])
    if size == 8 and 0 <= value < 1 << 32:
        return bytes(
            [
                value & 255,
                (value >> 8) & 255,
                (value >> 16) & 255,
                value >> 24,
                0,
                0,
                0,
                0,
            ]
        )
    return bytes([(value >> (8 * i)) & 255 for i in range(size)])


def varint(value):
    out = []
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def zigzag(value):
    return varint(2 * value if value >= 0 else -2 * value - 1)


def _encode(kind, value):
    if kind in (TRUE, FALSE):
        # Compact Boolean fields carry their value in the field header.
        return b""
    if kind == BYTE:
        return bytes([value])
    if kind == STRUCT:
        return value
    if kind == BINARY:
        return varint(len(value)) + value
    if kind == LIST:
        item, values = value
        count = len(values)
        header = bytes([(min(15, count) << 4) | item])
        if count >= 15:
            header += varint(count)
        return header + b"".join([_encode(item, v) for v in values])
    return zigzag(value)


def record(*fields):
    """Encode ordered (field id, type, value) triples, omitting absent fields."""
    parts = []
    previous = 0
    for field, kind, value in fields:
        if value is None:
            continue
        delta = field - previous
        if not 1 <= delta <= 15:
            raise ValueError("invalid compact field delta")
        parts.append(bytes([(delta << 4) | kind]))
        parts.append(_encode(kind, value))
        previous = field
    parts.append(b"\0")
    return b"".join(parts)


class Reader:
    def __init__(self, data, start=0, end=None):
        self.data = data
        self.pos = start
        self.end = len(data) if end is None else end
        if not 0 <= start <= self.end <= len(data):
            raise ValueError("invalid Parquet byte range")

    def take(self, size):
        start = self.pos
        if size < 0 or start + size > self.end:
            raise ValueError("truncated Parquet data")
        self.pos += size
        return self.data[start : self.pos]

    def byte(self):
        if self.pos >= self.end:
            raise ValueError("truncated Parquet data")
        self.pos += 1
        return self.data[self.pos - 1]

    def uint(self, size):
        if _INT_BYTES:
            return int.from_bytes(self.take(size), "little")
        value = 0
        for i in range(size):
            value |= self.byte() << (8 * i)
        return value

    def varint(self):
        # Small field values and lengths fit in one byte.
        first = self.byte()
        if first < 128:
            return first
        value = first & 127
        for shift in range(7, 70, 7):
            byte = self.byte()
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError("invalid Parquet varint")

    def integer(self):
        value = self.varint()
        return (value >> 1) ^ -(value & 1)

    def record(self, depth=0):
        fields = {}
        field = 0
        while True:
            header = self.byte()
            if header == 0:
                return fields
            delta = header >> 4
            field = field + delta if delta else self.integer()
            fields[field] = self._value(header & 15, depth + 1)

    def _value(self, kind, depth):
        if depth > 32:
            raise ValueError("Parquet metadata nested too deeply")
        if kind in (TRUE, FALSE):
            return kind == TRUE
        if kind == 3:
            return self.byte()
        if kind in (4, I32, I64):
            return self.integer()
        if kind == 7:
            return self.take(8)
        if kind == BINARY:
            return self.take(self.varint())
        if kind == LIST:
            header = self.byte()
            count = header >> 4
            if count == 15:
                count = self.varint()
            if count > self.end - self.pos:
                raise ValueError("truncated Parquet metadata list")
            return [self._value(header & 15, depth + 1) for _ in range(count)]
        if kind == STRUCT:
            return self.record(depth)
        raise ValueError("unsupported Parquet metadata type")
