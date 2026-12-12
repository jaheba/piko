"""Parquet PLAIN values and hybrid RLE/bit-packed levels and indices."""

from datetime import date, timedelta
from math import copysign, frexp, isinf, isnan, ldexp

import piko as pk
from piko._decimal import _decimal_integer, _decimal_spec, _decimal_value
from piko_parquet._compact import (
    _INT_BYTES,
    Reader,
    buffer,
    little,
    varint,
    zigzag,
)
from piko_parquet._types import (
    BOOLEAN,
    BYTE_ARRAY,
    DOUBLE,
    FIXED,
    FLOAT,
    INT32,
    INT64,
    INT96,
    physical_type,
)

# The standard library can pack a whole run of fixed-width scalars at
# once. Monty lacks struct, so keep the bytewise paths for that runtime.
try:
    import struct
except ModuleNotFoundError:
    struct = None

_FORMAT = {
    pk.Int8: "i",
    pk.Int16: "i",
    pk.Int32: "i",
    pk.Int64: "q",
    pk.UInt8: "I",
    pk.UInt16: "I",
    pk.UInt32: "I",
    pk.UInt64: "Q",
    pk.Float16: "e",
    pk.Float32: "f",
    pk.Float64: "d",
    pk.TimeNs: "q",
    pk.DatetimeNs: "q",
    pk.DatetimeNsUTC: "q",
    pk.Datetime: "q",
    pk.Duration: "q",
}

PLAIN, PLAIN_DICTIONARY, RLE, RLE_DICTIONARY = 0, 2, 3, 8
(
    BIT_PACKED,
    DELTA_BINARY_PACKED,
    DELTA_LENGTH_BYTE_ARRAY,
    DELTA_BYTE_ARRAY,
    BYTE_STREAM_SPLIT,
) = 4, 5, 6, 7, 9
MAX_PAGE_ROWS = 1 << 24
EPOCH = date(1970, 1, 1)


def _float_bits(value, width, bias):
    # Input is already rounded to its declared precision by Piko.
    sign = (
        (1 << (width + bias.bit_length() + 1))
        if copysign(1.0, value) < 0
        else 0
    )
    if isnan(value):
        return sign | ((2 * bias + 1) << width) | (1 << (width - 1))
    if isinf(value):
        return sign | ((2 * bias + 1) << width)
    if value == 0:
        return sign

    fraction, exponent = frexp(abs(value))
    if exponent < 2 - bias:
        return sign | int(ldexp(fraction, exponent + width + bias - 1))
    return (
        sign
        | ((exponent + bias - 1) << width)
        | (int(fraction * (1 << (width + 1))) - (1 << width))
    )


def _float(bits, width, bias):
    sign = -1.0 if bits >> (width + bias.bit_length() + 1) else 1.0
    mantissa = bits & ((1 << width) - 1)
    exponent = (bits >> width) & (2 * bias + 1)
    if exponent == 2 * bias + 1:
        return sign * float("inf") if mantissa == 0 else float("nan")
    if exponent:
        mantissa |= 1 << width
    return sign * ldexp(float(mantissa), max(1, exponent) - bias - width)


def pack(values, width):
    out = buffer()
    bits = 0
    available = 0
    for value in values:
        bits |= int(value) << available
        available += width
        while available >= 8:
            out.append(bits & 255)
            bits >>= 8
            available -= 8
    if available:
        out.append(bits)
    return bytes(out)


# Common level and dictionary widths divide a byte evenly.
_OCTETS = {
    w: [
        tuple((byte >> shift) & ((1 << w) - 1) for shift in range(0, 8, w))
        for byte in range(256)
    ]
    for w in (1, 2, 4)
}


def _unpack(source, count, width):
    if width == 0:
        return [0] * count
    if width == 8:
        return list(source.take(count))
    values = []
    if width in _OCTETS:
        table = _OCTETS[width]
        for byte in source.take((count * width + 7) // 8):
            values.extend(table[byte])
        return values if len(values) == count else values[:count]

    mask = (1 << width) - 1
    if _INT_BYTES and count <= 64:
        # Bounded miniblocks can be unpacked in a single integer. For
        # longer runs, shifting the whole buffer would be quadratic.
        packed = int.from_bytes(
            source.take((count * width + 7) // 8), "little"
        )
        return [
            (packed >> shift) & mask
            for shift in range(0, count * width, width)
        ]

    bits = 0
    available = 0
    # Widths here exceed two bits, so padding may contain at most two
    # further values. Read only the bytes belonging to this run.
    for byte in source.take((count * width + 7) // 8):
        bits |= byte << available
        available += 8
        while available >= width:
            values.append(bits & mask)
            bits >>= width
            available -= width
    if len(values) > count:
        return values[:count]
    return values


def encode_runs(values, width):
    if not values:
        return b""
    if values.count(values[0]) == len(values):
        return varint(len(values) << 1) + little(values[0], (width + 7) // 8)

    # Bit-packed runs consist of whole groups of eight, padded only at the end.
    groups = (len(values) + 7) // 8
    padding = groups * 8 - len(values)
    if padding:
        values = values + [0] * padding
    return varint((groups << 1) | 1) + pack(values, width)


def decode_runs(source, count, width):
    if not 0 <= width <= 32:
        raise ValueError("invalid Parquet bit width")
    values = []
    while len(values) < count:
        header = source.varint()
        run = header >> 1
        if not run:
            raise ValueError("empty Parquet run")
        left = count - len(values)
        if header & 1:
            if run * 8 > left + 7:
                raise ValueError("oversized Parquet bit-packed run")
            part = _unpack(source, run * 8, width)
            if len(part) > left:
                part = part[:left]
        else:
            value = source.uint((width + 7) // 8)
            if value >= 1 << width or run > left:
                raise ValueError("invalid Parquet repeated run")
            part = [value] * run
        if values:
            values.extend(part)
        else:
            values = part
    if source.pos != source.end:
        raise ValueError("unexpected data at end of Parquet runs")
    return values


_FLOATS = {
    pk.Float16: (2, 10, 15),
    pk.Float32: (4, 23, 127),
    pk.Float64: (8, 52, 1023),
}
_DAY_NS = 86400_000_000_000
_JULIAN_EPOCH = 2440588


def encode_plain(values, dtype, physical=None):
    if physical == INT96:
        parts = []
        for value in values:
            day, nanos = divmod(value, _DAY_NS)
            if struct is not None:
                parts.append(struct.pack("<qI", nanos, day + _JULIAN_EPOCH))
            else:
                parts.append(little(nanos, 8) + little(day + _JULIAN_EPOCH, 4))
        return b"".join(parts)
    if struct is not None and dtype in _FORMAT:
        return struct.pack(f"<{len(values)}{_FORMAT[dtype]}", *values)
    if dtype == pk.Boolean:
        return pack(values, 1)
    if dtype in (pk.String, pk.Binary):
        parts = []
        for value in values:
            data = value.encode("utf-8") if dtype == pk.String else value
            parts.append(little(len(data), 4) + data)
        return b"".join(parts)
    if dtype in _FLOATS:
        size, width, bias = _FLOATS[dtype]
        return b"".join(
            [little(_float_bits(v, width, bias), size) for v in values]
        )
    if dtype == pk.Date:
        return b"".join([little((v - EPOCH).days, 4) for v in values])

    kind, size = physical_type(dtype)
    if dtype.startswith("Decimal("):
        # Decimal byte arrays use big-endian two's complement.
        precision, scale = _decimal_spec(dtype)
        return b"".join(
            [
                little(_decimal_integer(v, precision, scale), size)[::-1]
                for v in values
            ]
        )
    if kind != FIXED:
        size = 4 if kind == INT32 else 8
    return b"".join([little(v, size) for v in values])


def _signed(value, size):
    sign = 1 << (size * 8 - 1)
    return (value ^ sign) - sign


def _bytes_values(values, dtype):
    if dtype == pk.String:
        return [v.decode("utf-8") for v in values]
    if dtype.startswith("Decimal("):
        _, scale = _decimal_spec(dtype)
        result = []
        for v in values:
            if not v:
                raise ValueError("empty Parquet decimal")
            if hasattr(int, "from_bytes"):
                number = int.from_bytes(v, "big", signed=True)
            else:
                number = -1 if v[0] & 128 else 0
                for byte in v:
                    number = (number << 8) | byte
            result.append(_decimal_value(number, scale))
        return result
    return values


def _words(source, count, size):
    # Monty 1.7 has neither struct nor int.from_bytes. Bounds-check the
    # run once, then read the common 32- and 64-bit widths directly.
    if size not in (4, 8) or hasattr(int, "from_bytes"):
        return [source.uint(size) for _ in range(count)]
    data = source.take(count * size)
    if size == 4:
        return [
            data[i] | data[i + 1] << 8 | data[i + 2] << 16 | data[i + 3] << 24
            for i in range(0, len(data), 4)
        ]
    return [
        data[i]
        | data[i + 1] << 8
        | data[i + 2] << 16
        | data[i + 3] << 24
        | data[i + 4] << 32
        | data[i + 5] << 40
        | data[i + 6] << 48
        | data[i + 7] << 56
        for i in range(0, len(data), 8)
    ]


def decode_plain(source, count, physical, dtype, size=None):
    if physical == BOOLEAN:
        return [bool(v) for v in _unpack(source, count, 1)]
    if physical == BYTE_ARRAY:
        return _bytes_values(
            [source.take(source.uint(4)) for _ in range(count)], dtype
        )
    if physical == INT96:
        # Some writers use a negative time-of-day for pre-epoch values.
        if struct is not None:
            pairs = struct.iter_unpack("<qI", source.take(count * 12))
            return [ns + (day - _JULIAN_EPOCH) * _DAY_NS for ns, day in pairs]
        return [
            _signed(source.uint(8), 8)
            + (source.uint(4) - _JULIAN_EPOCH) * _DAY_NS
            for _ in range(count)
        ]
    if struct is not None and dtype in _FORMAT:
        # TIME_MILLIS uses INT32 even though Piko writes TimeNs as INT64.
        code = (
            "i" if physical == INT32 and dtype == pk.TimeNs else _FORMAT[dtype]
        )
        fmt = f"<{count}{code}"
        return list(struct.unpack(fmt, source.take(struct.calcsize(fmt))))
    if physical in (FLOAT, DOUBLE) or dtype == pk.Float16:
        size, width, bias = _FLOATS[dtype]
        return [
            _float(word, width, bias) for word in _words(source, count, size)
        ]
    if physical == FIXED and dtype not in (pk.Int128, pk.UInt128):
        return _bytes_values([source.take(size) for _ in range(count)], dtype)

    if physical != FIXED:
        size = 4 if physical == INT32 else 8
    words = _words(source, count, size)
    if dtype.startswith("UInt"):
        return words
    sign = 1 << (size * 8 - 1)
    values = [(word ^ sign) - sign for word in words]
    if dtype == pk.Date:
        return [EPOCH + timedelta(days=v) for v in values]
    if dtype.startswith("Decimal("):
        _, scale = _decimal_spec(dtype)
        return [_decimal_value(v, scale) for v in values]
    return values


def encode_delta(values, physical, dtype):
    """Try DELTA_BINARY_PACKED on integer pages with small changes."""
    if (
        len(values) < 128
        or physical not in (INT32, INT64)
        or dtype in (pk.Date, pk.Null)
        or dtype.startswith("Decimal(")
    ):
        return None

    # Split into 128 deltas and four 32-value miniblocks. Avoid spending
    # time on a full page of wide deltas that are better left to PLAIN.
    bits = 32 if physical == INT32 else 64
    sign = 1 << (bits - 1)
    # Even unsigned logical values start with a signed physical word.
    first = values[0]
    if first >= sign:
        first -= 2 * sign
    parts = [varint(128), varint(4), varint(len(values)), zigzag(first)]
    for start in range(1, len(values), 128):
        stop = min(start + 128, len(values))
        deltas = [values[i] - values[i - 1] for i in range(start, stop)]
        minimum = min(deltas)
        high = max(deltas)
        if (
            minimum < -sign
            or high >= sign
            or (high - minimum).bit_length() > min(bits // 2, 24)
        ):
            return None
        parts.append(zigzag(minimum))
        if high == minimum:
            parts.append(b"\0" * 4)
            continue

        widths = [0] * 4
        blocks = []
        for i in range(0, len(deltas), 32):
            block = deltas[i : i + 32]
            width = (max(block) - minimum).bit_length()
            widths[i // 32] = width
            if width and _INT_BYTES:
                # A miniblock fits in a few hundred bits. Serializing it
                # at full width pads any unused final slots with zero.
                packed = 0
                for v in reversed(block):
                    packed = (packed << width) | (v - minimum)
                blocks.append(packed.to_bytes(4 * width, "little"))
            elif width:
                adjusted = [v - minimum for v in block]
                blocks.append(pack(adjusted + [0] * (32 - len(block)), width))
        parts.append(bytes(widths))
        parts.extend(blocks)
    return b"".join(parts)


def _delta(source, count, bits):
    block = source.varint()
    groups = source.varint()
    if (
        not block
        or block % 128
        or not groups
        or block % (groups * 32)
        or source.varint() != count
    ):
        raise ValueError("invalid Parquet delta header")
    current = source.integer()
    if not count:
        return []
    size = block // groups
    sign = 1 << (bits - 1)
    if not -sign <= current < sign:
        raise ValueError("invalid Parquet delta initial value")
    values = [current]
    mask = 2 * sign - 1
    while len(values) < count:
        minimum = source.integer()
        for width in source.take(groups):
            if len(values) == count:
                break
            if width > bits:
                raise ValueError("invalid Parquet delta width")
            # Only the last used miniblock is padded. Its width still
            # determines the offset of the next stream (e.g. suffix bytes).
            n = min(size, count - len(values))
            if not width:
                last = current + minimum * n
                # A constant step is common for IDs and time series.
                # Use the general loop when a signed value wraps around.
                if -sign <= last < sign:
                    if minimum:
                        values.extend(
                            range(current + minimum, last + minimum, minimum)
                        )
                    else:
                        values.extend([current] * n)
                    current = last
                    continue
            part = Reader(source.take(size * width // 8))
            deltas = _unpack(part, n, width)
            # Bound every prefix of this miniblock before omitting the
            # two's-complement wrap required by DELTA_BINARY_PACKED.
            if (
                current + minimum * n >= -sign
                and current + (minimum + (1 << width) - 1) * n < sign
            ):
                for delta in deltas:
                    current += minimum + delta
                    values.append(current)
            else:
                for delta in deltas:
                    current = (
                        ((current + minimum + delta) & mask) ^ sign
                    ) - sign
                    values.append(current)
    return values


def _delta_bytes(source, count, encoding, size):
    prefixes = (
        _delta(source, count, 32) if encoding == DELTA_BYTE_ARRAY else None
    )
    lengths = _delta(source, count, 32)
    result = []
    previous = b""
    for i, length in enumerate(lengths):
        prefix = prefixes[i] if prefixes is not None else 0
        if not 0 <= prefix <= len(previous):
            raise ValueError("invalid Parquet prefix length")
        previous = previous[:prefix] + source.take(length)
        if size is not None and len(previous) != size:
            raise ValueError("invalid Parquet fixed binary length")
        result.append(previous)
    return result


def bit_packed(source, count, width):
    # The deprecated encoding fills bytes from the most significant end.
    result = []
    bits = available = 0
    for _ in range(count):
        while available < width:
            bits = bits << 8 | source.byte()
            available += 8
        available -= width
        result.append(bits >> available)
        bits &= (1 << available) - 1
    return result


def decode_values(
    data, count, physical, dtype, encoding, dictionary, size=None
):
    source = Reader(data)
    if encoding == BYTE_STREAM_SPLIT:
        width = {INT32: 4, INT64: 8, FLOAT: 4, DOUBLE: 8, FIXED: size}.get(
            physical
        )
        if not width or len(data) != count * width:
            raise ValueError("invalid Parquet byte stream split")
        if struct is not None and count > width:
            # CPython can interleave the lanes with one bulk copy per lane.
            out = bytearray(len(data))
            for lane in range(width):
                out[lane::width] = data[lane * count : (lane + 1) * count]
            source = Reader(bytes(out))
        else:
            source = Reader(b"".join([data[i::count] for i in range(count)]))
        encoding = PLAIN
    if encoding == PLAIN:
        values = decode_plain(source, count, physical, dtype, size)
    elif encoding in (PLAIN_DICTIONARY, RLE_DICTIONARY):
        if dictionary is None:
            raise ValueError("missing Parquet dictionary")
        width = source.byte() if data else 0
        indices = decode_runs(source, count, width)
        if indices and max(indices) >= len(dictionary):
            raise ValueError("invalid Parquet dictionary index")
        values = [dictionary[i] for i in indices]
    elif encoding == DELTA_BINARY_PACKED and physical in (INT32, INT64):
        bits = 32 if physical == INT32 else 64
        values = _delta(source, count, bits) if data or count else []
        if dtype.startswith("UInt"):
            values = [v & ((1 << bits) - 1) for v in values]
        elif dtype == pk.Date:
            values = [EPOCH + timedelta(days=v) for v in values]
        elif dtype.startswith("Decimal("):
            _, scale = _decimal_spec(dtype)
            values = [_decimal_value(v, scale) for v in values]
    elif encoding in (
        DELTA_LENGTH_BYTE_ARRAY,
        DELTA_BYTE_ARRAY,
    ) and physical in (BYTE_ARRAY, FIXED):
        raw = (
            _delta_bytes(
                source, count, encoding, size if physical == FIXED else None
            )
            if data or count
            else []
        )
        if physical == FIXED:
            values = decode_plain(
                Reader(b"".join(raw)), count, physical, dtype, size
            )
        else:
            values = _bytes_values(raw, dtype)
    elif encoding == RLE and physical == BOOLEAN:
        runs = Reader(source.take(source.uint(4)))
        values = [bool(v) for v in decode_runs(runs, count, 1)]
    else:
        raise NotImplementedError(f"unsupported Parquet encoding {encoding}")
    if source.pos != source.end:
        raise ValueError("unexpected data at end of Parquet values")
    return values
