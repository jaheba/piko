"""Gzip members with stored, fixed and dynamic DEFLATE blocks (RFCs 1951/1952)."""

from piko_parquet._compact import Reader, buffer, little, struct, word32
from piko_parquet._lz import matches


def _crc_table():
    table = []
    for n in range(256):
        for _ in range(8):
            n = (n >> 1) ^ (0xEDB88320 if n & 1 else 0)
        table.append(n)
    return table


_CRC = _crc_table()


def _advance(table):
    # CRC contribution of a byte followed by one more zero byte.
    return [(v >> 8) ^ _CRC[v & 255] for v in table]


if struct is not None:
    _CRC1 = _advance(_CRC)
    _CRC2 = _advance(_CRC1)
    _CRC3 = _advance(_CRC2)


def crc32(data):
    crc = 0xFFFFFFFF
    if struct is not None and len(data) >= 64:
        # Fold four bytes per iteration without copying the page.
        stop = len(data) & ~3
        for (value,) in struct.iter_unpack("<I", memoryview(data)[:stop]):
            value ^= crc
            crc = (
                _CRC3[value & 255]
                ^ _CRC2[(value >> 8) & 255]
                ^ _CRC1[(value >> 16) & 255]
                ^ _CRC[value >> 24]
            )
        data = data[stop:]
    for byte in data:
        crc = (crc >> 8) ^ _CRC[(crc ^ byte) & 255]
    return crc ^ 0xFFFFFFFF


class _Bits:
    def __init__(self, source):
        self.source = source
        self.bits = self.count = 0

    def read(self, width):
        while self.count < width:
            self.bits |= self.source.byte() << self.count
            self.count += 8
        value = self.bits & ((1 << width) - 1)
        self.bits >>= width
        self.count -= width
        return value

    def symbol(self, tree):
        _, width, lookup = tree
        while self.count < width:
            self.bits |= self.source.byte() << self.count
            self.count += 8
        entry = lookup[self.bits & (len(lookup) - 1)]
        if entry is not None:
            value, n = entry
            self.bits >>= n
            self.count -= n
            return value

        # The code-length alphabet uses at most seven bits and fits
        # entirely in the first lookup table.
        raise ValueError("invalid DEFLATE code")


def _long_code(tree, bits):
    # The caller has at least 15 bits available, including the prefix.
    code = 0
    for width, level in enumerate(tree[0], 1):
        code = (code << 1) | (bits & 1)
        if code in level:
            return level[code], width
        bits >>= 1
    raise ValueError("invalid DEFLATE code")


# Reverse the first nine bits once for all fixed and dynamic tables.
# Huffman codes arrive most significant bit first in a little-endian word.
_REVERSE = [0]
for _ in range(9):
    _REVERSE = [v << 1 for v in _REVERSE] + [(v << 1) | 1 for v in _REVERSE]


def _tree(widths):
    groups = [[] for _ in range(max(widths) + 1)]
    for symbol, length in enumerate(widths):
        if length:
            groups[length].append(symbol)

    # Nine bits cover every fixed code. Cap the table at 512 entries
    # even when a dynamic block uses the maximum code length of 15.
    width = min(len(groups) - 1, 9)
    lookup = [None] * (1 << width)
    result = []
    code = 0
    for n, symbols in enumerate(groups[1:], 1):
        if code + len(symbols) > 1 << n:
            raise ValueError("oversubscribed DEFLATE table")
        level = {}
        for symbol in symbols:
            level[code] = symbol
            if n <= width:
                prefix = _REVERSE[code] >> (9 - n)
                entry = (symbol, n)
                for i in range(prefix, len(lookup), 1 << n):
                    lookup[i] = entry
            code += 1
        code <<= 1
        result.append(level)
    return result, width, lookup


_FIXED = _tree([8] * 144 + [9] * 112 + [7] * 24 + [8] * 8)
_DISTANCE = _tree([5] * 32)
_ORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)
_LENGTHS = (
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    15,
    17,
    19,
    23,
    27,
    31,
    35,
    43,
    51,
    59,
    67,
    83,
    99,
    115,
    131,
    163,
    195,
    227,
    258,
)


def _dynamic(bits):
    count = bits.read(5) + 257
    distances = bits.read(5) + 1
    widths = [0] * 19
    for i in range(bits.read(4) + 4):
        widths[_ORDER[i]] = bits.read(3)
    tree = _tree(widths)
    lengths = []
    while len(lengths) < count + distances:
        value = bits.symbol(tree)
        if value < 16:
            lengths.append(value)
        elif value == 16:
            if not lengths:
                raise ValueError("missing DEFLATE repeat value")
            lengths.extend([lengths[-1]] * (3 + bits.read(2)))
        else:
            lengths.extend(
                [0] * (3 + bits.read(3) if value == 17 else 11 + bits.read(7))
            )
    if len(lengths) != count + distances or not lengths[256] or count > 286:
        raise ValueError("invalid DEFLATE table")
    return _tree(lengths[:count]), _tree(lengths[count:])


def _length_bits(code):
    return 0 if code == 28 else max(0, code // 4 - 1)


_LENGTH_INFO = [(base, _length_bits(i)) for i, base in enumerate(_LENGTHS)]
_DISTANCE_INFO = [(1, 0), (2, 0), (3, 0), (4, 0)] + [
    (1 + ((2 + (code & 1)) << (code // 2 - 1)), code // 2 - 1)
    for code in range(4, 30)
]


def _compressed(bits, literals, distances, out, size):
    source = bits.source
    data = source.data
    pos = source.pos
    last = source.end - 4
    pending, available = bits.bits, bits.count
    lit, dist = literals[2], distances[2]
    lit_mask, dist_mask = len(lit) - 1, len(dist) - 1
    written = len(out)

    while True:
        # A length needs up to 15 code bits and five extra bits. The
        # gzip trailer gives us room to read ahead, even at the last code.
        if available < 20:
            if pos > last:
                raise ValueError("truncated DEFLATE block")
            pending |= word32(data, pos) << available
            available += 32
            pos += 4
        entry = lit[pending & lit_mask]
        symbol, width = (
            entry if entry is not None else _long_code(literals, pending)
        )
        pending >>= width
        available -= width
        if symbol < 256:
            if written >= size:
                raise ValueError("oversized DEFLATE output")
            out.append(symbol)
            written += 1
            continue
        if symbol == 256:
            source.pos = pos
            bits.bits, bits.count = pending, available
            return
        if symbol > 285:
            raise ValueError("invalid DEFLATE length")

        length, extra = _LENGTH_INFO[symbol - 257]
        if extra:
            length += pending & ((1 << extra) - 1)
            pending >>= extra
            available -= extra

        # A distance needs up to 15 code bits plus 13 extra bits.
        if available < 28:
            if pos > last:
                raise ValueError("truncated DEFLATE block")
            pending |= word32(data, pos) << available
            available += 32
            pos += 4
        entry = dist[pending & dist_mask]
        code, width = (
            entry if entry is not None else _long_code(distances, pending)
        )
        if code >= 30:
            raise ValueError("invalid DEFLATE distance")
        pending >>= width
        available -= width
        distance, extra = _DISTANCE_INFO[code]
        if extra:
            distance += pending & ((1 << extra) - 1)
            pending >>= extra
            available -= extra

        start = written - distance
        written += length
        if start < 0 or written > size:
            raise ValueError("invalid compressed match")
        if length <= distance:
            out.extend(out[start : start + length])
        else:
            out.extend(
                (out[start:] * ((length + distance - 1) // distance))[:length]
            )


def _inflate(source, out, size):
    bits = _Bits(source)
    final = False
    while not final:
        final = bits.read(1)
        kind = bits.read(2)
        if kind == 0:
            # Drop partial-byte padding, preserving whole prefetched bytes.
            source.pos -= bits.count // 8
            bits = _Bits(source)
            n = source.uint(2)
            if n ^ source.uint(2) != 65535 or len(out) + n > size:
                raise ValueError("invalid uncompressed DEFLATE block")
            out.extend(source.take(n))
            continue
        if kind == 3:
            raise ValueError("reserved DEFLATE block")
        literals, distances = (
            (_FIXED, _DISTANCE) if kind == 1 else _dynamic(bits)
        )
        _compressed(bits, literals, distances, out, size)

    # The last lookup may have read ahead into the gzip trailer.
    source.pos -= bits.count // 8


def decompress(data, size):
    source = Reader(data)
    parts = []
    while source.pos < source.end:
        start = source.pos
        if source.take(3) != b"\x1f\x8b\x08":
            raise ValueError("invalid gzip header")
        flags = source.byte()
        if flags & 224:
            raise ValueError("invalid gzip flags")
        source.take(6)
        if flags & 4:
            source.take(source.uint(2))
        for flag in (8, 16):
            if flags & flag:
                while source.byte():
                    pass
        if flags & 2 and crc32(
            data[start : source.pos]
        ) & 65535 != source.uint(2):
            raise ValueError("invalid gzip header checksum")
        out = buffer()
        _inflate(source, out, size)
        if source.uint(4) != crc32(out) or source.uint(4) != len(out):
            raise ValueError("invalid gzip checksum or length")
        parts.append(bytes(out))
        size -= len(out)
    if size or not parts:
        raise ValueError("invalid gzip page size")
    return b"".join(parts)


def _fixed_codes(tree):
    codes = {}
    for width, level in enumerate(tree[0], 1):
        for code, symbol in level.items():
            codes[symbol] = (_REVERSE[code] >> (9 - width), width)
    return codes


_LITERAL_CODES = _fixed_codes(_FIXED)
_DISTANCE_CODES = _fixed_codes(_DISTANCE)


class _Writer:
    def __init__(self):
        # A single final block with fixed codes.
        self.bits = self.count = 3
        self.data = buffer()

    def write(self, value, width):
        self.bits |= value << self.count
        self.count += width
        while self.count >= 8:
            self.data.append(self.bits & 255)
            self.bits >>= 8
            self.count -= 8


def _length_codes():
    # Precombine the fixed Huffman code and its extra bits for every
    # possible match length so the hot loop only writes one bit field.
    result = {}
    code = 0
    for length in range(3, 259):
        if code < 28 and length == _LENGTHS[code + 1]:
            code += 1
        prefix, n = _LITERAL_CODES[257 + code]
        result[length] = (
            prefix | ((length - _LENGTHS[code]) << n),
            n + _length_bits(code),
        )
    return result


_LENGTH_CODES = _length_codes()


def compress(data):
    out = _Writer()
    for literals, distance, length in matches(data, 32768, 258, 0):
        for byte in literals:
            out.write(*_LITERAL_CODES[byte])
        if length:
            out.write(*_LENGTH_CODES[length])
            value = distance - 1
            width = max(0, value.bit_length() - 2)
            code = (value >> width) + 2 * width
            prefix, n = _DISTANCE_CODES[code]
            out.write(prefix | ((value & ((1 << width) - 1)) << n), n + width)
    out.write(*_LITERAL_CODES[256])
    if out.count:
        out.data.append(out.bits)
    return (
        b"\x1f\x8b\x08\0\0\0\0\0\0\xff"
        + bytes(out.data)
        + little(crc32(data), 4)
        + little(len(data), 4)
    )
