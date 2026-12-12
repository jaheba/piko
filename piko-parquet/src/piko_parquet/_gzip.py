"""Gzip members with stored, fixed and dynamic DEFLATE blocks (RFCs 1951/1952)."""

from piko_parquet._compact import Reader, buffer, little
from piko_parquet._lz import copy_match, matches


def _crc_table():
    table = []
    for n in range(256):
        for _ in range(8):
            n = (n >> 1) ^ (0xEDB88320 if n & 1 else 0)
        table.append(n)
    return table


_CRC = _crc_table()


def crc32(data):
    crc = 0xFFFFFFFF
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
        levels, width, lookup = tree
        while self.count < width:
            self.bits |= self.source.byte() << self.count
            self.count += 8
        entry = lookup[self.bits & (len(lookup) - 1)]
        if entry is not None:
            value, n = entry
            self.bits >>= n
            self.count -= n
            return value

        # Longer codes and invalid prefixes fall back to a bitwise walk.
        value = 0
        for level in levels:
            value = (value << 1) | self.read(1)
            if value in level:
                return level[value]
        raise ValueError("invalid DEFLATE code")


def _codes(tree):
    codes = {}
    for width, level in enumerate(tree, 1):
        for code, symbol in level.items():
            reverse = 0
            for _ in range(width):
                reverse = (reverse << 1) | (code & 1)
                code >>= 1
            codes[symbol] = (reverse, width)
    return codes


def _tree(widths):
    result = []
    code = 0
    for width in range(1, max(widths) + 1):
        level = {}
        for symbol, length in enumerate(widths):
            if length == width:
                level[code] = symbol
                code += 1
        if code > 1 << width:
            raise ValueError("oversubscribed DEFLATE table")
        code <<= 1
        result.append(level)
    # Nine bits cover every fixed code. Cap the table at 512 entries
    # even when a dynamic block uses the maximum code length of 15.
    width = min(len(result), 9)
    lookup = [None] * (1 << width)
    for symbol, (prefix, n) in _codes(result[:width]).items():
        entry = (symbol, n)
        for i in range(prefix, len(lookup), 1 << n):
            lookup[i] = entry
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
        while True:
            symbol = bits.symbol(literals)
            if symbol == 256:
                break
            if symbol < 256:
                if len(out) >= size:
                    raise ValueError("oversized DEFLATE output")
                out.append(symbol)
                continue
            if symbol > 285:
                raise ValueError("invalid DEFLATE length")
            code = symbol - 257
            length = _LENGTHS[code] + bits.read(_length_bits(code))
            distance = bits.symbol(distances)
            if distance >= 30:
                raise ValueError("invalid DEFLATE distance")
            if distance >= 4:
                width = distance // 2 - 1
                distance = ((2 + (distance & 1)) << width) + bits.read(width)
            copy_match(out, distance + 1, length, size)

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


_LITERAL_CODES = _codes(_FIXED[0])
_DISTANCE_CODES = _codes(_DISTANCE[0])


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
