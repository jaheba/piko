"""Zstandard frames for Parquet pages, following RFC 8878."""

from piko_parquet._compact import Reader, buffer, little
from piko_parquet._entropy import (
    DEFAULTS,
    ReverseBits,
    distribution,
    huffman,
    huffman_table,
)

_MAGIC = b"\x28\xb5\x2f\xfd"
_LL_BITS = [0] * 16 + [1] * 4 + [2] * 2 + [3] * 2 + [4] + list(range(6, 17))
_ML_BITS = (
    [0] * 32 + [1] * 4 + [2] * 2 + [3] * 2 + [4, 4, 5] + list(range(7, 17))
)


def _bases(widths, start):
    result = []
    for width in widths:
        result.append(start)
        start += 1 << width
    return result


_LL = _bases(_LL_BITS, 0)
_ML = _bases(_ML_BITS, 3)


def _literals(source, tree):
    header = source.byte()
    kind = header & 3
    form = (header >> 2) & 3
    if kind <= 1:
        count = header >> 3
        if form & 1:
            count = (header >> 4) + (source.uint((form + 1) // 2) << 4)
        if count > 131072:
            raise ValueError("invalid Zstandard literal length")
        return (
            source.take(count) if not kind else source.take(1) * count
        ), tree

    width = (10, 10, 14, 18)[form]
    sizes = (header >> 4) | (source.uint((width * 2 - 4) // 8) << 4)
    count = sizes & ((1 << width) - 1)
    stream = Reader(source.take(sizes >> width))
    if kind == 2:
        tree = huffman_table(stream)
    return huffman(stream, count, form != 0, tree), tree


def _tables(source, tables):
    modes = source.byte()
    if modes & 3:
        raise ValueError("invalid Zstandard sequence modes")
    for i, maximum in enumerate((35, 31, 52)):
        mode = (modes >> (6 - 2 * i)) & 3
        if mode == 0:
            tables[i] = DEFAULTS[i]
        elif mode == 1:
            symbol = source.byte()
            if symbol > maximum:
                raise ValueError("invalid Zstandard sequence symbol")
            tables[i] = (0, [(symbol, 0, 0)])
        elif mode == 2:
            tables[i] = distribution(source, 8 if i == 1 else 9, maximum)
        elif tables[i] is None:
            raise ValueError("missing Zstandard repeat table")


def _sequences(source, literals, tables, offsets, out, end):
    count = source.byte()
    if count == 255:
        count = source.uint(2) + 0x7F00
    elif count >= 128:
        count = ((count - 128) << 8) | source.byte()
    if not count:
        if source.pos != source.end:
            raise ValueError("unexpected data after empty Zstandard sequences")
        out.extend(literals)
        return
    _tables(source, tables)
    stream = ReverseBits(source.data[source.pos :])
    ll_table, of_table, ml_table = [table for _, table in tables]
    ls, os, ms = [stream.read(log) for log, _ in tables]
    first, second, third = offsets
    pos = 0
    written = len(out)
    literal_count = len(literals)
    for i in range(count):
        ll, lw, lb = ll_table[ls]
        of, ow, ob = of_table[os]
        ml, mw, mb = ml_table[ms]

        # Short literal and match lengths are their own codes (match
        # lengths start at three). Offset code zero reuses a distance.
        state_bits = lw + mw + ow if i + 1 < count else 0
        if of == 0 and ll < 16 and ml < 32:
            length = ll
            match = ml + 3
            if not length:
                first, second = second, first
            states = stream.read(state_bits) if state_bits else 0
        else:
            # The three extra fields precede the entropy state transitions.
            lbits = _LL_BITS[ll]
            mbits = _ML_BITS[ml]
            packed = stream.read(of + mbits + lbits + state_bits)
            states = packed & ((1 << state_bits) - 1)
            extra = packed >> state_bits
            length = _LL[ll] + (extra & ((1 << lbits) - 1))
            extra >>= lbits
            match = _ML[ml] + (extra & ((1 << mbits) - 1))
            code = (1 << of) + (extra >> mbits)

            # Without literals the repeat codes skip the first offset
            # and add first-1 as the last choice.
            if code > 3:
                first, second, third = code - 3, first, second
            else:
                repeat = code if length else code + 1
                if repeat == 2:
                    first, second = second, first
                elif repeat == 3:
                    first, second, third = third, first, second
                elif repeat == 4:
                    first, second, third = first - 1, first, second

        written += length + match
        if pos + length > literal_count or written > end:
            raise ValueError("invalid Zstandard sequence length")
        if length == 1:
            out.append(literals[pos])
            pos += 1
        elif length:
            out.extend(literals[pos : pos + length])
            pos += length

        start = written - match - first
        if start < 0 or first <= 0:
            raise ValueError("invalid Zstandard match distance")
        if match <= first:
            out.extend(out[start : start + match])
        else:
            # A match may overlap its own output. Repeat the initial span.
            out.extend((out[start:] * ((match + first - 1) // first))[:match])

        # Even a transition consuming zero bits can change states.
        if not states:
            os, ms, ls = ob, mb, lb
        else:
            os = ob + (states & ((1 << ow) - 1))
            states >>= ow
            ms = mb + (states & ((1 << mw) - 1))
            ls = lb + (states >> mw)

    offsets[0], offsets[1], offsets[2] = first, second, third
    if stream.left:
        raise ValueError("trailing Zstandard sequence bits")
    out.extend(literals[pos:])


class Dictionary:
    """Trained dictionaries initialize the entropy tables as well as history."""

    def __init__(self, data):
        if not isinstance(data, bytes) or not data:
            raise TypeError("expected nonempty Zstandard dictionary bytes")
        self.id = 0
        self.tree = None
        self.tables = [None, None, None]
        self.offsets = [1, 4, 8]
        self.content = data
        if data[:4] == b"\x37\xa4\x30\xec":
            source = Reader(data, 4)
            self.id = source.uint(4)
            self.tree = huffman_table(source)
            self.tables[1] = distribution(source, 8, 31)
            self.tables[2] = distribution(source, 9, 52)
            self.tables[0] = distribution(source, 9, 35)
            self.offsets = [source.uint(4) for _ in range(3)]
            self.content = data[source.pos :]
            if not self.id or any(
                not 0 < x <= len(self.content) for x in self.offsets
            ):
                raise ValueError("invalid Zstandard dictionary")


def decompress(data, size, dictionary=None):
    source = Reader(data)
    if source.take(4) != _MAGIC:
        raise ValueError("invalid Zstandard frame")
    flags = source.byte()
    if flags & 8:
        raise ValueError("reserved Zstandard frame flag")
    single = bool(flags & 32)
    if not single:
        source.byte()  # Window descriptor. The page bounds our output.
    dict_id = source.uint((0, 1, 2, 4)[flags & 3])
    if dict_id and (dictionary is None or dict_id != dictionary.id):
        raise ValueError(f"Zstandard dictionary {dict_id} required")
    width = (int(single), 2, 4, 8)[flags >> 6]
    if width and source.uint(width) + (256 if width == 2 else 0) != size:
        raise ValueError("invalid Zstandard content size")

    out = buffer()
    offsets = [1, 4, 8]
    tables = [None, None, None]
    tree = None
    if dictionary is not None:
        out.extend(dictionary.content)
        offsets = dictionary.offsets.copy()
        tables = dictionary.tables.copy()
        tree = dictionary.tree
    history = len(out)
    while True:
        header = source.uint(3)
        count = header >> 3
        kind = (header >> 1) & 3
        end = min(len(out) + 131072, size + history)
        if count > 131072 or kind == 3:
            raise ValueError("invalid Zstandard block")
        if kind == 0:
            out.extend(source.take(count))
        elif kind == 1:
            out.extend(source.take(1) * count)
        else:
            block = Reader(source.take(count))
            literals, tree = _literals(block, tree)
            _sequences(block, literals, tables, offsets, out, end)
        if len(out) > end:
            raise ValueError("oversized Zstandard block")
        if header & 1:
            break
    if history:
        out = out[history:]
    if flags & 4:
        from piko_parquet._checksum import checksum

        if source.uint(4) != checksum(bytes(out)):
            raise ValueError("invalid Zstandard checksum")
    if source.pos != source.end or len(out) != size:
        raise ValueError("invalid Zstandard frame size")
    return bytes(out)


def _inverse(table):
    # Each symbol partitions the possible next states. Tabulate the
    # inverse once so encoding needs a single lookup per transition.
    rows = {}
    for state, (symbol, width, base) in enumerate(table):
        if symbol not in rows:
            rows[symbol] = [None] * len(table)
        for extra in range(1 << width):
            rows[symbol][base + extra] = (state, width, extra)
    return rows


_LL_STATES, _OF_STATES, _ML_STATES = [_inverse(table) for _, table in DEFAULTS]


class _Bits:
    def __init__(self):
        self.bits = 0
        self.width = 0
        self.data = buffer()

    def write(self, value, width):
        self.bits |= value << self.width
        self.width += width
        while self.width >= 8:
            self.data.append(self.bits & 255)
            self.bits >>= 8
            self.width -= 8

    def finish(self):
        self.data.append(self.bits | (1 << self.width))
        return bytes(self.data)


def _code(bases, value):
    low = 0
    high = len(bases)
    while low + 1 < high:
        mid = (low + high) // 2
        if bases[mid] <= value:
            low = mid
        else:
            high = mid
    return low


# Most matches and literal runs are short. Above 64, the length
# codes are logarithmic apart from a few irregular match boundaries.
_LL_CODES = [_code(_LL, n) for n in range(64)]
_ML_CODES = [_code(_ML, n) for n in range(128)]


def _encode_sequences(sequences):
    ls = os = ms = 0
    bits = _Bits()
    for i in range(len(sequences) - 1, -1, -1):
        length, offset, match = sequences[i]
        ll = _LL_CODES[length] if length < 64 else _code(_LL, length)
        of = offset.bit_length() - 1
        ml = _ML_CODES[match] if match < 128 else _code(_ML, match)
        ls, lw, le = _LL_STATES[ll][ls]
        os, ow, oe = _OF_STATES[of][os]
        ms, mw, me = _ML_STATES[ml][ms]

        # Zstandard decodes the stream backwards. The last sequence has
        # no state transitions, only its literal, match and distance bits.
        if i != len(sequences) - 1:
            bits.write(((le << mw) | me) << ow | oe, lw + mw + ow)
        extra = ((offset - (1 << of)) << _ML_BITS[ml]) | (match - _ML[ml])
        bits.write(
            (extra << _LL_BITS[ll]) | (length - _LL[ll]),
            of + _ML_BITS[ml] + _LL_BITS[ll],
        )
    bits.write(ms, DEFAULTS[2][0])
    bits.write(os, DEFAULTS[1][0])
    bits.write(ls, DEFAULTS[0][0])
    return bits.finish()


def _block(data, last, history=b""):
    size = len(data)
    if size and data.count(data[:1]) == size:
        return little((size << 3) | 2 | last, 3) + data[:1]

    # A greedy four-byte match finder keeps the encoder independent of
    # native libraries. Use explicit distances and predefined FSE tables.
    # A dictionary immediately precedes the first byte of this frame.
    found = {
        history[i : i + 4]: i - len(history)
        for i in range(max(0, len(history) - 65536), len(history) - 3)
    }
    literals = []
    sequences = []
    pos = 0
    start = 0
    while pos + 4 <= size:
        key = data[pos : pos + 4]
        previous = found.get(key)
        found[key] = pos
        if previous is None:
            pos += 1
            continue
        length = 4
        while pos + length < size and data[pos + length] == (
            history[previous + length]
            if previous + length < 0
            else data[previous + length]
        ):
            length += 1
        literals.append(data[start:pos])
        sequences.append((pos - start, pos - previous + 3, length))
        pos += length
        start = pos

    count = len(sequences)
    if count:
        literals.append(data[start:])
        raw = b"".join(literals)
        if count < 128:
            prefix = bytes([count])
        elif count < 0x7F00:
            prefix = bytes([128 + (count >> 8), count & 255])
        else:
            prefix = b"\xff" + little(count - 0x7F00, 2)
        payload = (
            little((len(raw) << 4) | 12, 3)
            + raw
            + prefix
            + b"\0"
            + _encode_sequences(sequences)
        )
        if len(payload) < size:
            return little((len(payload) << 3) | 4 | last, 3) + payload
    return little((size << 3) | last, 3) + data


def compress(data, dictionary=None):
    # Single-segment frame. A raw dictionary has no ID.
    history = dictionary.content if dictionary else b""
    if dictionary and dictionary.id:
        parts = [
            _MAGIC,
            b"\xa3",
            little(dictionary.id, 4),
            little(len(data), 4),
        ]
    else:
        parts = [_MAGIC, b"\xa0", little(len(data), 4)]
    for start in range(0, max(1, len(data)), 131072):
        end = start + 131072
        parts.append(
            _block(
                data[start:end],
                int(end >= len(data)),
                history if start == 0 else b"",
            )
        )
    return b"".join(parts)
