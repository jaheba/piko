"""Finite state entropy and canonical Huffman decoding for Zstandard (RFC 8878)."""

from piko.parquet._compact import Reader, buffer, word32


class ReverseBits:
    """Zstd streams end with a stop bit and decode back toward byte zero."""

    def __init__(self, data):
        if not data or not data[-1]:
            raise ValueError("missing Zstandard end bit")
        self.data = data
        self.left = (len(data) - 1) * 8 + data[-1].bit_length() - 1
        self.index = len(data) - 1
        self.bits = data[-1] ^ (1 << (self.left % 8))
        self.available = self.left % 8

    def read(self, n):
        if n > self.left:
            raise ValueError("truncated Zstandard bitstream")
        while self.available < n:
            if self.index >= 4:
                self.index -= 4
                self.bits = (self.bits << 32) | word32(self.data, self.index)
                self.available += 32
            else:
                self.index -= 1
                self.bits = (self.bits << 8) | self.data[self.index]
                self.available += 8
        self.left -= n
        self.available -= n
        value = self.bits >> self.available
        self.bits &= (1 << self.available) - 1
        return value

    def literals(self, out, count, log, table):
        # Look up a prefix and discard exactly the bits it used. Retain
        # consumed bits until the next refill to avoid masking twice.
        pending, available, pos = self.bits, self.available, self.index
        mask = (1 << log) - 1
        for _ in range(count):
            if available < log:
                pending &= (1 << available) - 1
                if pos >= 4:
                    pos -= 4
                    pending = (pending << 32) | word32(self.data, pos)
                    available += 32
                else:
                    while pos:
                        pos -= 1
                        pending = (pending << 8) | self.data[pos]
                        available += 8
            # A final short code can use a zero-padded lookup, but the
            # actual symbol must fit in the real bits of this stream.
            if available >= log:
                prefix = (pending >> (available - log)) & mask
            else:
                prefix = pending << (log - available)
            symbol, width = table[prefix]
            available -= width
            if available < 0:
                raise ValueError("truncated Zstandard bitstream")
            out.append(symbol)
        if pos or available:
            raise ValueError("trailing Zstandard literal bits")


def _table(log, counts):
    size = 1 << log
    step = (size >> 1) + (size >> 3) + 3
    symbols = [0] * size
    high = size
    # Rare symbols take one slot at the end, outside the spread permutation.
    for symbol, count in enumerate(counts):
        if count == -1:
            high -= 1
            symbols[high] = symbol
    pos = 0
    for symbol, count in enumerate(counts):
        for _ in range(count):
            symbols[pos] = symbol
            pos = (pos + step) % size
            while pos >= high:
                pos = (pos + step) % size

    states = [abs(c) for c in counts]
    rows = []
    for symbol in symbols:
        state = states[symbol]
        width = log + 1 - state.bit_length()
        rows.append((symbol, width, (state << width) - size))
        states[symbol] += 1
    return log, rows


# RFC 8878 section 3.1.1.3.2.2. Each distribution sums to its table size
# when the low-probability (-1) slots are counted as one.
DEFAULTS = [
    _table(
        6, [4, 3] + [2] * 11 + [1] * 3 + [2] * 9 + [3, 2] + [1] * 5 + [-1] * 4
    ),
    _table(5, [1] * 6 + [2] * 3 + [1] * 15 + [-1] * 5),
    _table(6, [1, 4, 3] + [2] * 6 + [1] * 37 + [-1] * 7),
]


class _ForwardBits:
    def __init__(self, source):
        self.source = source
        self.bits = 0
        self.width = 0

    def read(self, n):
        while self.width < n:
            self.bits |= self.source.byte() << self.width
            self.width += 8
        result = self.bits & ((1 << n) - 1)
        self.bits >>= n
        self.width -= n
        return result


def distribution(source, max_log, max_symbol):
    bits = _ForwardBits(source)
    log = bits.read(4) + 5
    if log > max_log:
        raise ValueError("invalid Zstandard table size")
    left = 1 << log
    counts = []
    while left:
        # A truncated binary code uses one fewer bit below the cutoff.
        width = (left + 1).bit_length() - 1
        cutoff = (2 << width) - left - 2
        value = bits.read(width)
        if value >= cutoff and bits.read(1):
            value += (1 << width) - cutoff
        counts.append(value - 1)
        left -= abs(value - 1)
        if value == 1:
            repeat = 3
            while repeat == 3 and len(counts) <= max_symbol:
                repeat = bits.read(2)
                counts.extend([0] * repeat)
        if len(counts) > max_symbol + 1 or left < 0:
            raise ValueError("invalid Zstandard distribution")
    return _table(log, counts)


def _weights(data):
    source = Reader(data)
    log, table = distribution(source, 6, 11)
    bits = ReverseBits(data[source.pos :])
    states = [bits.read(log), bits.read(log)]
    weights = []
    turn = 0
    while len(weights) < 255:
        symbol, width, base = table[states[turn]]
        weights.append(symbol)
        if width > bits.left:
            weights.append(table[states[1 - turn]][0])
            return weights
        states[turn] = base + bits.read(width)
        turn = 1 - turn
    raise ValueError("too many Zstandard weights")


def huffman_table(source):
    header = source.byte()
    if header < 128:
        weights = _weights(source.take(header))
    else:
        count = header - 127
        weights = []
        for byte in source.take((count + 1) // 2):
            weights.extend([byte >> 4, byte & 15])
        weights = weights[:count]

    # The missing final weight must complete a power-of-two prefix table.
    total = sum(1 << (w - 1) for w in weights if w)
    log = total.bit_length()
    missing = (1 << log) - total
    if not 1 <= log <= 11 or missing & (missing - 1) or len(weights) > 255:
        raise ValueError("invalid Zstandard Huffman weights")
    weights.append(missing.bit_length())
    rows = []
    for weight in range(1, log + 1):
        for symbol, w in enumerate(weights):
            if w == weight:
                rows.extend([(symbol, log + 1 - w)] * (1 << (w - 1)))
    return log, rows


def huffman(source, count, four, tree):
    if tree is None or count > 131072:
        raise ValueError("invalid Zstandard Huffman literals")
    log, table = tree
    lengths = [source.uint(2) for _ in range(3)] if four else []
    lengths.append(source.end - source.pos - sum(lengths))
    out = buffer()
    part = (count + 3) // 4
    for i, size in enumerate(lengths):
        bits = ReverseBits(source.take(size))
        n = part if i < len(lengths) - 1 else count - len(out)
        bits.literals(out, n, log, table)
    if len(out) != count:
        raise ValueError("invalid Zstandard literal count")
    return bytes(out)
