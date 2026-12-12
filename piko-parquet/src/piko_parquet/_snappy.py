"""Raw Snappy blocks. Parquet provides page boundaries instead of framing."""

from piko_parquet._compact import Reader, buffer, little, varint


def decompress(data, size):
    source = Reader(data)
    if source.varint() != size:
        raise ValueError("invalid Snappy page size")

    out = buffer()
    while source.pos < source.end:
        tag = source.byte()
        kind = tag & 3
        if kind == 0:
            length = tag >> 2
            if length >= 60:
                length = source.uint(length - 59)
            if len(out) + length + 1 > size:
                raise ValueError("invalid Snappy literal")
            out.extend(source.take(length + 1))
            continue

        if kind == 1:
            length = 4 + ((tag >> 2) & 7)
            offset = ((tag & 224) << 3) | source.byte()
        else:
            length = 1 + (tag >> 2)
            offset = source.uint(2 if kind == 2 else 4)

        if not 0 < offset <= len(out) or len(out) + length > size:
            raise ValueError("invalid Snappy copy")
        # A match can extend into the bytes it has just produced.
        for _ in range(length):
            out.append(out[-offset])

    if len(out) != size:
        raise ValueError("truncated Snappy page")
    return bytes(out)


def _literal(data):
    n = len(data) - 1
    if n < 60:
        return bytes([n << 2]) + data
    size = (n.bit_length() + 7) // 8
    return bytes([(59 + size) << 2]) + little(n, size) + data


def compress(data):
    parts = [varint(len(data))]
    matches = {}
    start = 0
    pos = 0
    while pos + 4 <= len(data):
        # Bound the match table even on long, incompressible string columns.
        if len(matches) >= 65536:
            matches.clear()
        key = data[pos : pos + 4]
        previous = matches.get(key)
        matches[key] = pos
        if previous is None or pos - previous > 65535:
            pos += 1
            continue

        if start < pos:
            parts.append(_literal(data[start:pos]))

        # Two-byte offsets support matches of up to 64 bytes per tag.
        length = 4
        while (
            length < 64
            and pos + length < len(data)
            and data[previous + length] == data[pos + length]
        ):
            length += 1
        parts.append(
            bytes([((length - 1) << 2) | 2]) + little(pos - previous, 2)
        )
        pos += length
        start = pos

    if start < len(data):
        parts.append(_literal(data[start:]))
    return b"".join(parts)
