"""Raw Snappy blocks. Parquet provides page boundaries instead of framing."""

from piko_parquet._compact import Reader, buffer, little, varint


def decompress(data, size):
    source = Reader(data)
    if source.varint() != size:
        raise ValueError("invalid Snappy page size")

    out = buffer()
    pos = source.pos
    end = len(data)
    while pos < end:
        tag = data[pos]
        pos += 1
        kind = tag & 3
        if kind == 0:
            length = (tag >> 2) + 1
            if length > 60:
                source.pos = pos
                length = source.uint(length - 60) + 1
                pos = source.pos
            if len(out) + length > size or pos + length > end:
                raise ValueError("invalid Snappy literal")
            out.extend(data[pos : pos + length])
            pos += length
            continue

        if kind == 2:
            if pos + 2 > end:
                raise ValueError("truncated Snappy offset")
            length = 1 + (tag >> 2)
            offset = data[pos] | (data[pos + 1] << 8)
            pos += 2
        elif kind == 1:
            if pos == end:
                raise ValueError("truncated Snappy offset")
            length = 4 + ((tag >> 2) & 7)
            offset = ((tag & 224) << 3) | data[pos]
            pos += 1
        else:
            length = 1 + (tag >> 2)
            source.pos = pos
            offset = source.uint(4)
            pos = source.pos

        start = len(out) - offset
        if start < 0 or not offset or len(out) + length > size:
            raise ValueError("invalid Snappy copy")
        if length <= offset:
            out.extend(out[start : start + length])
        else:
            # Matches overlapping the output repeat the initial span.
            out.extend(
                (out[start:] * ((length + offset - 1) // offset))[:length]
            )

    if len(out) != size:
        raise ValueError("truncated Snappy page")
    return bytes(out)


_SHORT = [bytes([i << 2]) for i in range(60)]


def _literal(data):
    n = len(data) - 1
    if n < 60:
        return _SHORT[n] + data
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
        distance = pos - previous
        parts.append(
            bytes([((length - 1) << 2) | 2, distance & 255, distance >> 8])
        )
        pos += length
        start = pos

    if start < len(data):
        parts.append(_literal(data[start:]))
    return b"".join(parts)
