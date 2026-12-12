"""LZ77 matches shared by the LZ4 block and DEFLATE encoders."""

from piko.parquet._compact import Reader, buffer, little


def matches(data, window, limit, tail):
    result = []
    seen = {}
    start = pos = 0
    end = len(data) - tail
    # LZ4 requires the final match to start at least 12 bytes before EOF.
    while pos <= len(data) - (12 if tail else 4):
        key = data[pos : pos + 4]
        previous = seen.get(key)
        if len(seen) >= 65536:
            seen.clear()
        seen[key] = pos
        if previous is None or pos - previous > window:
            pos += 1
            continue
        length = 4
        while (
            length < limit
            and pos + length < end
            and data[previous + length] == data[pos + length]
        ):
            length += 1
        result.append((data[start:pos], pos - previous, length))
        pos += length
        start = pos
    result.append((data[start:], 0, 0))
    return result


def copy_match(out, distance, length, size):
    if not 0 < distance <= len(out) or len(out) + length > size:
        raise ValueError("invalid compressed match")
    start = len(out) - distance
    if length <= distance:
        out.extend(out[start : start + length])
    else:
        out.extend(
            (out[start:] * ((length + distance - 1) // distance))[:length]
        )


def _length(source, n):
    if n == 15:
        extra = 255
        while extra == 255:
            extra = source.byte()
            n += extra
    return n


def decompress(data, size):
    source = Reader(data)
    out = buffer()
    while source.pos < source.end:
        tag = source.byte()
        length = _length(source, tag >> 4)
        if len(out) + length > size:
            raise ValueError("invalid LZ4 literal length")
        out.extend(source.take(length))
        if source.pos == source.end:
            break
        distance = source.uint(2)
        copy_match(out, distance, 4 + _length(source, tag & 15), size)
    if len(out) != size:
        raise ValueError("invalid LZ4 page length")
    return bytes(out)


def _extra(n):
    if n < 15:
        return b""
    count, rest = divmod(n - 15, 255)
    return b"\xff" * count + bytes([rest])


def compress(data):
    parts = []
    for literals, distance, length in matches(data, 65535, len(data), 5):
        n = len(literals)
        tag = (min(n, 15) << 4) | min(max(length - 4, 0), 15)
        parts.append(bytes([tag]) + _extra(n) + literals)
        if length:
            parts.append(little(distance, 2) + _extra(length - 4))
    return b"".join(parts)
