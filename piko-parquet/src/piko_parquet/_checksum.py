"""Low 32 bits of unseeded XXH64 for optional Zstandard frame checksums."""

from piko_parquet._compact import Reader

_MASK = (1 << 64) - 1
_P1 = 0x9E3779B185EBCA87
_P2 = 0xC2B2AE3D27D4EB4F
_P3 = 0x165667B19E3779F9
_P4 = 0x85EBCA77C2B2AE63
_P5 = 0x27D4EB2F165667C5


def _rotate(value, bits):
    value &= _MASK
    return ((value << bits) & _MASK) | (value >> (64 - bits))


def _round(acc, word):
    return (_rotate(acc + word * _P2, 31) * _P1) & _MASK


def checksum(data):
    source = Reader(data)
    if len(data) < 32:
        acc = _P5
    else:
        lanes = [_P1 + _P2, _P2, 0, -_P1]
        while source.pos + 32 <= source.end:
            for i in range(4):
                lanes[i] = _round(lanes[i], source.uint(8))
        acc = sum(
            _rotate(lane, bits) for lane, bits in zip(lanes, (1, 7, 12, 18))
        )
        for lane in lanes:
            acc = ((acc ^ _round(0, lane)) * _P1 + _P4) & _MASK

    acc = (acc + len(data)) & _MASK
    while source.pos + 8 <= source.end:
        acc = _rotate(acc ^ _round(0, source.uint(8)), 27) * _P1 + _P4
    if source.pos + 4 <= source.end:
        acc = _rotate(acc ^ (source.uint(4) * _P1), 23) * _P2 + _P3
    while source.pos < source.end:
        acc = _rotate(acc ^ (source.byte() * _P5), 11) * _P1

    acc &= _MASK
    acc = ((acc ^ (acc >> 33)) * _P2) & _MASK
    acc = ((acc ^ (acc >> 29)) * _P3) & _MASK
    return (acc ^ (acc >> 32)) & 0xFFFFFFFF
