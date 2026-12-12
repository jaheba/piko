"""Position validation shared by eager indexing and expressions."""


def _position(index: int, size: int) -> int:
    if type(index) is not int:
        raise TypeError("indices must be integers")
    if not -size <= index < size:
        raise IndexError(f"index {index} is out of bounds for length {size}")
    return index % size


def _gather_positions(indices, size, null_on_oob):
    if not isinstance(null_on_oob, bool):
        raise TypeError("null_on_oob must be a bool")
    if isinstance(indices, slice):
        return indices
    if type(indices) is int:
        indices = (indices,)
    if not isinstance(indices, (list, tuple, range)):
        raise TypeError("gather expects an integer or a sequence of indices")

    positions = []
    for index in indices:
        if index is None:
            positions.append(None)
        else:
            try:
                positions.append(_position(index, size))
            except IndexError:
                if not null_on_oob:
                    raise
                positions.append(None)
    return positions


def _gather_values(values, positions):
    if isinstance(positions, slice):
        return values[positions]
    return [None if index is None else values[index] for index in positions]


def _stride(n, offset):
    if type(n) is not int or n <= 0:
        raise ValueError("gather_every requires a positive integer step")
    if type(offset) is not int or offset < 0:
        raise ValueError("gather_every requires a non-negative integer offset")
    return slice(offset, None, n)
