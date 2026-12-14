"""Connected components and integer label lookups."""

import operator
from itertools import product

from piko.np._array import _strides, _view
from piko.science._axis import real_array
from piko.science.ndimage._core import cast, target

from piko import np


def generate_binary_structure(rank, connectivity):
    """Generate a Boolean neighborhood with a specified grid connectivity."""
    rank = max(0, operator.index(rank))
    connectivity = max(1, operator.index(connectivity))
    shape = (3,) * rank
    data = [
        sum(map(abs, offset)) <= connectivity
        for offset in product((-1, 0, 1), repeat=rank)
    ]
    return _view(data, shape, "bool")


def _neighbors(shape, structure):
    strides = _strides(shape)
    if structure is None:
        # Face connectivity only needs the immediately preceding cell
        # along each axis. Avoid constructing a 3**ndim mask.
        return [
            (-stride, ((stride, n, 0),))
            for stride, n in zip(strides, shape)
            if n > 1
        ]
    mask = real_array(structure)
    if mask.ndim != len(shape):
        raise RuntimeError("Structure and input ranks must match")
    if any(n != 3 for n in mask.shape):
        raise ValueError("Structure dimensions must be equal to 3")
    use = list(map(bool, mask._flat()))
    if use != use[::-1]:
        raise ValueError("Structure must be centrosymmetric")
    neighbors = []
    for pos, active in zip(
        product((-1, 0, 1), repeat=len(shape)), use[: len(use) // 2]
    ):
        if not active:
            continue
        tests = tuple(
            (stride, n, 0 if step < 0 else n - 1)
            for stride, n, step in zip(strides, shape, pos)
            if step
        )
        neighbors.append((sum(i * s for i, s in zip(pos, strides)), tests))
    return neighbors


def _root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _scan2d(a, provisional, parent):
    # For default face connectivity only the left and upper pixels have
    # already been visited. Runs often reuse the same label without a find.
    width = a.shape[1]
    for i, foreground in enumerate(a._flat()):
        if not foreground:
            continue
        left = provisional[i - 1] if i % width else 0
        above = provisional[i - width] if i >= width else 0
        if left and above and left != above:
            first, second = _root(parent, left), _root(parent, above)
            if second < first:
                first, second = second, first
            parent[second] = first
            provisional[i] = first
        elif left or above:
            provisional[i] = left or above
        else:
            provisional[i] = len(parent)
            parent.append(len(parent))


def _scan(a, neighbors, provisional, parent):
    for i, foreground in enumerate(a._flat()):
        if not foreground:
            continue
        current = 0
        for delta, tests in neighbors:
            for stride, n, border in tests:
                if i // stride % n == border:
                    break
            else:
                other = provisional[i + delta]
                if not other or other == current:
                    continue
                other = _root(parent, other)
                if not current:
                    current = other
                elif current != other:
                    if current > other:
                        current, other = other, current
                    parent[other] = current
        if not current:
            current = len(parent)
            parent.append(current)
        provisional[i] = current


def _components(a, structure):
    # A first raster scan assigns provisional labels. Joining the higher
    # root to the lower one preserves first-occurrence order for the final
    # compact numbering, even when two large components merge late.
    provisional = [0] * a.size
    parent = [0]
    if a.ndim == 2 and structure is None:
        _scan2d(a, provisional, parent)
    else:
        _scan(a, _neighbors(a.shape, structure), provisional, parent)
    count = 0
    # All links point backwards. Each parent has already been remapped
    # by the time its children are visited.
    for i in range(1, len(parent)):
        if parent[i] == i:
            count += 1
            parent[i] = count
        else:
            parent[i] = parent[parent[i]]
    return list(map(parent.__getitem__, provisional)), count


def label(input, structure=None, output=None):
    """Label connected groups of nonzero samples in raster order."""
    data = real_array(input)
    dtype = target(data, output if output is not None else "int32")
    if dtype.kind not in "iuf":
        raise TypeError("Expected integer or floating-point labels")
    values, count = _components(data, structure)
    if dtype.kind in "iu":
        bits = 8 * dtype.itemsize - (dtype.kind == "i")
        if count >= 1 << bits:
            raise RuntimeError(
                "Insufficient bit-depth for requested output type"
            )
    elif dtype == "float32" and count > 2**24:
        raise RuntimeError("Insufficient precision for requested output type")
    result = (
        _view(values, data.shape, dtype)
        if dtype.kind in "iu"
        else cast(values, data.shape, dtype)
    )
    if isinstance(output, np.ndarray):
        output[...] = result
        return count
    return result, count


def find_objects(input, max_label=0):
    """Find a minimal bounding slice tuple for each positive integer label."""
    a = real_array(input)
    if a.dtype.kind not in "biu":
        raise TypeError("Expected integer labels")
    limit = operator.index(max_label)
    if not a.size and limit < 1:
        raise ValueError("Cannot infer the largest label of an empty array")
    boxes = {}
    strides = _strides(a.shape)
    for i, value in enumerate(a._flat()):
        if value <= 0 or (limit > 0 and value > limit):
            continue
        if value not in boxes:
            coord = [i // stride % n for n, stride in zip(a.shape, strides)]
            boxes[value] = coord, coord.copy()
        else:
            low, high = boxes[value]
            for j, (n, stride) in enumerate(zip(a.shape, strides)):
                v = i // stride % n
                if v < low[j]:
                    low[j] = v
                elif v > high[j]:
                    high[j] = v
    result = [None] * (limit if limit > 0 else max(boxes, default=0))
    for value, (low, high) in boxes.items():
        result[value - 1] = tuple(slice(a, b + 1) for a, b in zip(low, high))
    return result


def value_indices(arr, *, ignore_value=None):
    """Group coordinates by integer value without allocating the value range."""
    a = real_array(arr)
    if a.dtype.kind not in "iu":
        raise ValueError("Expected an integer array")
    strides = _strides(a.shape)
    groups = {}
    for i, value in enumerate(a._flat()):
        if value == ignore_value:
            continue
        if value not in groups:
            groups[value] = [[] for _ in strides]
        for col, n, stride in zip(groups[value], a.shape, strides):
            col.append(i // stride % n)
    return {
        key: tuple(_view(col, (len(col),), "int64") for col in groups[key])
        for key in sorted(groups)
    }
