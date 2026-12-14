"""Finite rotation groups and reduction under symmetry."""

import math
from itertools import permutations, product

from piko.np._array import _view
from piko.science.spatial import _quaternion as quat


def _tetrahedral():
    values = [tuple(float(i == j) for j in range(4)) for i in range(4)]
    for w, y, z in product((0.5, -0.5), (-0.5, 0.5), (-0.5, 0.5)):
        values.append((0.5, y, z, w))
    return values


def _octahedral():
    values = _tetrahedral()
    s = math.sqrt(0.5)
    for i in (0, 1, 2, -1, -2, -3):
        q = [0.0, 0.0, 0.0, s]
        q[i % 3] = s if i >= 0 else -s
        values.append(tuple(q))
    for k in range(3):
        for sign in (1, -1):
            x, y = [i for i in range(3) if i != k]
            q = [0.0] * 4
            q[x], q[y] = s * sign, s
            values.append(tuple(q))
    return values


def _icosahedral():
    # The binary icosahedral group is the vertex set of a 600-cell.
    # Include one representative of each antipodal pair.
    values = _tetrahedral()
    a, b = (math.sqrt(5) - 1) / 4, (math.sqrt(5) + 1) / 4
    base = (0.5, a, b, 0.0)
    extra = []
    for order in permutations(range(4)):
        inversions = sum(
            v > u for i, v in enumerate(order) for u in order[i + 1 :]
        )
        if inversions % 2:
            continue
        for sign1, sign2 in product((1, -1), repeat=2):
            signs = iter((1, sign1, sign2))
            extra.append(
                tuple(base[i] * next(signs) if i != 3 else 0.0 for i in order)
            )
    # Keep the conventional coordinate order, including sign choices.
    rank = {v: i for i, v in enumerate((0.5, a, b, -0.5, -a, -b, 0.0))}
    return values + sorted(
        extra, key=lambda q: tuple(map(rank.__getitem__, q))
    )


def group_values(group, axis):
    if group == "I":
        return _icosahedral()
    if group == "O":
        return _octahedral()
    if group == "T":
        return _tetrahedral()
    if len(group) < 2 or group[0] not in "CD" or not group[1:].isdigit():
        raise ValueError("Expected I, O, T, Cn or Dn")
    n = int(group[1:])
    if n < 1 or axis.upper() not in ("X", "Y", "Z"):
        raise ValueError("Expected a positive order and coordinate axis")
    k = "XYZ".index(axis.upper())
    values = []
    for i in range(n):
        angle = i * math.pi / n
        q = [0.0, 0.0, 0.0, math.cos(angle)]
        q[k] = math.sin(angle)
        values.append(tuple(q))
    if group[0] == "D":
        for i in range(n):
            angle = i * math.pi / n
            q = [0.0] * 4
            q[(k + 1) % 3] = math.cos(angle)
            q[(k + 2) % 3] = math.sin(angle)
            values.append(tuple(q))
    return values


def _elements(group):
    if group is None:
        return [quat.IDENTITY]
    if len(group.shape) != 1 or not len(group):
        raise ValueError("Expected a nonempty one-dimensional rotation group")
    return list(group._data._flat())


def reduce_group(rotations, left, right, return_indices):
    lgroup, rgroup = _elements(left), _elements(right)
    values, li, ri = [], [], []
    for q in rotations._data._flat():
        # Maximizing the absolute scalar part minimizes the rotation
        # angle. Form the full quaternion only for the winning pair.
        best = -1.0
        for i, lq in enumerate(lgroup):
            a, b, c, d = quat.product(lq, q)
            for j, (x, y, z, w) in enumerate(rgroup):
                score = abs(d * w - a * x - b * y - c * z)
                if score > best:
                    best, first, last = score, i, j
        values.append(
            quat.unit(
                quat.product(quat.product(lgroup[first], q), rgroup[last])
            )
        )
        li.append(first)
        ri.append(last)
    result = rotations._new(values, rotations.shape)
    if not return_indices:
        return result
    shape = rotations.shape or (1,)
    return (
        result,
        None if left is None else _view(li, shape, "int64"),
        None if right is None else _view(ri, shape, "int64"),
    )
