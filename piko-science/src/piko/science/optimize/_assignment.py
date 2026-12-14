"""Rectangular assignment via shortest augmenting paths."""

import math
from itertools import batched

from piko.np._array import _view
from piko.science._axis import real_array


def _costs(matrix, maximize):
    width = matrix.shape[1]
    rows = []
    extreme = False
    for row in batched(matrix._flat(), width, strict=True):
        if maximize:
            row = tuple(-v for v in row)
        if any(math.isnan(v) or v == -math.inf for v in row):
            raise ValueError("matrix contains invalid numeric entries")
        if any(abs(v) > 1e300 and math.isfinite(v) for v in row):
            extreme = True
        rows.append(row)
    if extreme:
        # Keep reduced costs finite even when opposite signs span the full
        # floating-point range. All binary denominators are powers of two.
        denominator = max(
            v.as_integer_ratio()[1]
            for row in rows
            for v in row
            if math.isfinite(v)
        )

        def exact(v):
            if v == math.inf:
                return v
            a, b = v.as_integer_ratio()
            return a * (denominator // b)

        rows = [tuple(map(exact, row)) for row in rows]
    return rows


def _assign(costs):
    width = len(costs[0])
    owner = [-1] * width
    match = [-1] * len(costs)
    price = [0] * width
    predecessor = [-1] * width
    columns = range(width - 1, -1, -1)
    for root in range(len(costs)):
        distance = [math.inf] * width
        available = list(columns)
        visited = []
        row = root
        base = 0
        while True:
            costs_for_row = costs[row]
            best = math.inf
            # Prefer a free column on ties so constant matrices finish
            # each search after one row. Reverse order favors the diagonal.
            for index, col in enumerate(available):
                value = costs_for_row[col]
                if value != math.inf:
                    candidate = base + value - price[col]
                    if candidate < distance[col]:
                        distance[col] = candidate
                        predecessor[col] = row
                d = distance[col]
                if d < best or (d == best and owner[col] == -1):
                    best, chosen, position = d, col, index
            if best == math.inf:
                raise ValueError("cost matrix is infeasible")
            row = owner[chosen]
            if row == -1:
                break
            visited.append(chosen)
            available[position] = available[-1]
            available.pop()
            # Crossing a matched edge backwards cancels its reduced cost.
            base = best - (costs[row][chosen] - price[chosen])

        for col in visited:
            price[col] -= best - distance[col]
        while chosen != -1:
            row = predecessor[chosen]
            owner[chosen] = row
            match[row], chosen = chosen, match[row]
    return match


def linear_sum_assignment(cost_matrix, maximize=False):
    """Match the smaller side of a rectangular cost matrix at optimal cost."""
    matrix = real_array(cost_matrix)
    if matrix.ndim != 2:
        raise ValueError("expected a matrix")
    height, width = matrix.shape
    size = min(height, width)
    rows = list(range(size))
    if size == 0:
        cols = []
    elif height > width:
        match = _assign(_costs(matrix.T, maximize))
        cols = sorted(rows, key=match.__getitem__)
        rows = [match[i] for i in cols]
    else:
        cols = _assign(_costs(matrix, maximize))
    return _view(rows, (size,), "int64"), _view(cols, (size,), "int64")
