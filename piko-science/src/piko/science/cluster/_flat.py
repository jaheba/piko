"""Cut a linkage tree and compare partitions of its observations."""

import math
from bisect import bisect_left

from piko.np._array import _view
from piko.science._axis import real_array
from piko.science.cluster._diagnostics import (
    _maximum,
    _statistics,
    inconsistent,
)
from piko.science.cluster._linkage import linkage
from piko.science.cluster._tree import _links


def _partition(rows, scores, threshold):
    n = len(rows) + 1
    labels = [0] * n
    current = 0
    stack = [(2 * n - 2, 0)]
    while stack:
        node, label = stack.pop()
        if not label and (node < n or scores[node - n] <= threshold):
            current += 1
            label = current
        if node < n:
            labels[node] = label
            continue
        a, b = rows[node - n][:2]
        # Number internal subtrees before the singleton children of a
        # split, using left-to-right order within each group.
        if a < n <= b:
            a, b = b, a
        stack.extend(((b, label), (a, label)))
    return _view(labels, (n,), "int32")


def fcluster(Z, t, criterion="inconsistent", depth=2, R=None, monocrit=None):
    """Cut a linkage tree using heights, inconsistency or monotone criteria."""
    rows = _links(Z)
    n = len(rows) + 1
    if criterion == "inconsistent":
        if R is None:
            R = inconsistent(Z, depth)
        stats = _statistics(R, n - 1)
        scores = _maximum(rows, [row[3] for row in stats])
    elif criterion in ("distance", "maxclust"):
        scores = _maximum(rows, [row[2] for row in rows])
    elif criterion in ("monocrit", "maxclust_monocrit"):
        if monocrit is None:
            raise ValueError("A monotone criterion is required")
        values = real_array(monocrit)
        if values.shape != (n - 1,) or not all(
            map(math.isfinite, values._flat())
        ):
            raise ValueError("Expected one finite criterion per merge")
        scores = list(values._flat())
        if _maximum(rows, scores.copy()) != scores:
            raise ValueError("Criterion values must be monotone up the tree")
    else:
        raise ValueError("Unknown flat cluster criterion")
    if criterion in ("maxclust", "maxclust_monocrit"):
        limit = max(1, int(t))
        if limit >= n:
            return _view(list(range(1, n + 1)), (n,), "int32")
        # Each qualifying merge removes exactly one cluster, since the
        # subtree scores cannot exceed their parent. Include tied scores.
        t = sorted(scores)[n - limit - 1]
    return _partition(rows, scores, float(t))


def fclusterdata(
    X,
    t,
    criterion="inconsistent",
    metric="euclidean",
    depth=2,
    method="single",
    R=None,
):
    """Build and cut a hierarchy from an observation matrix."""
    a = real_array(X)
    if a.ndim != 2:
        raise ValueError("Expected an observation matrix")
    return fcluster(linkage(a, method, metric), t, criterion, depth, R)


def _requests(values):
    a = real_array(values)
    if a.ndim > 1:
        raise ValueError("Expected a scalar or vector of cuts")
    return list(a._flat())


def cut_tree(Z, n_clusters=None, height=None):
    """Return one column of zero-based labels for each requested cut."""
    rows = _links(Z)
    n = len(rows) + 1
    if height is not None:
        if n_clusters is not None:
            raise ValueError("Specify cluster counts or heights, not both")
        heights = [row[2] for row in rows]
        if heights != sorted(heights):
            raise ValueError(
                "Height cuts require nondecreasing linkage distances"
            )
        cuts = [bisect_left(heights, x) for x in _requests(height)]
    elif n_clusters is not None:
        cuts = [min(n - 1, max(0, n - int(x))) for x in _requests(n_clusters)]
    else:
        cuts = list(range(n))
    if not cuts:
        return _view([], (n, 0), "int64")
    # Replay merges once, compressing paths at each requested snapshot.
    # Choosing the smaller root keeps labels in observation order.
    parent = list(range(n))
    roots = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    columns = [None] * len(cuts)
    previous = -1
    step = 0
    for j in sorted(range(len(cuts)), key=cuts.__getitem__):
        target = cuts[j]
        if target != previous:
            while step < target:
                a, b = rows[step][:2]
                u, v = roots[a], roots[b]
                if u > v:
                    u, v = v, u
                parent[v] = u
                roots.append(u)
                step += 1
            mapping = {}
            labels = []
            for i in range(n):
                root = find(i)
                labels.append(mapping.setdefault(root, len(mapping)))
            previous = target
        columns[j] = labels
    return _view(
        [v for row in zip(*columns) for v in row], (n, len(cuts)), "int64"
    )


def is_isomorphic(T1, T2):
    """Check that two label vectors encode the same partition."""
    left, right = real_array(T1), real_array(T2)
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("Expected two vectors of equal length")
    forward, backward = {}, {}
    for a, b in zip(left._flat(), right._flat()):
        if forward.setdefault(a, b) != b or backward.setdefault(b, a) != a:
            return False
    return True


def leaders(Z, T):
    """Find the tree roots of the flat clusters and their corresponding labels."""
    rows = _links(Z)
    n = len(rows) + 1
    t = real_array(T)
    if t.shape != (n,) or t.dtype.kind not in "iu":
        raise ValueError("Expected one integer label per observation")
    labels = list(t._flat())
    roots, groups = [], []
    # A mixed parent marks the end of each pure child subtree. Use
    # postorder traversal so the reported roots follow tree order.
    stack = [(2 * n - 2, False)]
    labels.extend([None] * (n - 1))
    while stack:
        i, done = stack.pop()
        a, b = rows[i - n][:2]
        if not done:
            stack.append((i, True))
            if b >= n:
                stack.append((b, False))
            if a >= n:
                stack.append((a, False))
            continue
        if labels[a] == labels[b]:
            labels[i] = labels[a]
        else:
            for j in (a, b):
                if labels[j] is not None:
                    roots.append(j)
                    groups.append(labels[j])
    if labels[-1] is not None:
        roots.append(2 * n - 2)
        groups.append(labels[-1])
    if len(set(groups)) != len(groups):
        raise ValueError("Labels do not describe disjoint subtrees")
    shape = (len(roots),)
    return _view(roots, shape, "int32"), _view(groups, shape, "int32")
