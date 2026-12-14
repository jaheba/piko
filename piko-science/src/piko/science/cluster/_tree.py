"""Validate and traverse binary linkage trees with explicit stacks."""

import math
import warnings
from functools import total_ordering
from itertools import pairwise

from piko.np._array import _view
from piko.science._axis import Vectors, floats, real_array
from piko.science.cluster._linkage import ClusterWarning
from piko.science.spatial.distance import num_obs_y


def _check(test, warning, throw, name):
    try:
        test()
    except (ValueError, TypeError) as err:
        message = f"{name}: {err}" if name else str(err)
        if throw:
            raise type(err)(message) from err
        if warning:
            warnings.warn(message, ClusterWarning, stacklevel=3)
        return False
    return True


def _links(Z, *, matlab=False):
    a = real_array(Z)
    width = 3 if matlab else 4
    if a.ndim != 2 or a.shape[1] != width or not a.shape[0]:
        raise ValueError(
            f"Expected a nonempty linkage matrix with {width} columns"
        )
    if not matlab and a.dtype != "float64":
        raise TypeError("Expected a float64 linkage matrix")
    n = a.shape[0] + 1
    # Positive entries are counts of active clusters. A consumed ID
    # cannot be reused or become the child of two different parents.
    active = [1] * n
    result = []
    for row in Vectors(a, 1):
        left, right, height = row[:3]
        if matlab:
            left -= 1
            right -= 1
        if not (
            0 <= left < len(active)
            and 0 <= right < len(active)
            and left == int(left)
            and right == int(right)
        ):
            raise ValueError("Invalid or not yet formed cluster index")
        i, j = int(left), int(right)
        if i == j or not active[i] or not active[j]:
            raise ValueError("A cluster cannot be merged twice")
        if height < 0 or not math.isfinite(height):
            raise ValueError("Expected a finite nonnegative height")
        size = active[i] + active[j]
        if not matlab and row[3] != size:
            raise ValueError("Inconsistent linkage count")
        active[i] = active[j] = 0
        active.append(size)
        result.append((i, j, float(height), size))
    return result


def is_valid_linkage(Z, warning=False, throw=False, name=None):
    """Check that merges form one binary tree with valid IDs and leaf counts."""
    return _check(lambda: _links(Z), warning, throw, name)


def num_obs_linkage(Z):
    """Count the original observations represented by a linkage matrix."""
    return len(_links(Z)) + 1


def correspond(Z, Y):
    """Check whether a linkage and condensed vector have the same size."""
    return num_obs_linkage(Z) == num_obs_y(Y)


def is_monotonic(Z):
    """Return whether linkage heights are nondecreasing in merge order."""
    rows = _links(Z)
    return all(a[2] <= b[2] for a, b in pairwise(rows))


def from_mlab_linkage(Z):
    """Convert one-based MATLAB linkage indices and reconstruct counts."""
    rows = _links(Z, matlab=True)
    return floats([float(v) for row in rows for v in row], (len(rows), 4))


def to_mlab_linkage(Z):
    """Convert to a three-column MATLAB linkage with one-based node IDs."""
    rows = _links(Z)
    return floats(
        [v for a, b, h, _ in rows for v in (a + 1.0, b + 1.0, h)],
        (len(rows), 3),
    )


@total_ordering
class ClusterNode:
    """One leaf or binary merge, ordered by merge distance."""

    def __init__(self, id, left=None, right=None, dist=0.0, count=1):
        """Create a node, deriving internal counts from its two children."""
        if (
            id < 0
            or dist < 0
            or count < 1
            or (left is None) != (right is None)
        ):
            raise ValueError("Expected a valid leaf or full binary node")
        self.id = id
        self.left = left
        self.right = right
        self.dist = dist
        self.count = count if left is None else left.count + right.count

    def __lt__(self, other):
        """Order cluster nodes by merge height."""
        if not isinstance(other, ClusterNode):
            return NotImplemented
        return self.dist < other.dist

    def __eq__(self, other):
        """Compare merge heights for equality."""
        if not isinstance(other, ClusterNode):
            return NotImplemented
        return self.dist == other.dist

    def get_id(self):
        """Return the node identifier."""
        return self.id

    def get_left(self):
        """Return the left child or None for a leaf."""
        return self.left

    def get_right(self):
        """Return the right child or None for a leaf."""
        return self.right

    def get_count(self):
        """Return the number of observations in this subtree."""
        return self.count

    def is_leaf(self):
        """Check whether the node has no children."""
        return self.left is None

    def pre_order(self, func=None):
        """Apply a function to the leaves from left to right, defaulting to IDs."""
        stack = [self]
        result = []
        while stack:
            node = stack.pop()
            if node.is_leaf():
                result.append(node.id if func is None else func(node))
            else:
                stack.extend((node.right, node.left))
        return result


def to_tree(Z, rd=False):
    """Construct a binary tree, optionally returning all nodes in ID order."""
    rows = _links(Z)
    n = len(rows) + 1
    nodes = [ClusterNode(i) for i in range(n)]
    for i, j, h, _ in rows:
        nodes.append(ClusterNode(len(nodes), nodes[i], nodes[j], h))
    return (nodes[-1], nodes) if rd else nodes[-1]


def _leaves(rows):
    n = len(rows) + 1
    stack = [2 * n - 2]
    while stack:
        i = stack.pop()
        if i < n:
            yield i
        else:
            left, right = rows[i - n][:2]
            stack.extend((right, left))


def leaves_list(Z):
    """Return observation IDs from the leftmost to the rightmost leaf."""
    rows = _links(Z)
    return _view(list(_leaves(rows)), (len(rows) + 1,), "int32")
