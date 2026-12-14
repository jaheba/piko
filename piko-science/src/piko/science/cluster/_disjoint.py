"""Incremental sets with path halving and constant-time list splicing."""


class DisjointSet:
    """Track connected subsets of hashable elements in insertion order."""

    def __init__(self, elements=None):
        """Initialize singleton subsets for distinct input elements."""
        self.n_subsets = 0
        self._indices = {}
        self._values = []
        self._parent = []
        self._size = []
        self._next = []
        if elements is not None:
            for x in elements:
                self.add(x)

    def __contains__(self, x):
        """Return whether x belongs to the collection."""
        return x in self._indices

    def __len__(self):
        """Count all registered elements."""
        return len(self._values)

    def __iter__(self):
        """Iterate over elements in insertion order."""
        return iter(self._indices)

    def add(self, x):
        """Insert a new element if absent."""
        if x not in self._indices:
            i = len(self)
            self._indices[x] = i
            self._values.append(x)
            self._parent.append(i)
            self._size.append(1)
            self._next.append(i)
            self.n_subsets += 1

    def _root(self, x):
        i = self._indices[x]
        p = self._parent
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def __getitem__(self, x):
        """Return the representative of the subset containing x."""
        return self._values[self._root(x)]

    def merge(self, x, y):
        """Join two subsets by size and return whether they were distinct."""
        i, j = self._root(x), self._root(y)
        if i == j:
            return False
        if self._size[i] < self._size[j] or (
            self._size[i] == self._size[j] and i > j
        ):
            i, j = j, i
        self._parent[j] = i
        self._size[i] += self._size[j]
        # Swapping successors joins the two circular member lists.
        self._next[i], self._next[j] = self._next[j], self._next[i]
        self.n_subsets -= 1
        return True

    def connected(self, x, y):
        """Test whether two elements share a representative."""
        return self._root(x) == self._root(y)

    def subset_size(self, x):
        """Return the number of elements in the subset containing x."""
        return self._size[self._root(x)]

    def subset(self, x):
        """Return a copy of the subset containing x."""
        start = i = self._indices[x]
        result = set()
        while True:
            result.add(self._values[i])
            i = self._next[i]
            if i == start:
                return result

    def subsets(self):
        """Return all disjoint subsets in first occurrence order."""
        groups = []
        seen = set()
        for x in self:
            if x not in seen:
                group = self.subset(x)
                groups.append(group)
                seen.update(group)
        return groups
