"""Multiple hypothesis testing."""

from piko.science._axis import Vectors, real_array


def false_discovery_control(ps, *, axis=0, method="bh"):
    """Adjust p-values by the Benjamini-Hochberg or Benjamini-Yekutieli method."""
    a = real_array(ps)
    if axis is None:
        a = a.reshape(-1)
        axis = 0
    if any(not 0 <= p <= 1 for p in a._flat()):
        raise ValueError("Expected p-values in the closed interval [0,1]")
    method = method.lower()
    if method not in ("bh", "by"):
        raise ValueError("Expected 'bh' or 'by'")
    if not a.ndim:
        return a.copy()
    vectors = Vectors(a, axis)
    n = vectors.length
    scale = n if method == "bh" else n * sum(1 / k for k in range(1, n + 1))

    def adjust(row):
        order = sorted(range(n), key=row.__getitem__)
        values = [0.0] * n
        best = 1.0
        for k in range(n, 0, -1):
            j = order[k - 1]
            best = min(best, row[j] * (scale / k))
            values[j] = best
        return values

    return vectors.transform(adjust)
