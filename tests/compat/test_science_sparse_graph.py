"""Cross-check graph conversion, traversal and components."""

import numpy as np
import pytest
from piko.science import sparse
from piko.science.sparse import csgraph as graph
from scipy import sparse as sp
from scipy.sparse import csgraph as ref

from piko import np as pnp

ADJ = np.array(
    [
        [0, 1, 2, 0, 0],
        [4, 0, 0, 0, 0],
        [0, 2, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0.0],
    ]
)
EDGES = ([0.0, 1.0, 3.0, 1.0, 5.0], ([0, 0, 1, 2, 3], [1, 2, 3, 3, 2]))


def equal(x, y):
    if sparse.issparse(x):
        assert x.nnz == y.nnz
        assert x.format == y.format
        x, y = x.toarray(), y.toarray()
    assert x.shape == y.shape
    assert x.dtype == str(y.dtype)
    np.testing.assert_array_equal(np.array(x.tolist()).reshape(y.shape), y)


def inputs(kind):
    if kind == "dense":
        return pnp.array(ADJ.tolist()), ADJ
    if kind == "zero":
        return sparse.csr_array(EDGES, shape=(5, 5)), sp.csr_array(
            EDGES, shape=(5, 5)
        )
    return sparse.coo_array(ADJ.tolist()).asformat(kind), sp.coo_array(
        ADJ
    ).asformat(kind)


@pytest.mark.parametrize("kind", ["dense", "coo", "csr", "csc", "zero"])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("start", [0, 1, 3, 4])
def test_walk(kind, directed, start):
    x, y = inputs(kind)
    for name in ("breadth_first", "depth_first"):
        f = getattr(graph, name + "_order")
        order, pred = f(x, start, directed)
        expected, prev = getattr(ref, name + "_order")(y, start, directed)
        equal(order, expected)
        equal(pred, prev)
        equal(f(x, start, directed, False), expected)
        tree = getattr(ref, name + "_tree")(y, start, directed)
        equal(getattr(graph, name + "_tree")(x, start, directed), tree)
        equal(graph.reconstruct_path(x, pred, directed), tree)


@pytest.mark.parametrize("kind", ["dense", "coo", "csr", "csc", "zero"])
def test_components(kind):
    x, y = inputs(kind)
    for directed in (True, False):
        for connection in ("weak", "strong"):
            n, labels = graph.connected_components(x, directed, connection)
            count, target = ref.connected_components(y, directed, connection)
            assert (
                n
                == count
                == graph.connected_components(x, directed, connection, False)
            )
            equal(labels, target)
    equal(graph.minimum_spanning_tree(x), ref.minimum_spanning_tree(y))


@pytest.mark.parametrize("null", [None, 0, 1.0, np.inf])
def test_convert(null):
    y = ADJ.copy()
    y[0] = [np.nan, np.inf, 1.0e-9, 1.0e-8, 1.1e-8]
    x = graph.csgraph_from_dense(y.tolist(), null_value=null)
    expected = ref.csgraph_from_dense(y, null_value=null)
    equal(x, expected)
    equal(
        graph.csgraph_to_dense(x, np.inf),
        ref.csgraph_to_dense(expected, np.inf),
    )


def test_long_path():
    n = 20000
    a = sparse.eye_array(n, k=1, format="csr")
    count, labels = graph.connected_components(a, connection="strong")
    assert count == n and labels[0] == n - 1 and labels[-1] == 0
    assert graph.connected_components(a, return_labels=False) == 1
    order, _ = graph.depth_first_order(a, 0)
    assert order.size == n and order[-1] == n - 1


def test_graph_errors():
    with pytest.raises(ValueError):
        graph.connected_components([[1, 2]])
    with pytest.raises(ValueError):
        graph.connected_components(ADJ.tolist(), connection="bad")
    with pytest.raises(IndexError):
        graph.depth_first_order(ADJ.tolist(), 5)
    with pytest.raises(ValueError):
        graph.reconstruct_path(ADJ.tolist(), [-9999, 3, 0, 0, 0])


@pytest.mark.parametrize("kind", ["dense", "coo", "csr", "zero"])
@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("indices", [None, 0, [1, 3], [[0, -1], [2, 1]], []])
def test_paths(kind, directed, unit, indices):
    x, y = inputs(kind)
    for method in ["auto", "BF", "D", "J", "FW"]:
        if method == "FW" and indices is not None:
            continue
        options = {
            "directed": directed,
            "unweighted": unit,
            "indices": indices,
            "method": method,
        }
        actual = graph.shortest_path(x, **options)
        # SciPy's Floyd-Warshall conversion requires compressed storage.
        expected = ref.shortest_path(
            y.tocsr() if kind == "coo" else y, **options
        )
        equal(actual, expected)
    for limit in [0.0, 1.5, np.inf]:
        for min_only in (True, False):
            options = {
                "indices": indices,
                "directed": directed,
                "unweighted": unit,
                "limit": limit,
                "min_only": min_only,
            }
            equal(graph.dijkstra(x, **options), ref.dijkstra(y, **options))


@pytest.mark.parametrize(
    "name",
    ["dijkstra", "shortest_path", "bellman_ford", "johnson", "floyd_warshall"],
)
def test_predecessors(name):
    x, y = inputs("zero")
    dist, pred = getattr(graph, name)(x, return_predecessors=True)
    desired, tree = getattr(ref, name)(y, return_predecessors=True)
    equal(dist, desired)
    equal(pred, tree)
    vals = graph.dijkstra(
        x, indices=[0, 3], min_only=True, return_predecessors=True
    )
    target = ref.dijkstra(
        y, indices=[0, 3], min_only=True, return_predecessors=True
    )
    for a, b in zip(vals, target, strict=True):
        equal(a, b)


@pytest.mark.parametrize(
    "name", ["shortest_path", "bellman_ford", "johnson", "floyd_warshall"]
)
def test_negative(name):
    a = np.array([[0, 1, -1, 0], [0, 0, -3, 1], [0, 0, 0, 1], [3, 0, 0, 0]])
    f = getattr(graph, name)
    equal(f(a.tolist()), getattr(ref, name)(a))
    a[-1, 0] = -1
    with pytest.raises(graph.NegativeCycleError):
        f(a.tolist())
    equal(
        f(a.tolist(), unweighted=True),
        getattr(ref, name)((a != 0).astype(float), unweighted=True),
    )


def test_path_errors():
    with pytest.raises(ValueError):
        graph.dijkstra([[0, -1], [0, 0]])
    with pytest.raises(ValueError):
        graph.shortest_path([[1]], method="FW", indices=0)
    with pytest.raises(ValueError):
        graph.dijkstra([[1]], limit=-1)
    with pytest.raises(IndexError):
        graph.dijkstra([[1]], indices=1)
    with pytest.raises(TypeError):
        graph.dijkstra([[1]], indices=0.5)


@pytest.mark.parametrize("kind", ["dense", "coo", "csr", "zero"])
@pytest.mark.parametrize("normed", [True, False])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("outgoing", [True, False])
def test_laplacian(kind, normed, symmetric, outgoing):
    x, y = inputs(kind)
    kw = {
        "normed": normed,
        "use_out_degree": outgoing,
        "symmetrized": symmetric,
    }
    a, d = graph.laplacian(x, return_diag=True, **kw)
    b, r = ref.laplacian(y, return_diag=True, **kw)
    if sparse.issparse(a):
        assert a.format == b.format == "coo"
        a, b = a.toarray(), b.toarray()
    np.testing.assert_allclose(a.tolist(), b)
    np.testing.assert_allclose(d.tolist(), r)
    v = pnp.arange(5, dtype=float)
    matrix = pnp.arange(15, dtype=float).reshape(5, 3)
    op = graph.laplacian(x, form="lo", **kw)
    f = graph.laplacian(x, form="function", **kw)
    for z in [v, matrix]:
        np.testing.assert_allclose(
            (op @ z).tolist(), b @ z.tolist(), atol=1.0e-13
        )
        np.testing.assert_allclose(
            (op.H @ z).tolist(), b.T @ z.tolist(), atol=1.0e-13
        )
        np.testing.assert_allclose(f(z).tolist(), b @ z.tolist(), atol=1.0e-13)


def test_laplacian_loops_and_types():
    a = [[4, 1, 1], [0, 2, 2], [0, 0, 0]]
    for normed in (True, False):
        x, d = graph.laplacian(a, normed=normed, return_diag=True)
        y, r = ref.laplacian(np.array(a), normed=normed, return_diag=True)
        np.testing.assert_allclose(x.tolist(), y)
        assert d.dtype == str(r.dtype) and x.dtype == str(y.dtype)
        op = graph.laplacian(sparse.csr_array(a), normed=normed, form="lo")
        np.testing.assert_allclose((op @ pnp.eye(3)).tolist(), y)
    with pytest.raises(ValueError):
        graph.laplacian(a, form="bad")


@pytest.mark.parametrize("sym", [True, False])
def test_ordering(sym):
    for matrix in [
        ADJ,
        np.eye(4),
        np.zeros((4, 4)),
        np.array([[1, 1, 1], [0, 2, 0], [0, 0, 1]]),
    ]:
        a = sparse.csr_array(matrix.tolist())
        b = sp.csr_array(matrix)
        actual = graph.reverse_cuthill_mckee(a, symmetric_mode=sym)
        expected = ref.reverse_cuthill_mckee(b, symmetric_mode=sym)
        equal(actual, expected)
