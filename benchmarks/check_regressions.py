"""Check join and window scaling and peak allocations on one runner."""

import tracemalloc
from functools import partial
from statistics import median
from timeit import repeat

from piko.science import interpolate, linalg, optimize, signal, sparse
from piko.science.cluster import hierarchy
from piko.science.spatial import KDTree

import piko as pk
from piko import np


def check_cross_join():
    left = pk.DataFrame({"a": range(400)})
    right = pk.DataFrame({"b": range(400)})
    tracemalloc.start()
    try:
        result = left.join(right, how="cross", maintain_order="right")
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.shape == (160_000, 2)
    print(f"Cross join used {peak:,} bytes at peak, {retained:,} retained")
    # Two output columns dominate retained memory. A pair table or two
    # temporary index columns would take at least as much space again.
    assert peak < 1.75 * retained, (
        "cross join allocated excess temporary memory"
    )


def elapsed(operation, width):
    return median(repeat(lambda: operation(width), number=3, repeat=5))


def check_window_scaling():
    values = pk.Series([float(i % 99) / 17 for i in range(12_000)])
    for name in ("rolling_sum", "rolling_mean", "rolling_std"):
        operation = getattr(values, name)

        narrow = elapsed(operation, 8)
        wide = elapsed(operation, 512)
        print(
            f"{name} with a 64× wider window took {wide / narrow:.2f}× as long"
        )
        # Compare on the same host. Leave headroom for scheduling noise while
        # catching repeated full-window scans as window width increases.
        assert wide < 6 * narrow, f"{name} runtime grew with window width"


def check_top_k_memory():
    n = 100_000
    frame = pk.DataFrame({"v": [(i * 37) % n for i in range(n)]})
    for name, run in (
        ("top_k", lambda: frame.top_k(10, by="v")),
        (
            "lazy sort/head",
            lambda: frame.lazy().sort("v", descending=True).head(10).collect(),
        ),
    ):
        tracemalloc.start()
        try:
            top = run()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert top["v"].to_list() == list(range(n - 1, n - 11, -1))
        print(f"{name} on {n:,} rows used {peak:,} bytes at peak")
        # A full row-index list alone would need at least one pointer per row.
        assert peak < 4 * n, f"{name} allocated indices for the whole table"


def check_csv_memory():
    """Fixed k and group count should bound memory as the input grows."""
    schema = {"k": pk.String, "n": pk.Int64, "ok": pk.Boolean}
    peaks = {}
    for size in (8_192, 131_072):
        block = b"A,1,true\nA,999,false\nB,5,true\nA,2,true\n"
        data = b"k,n,ok\n" + block * (size // 4) + b"Z,99,true\n"
        scan = pk.scan_csv(data, schema=schema).filter("ok")
        ranked = scan.sort("n", descending=True).head(10)
        grouped = scan.group_by("k", maintain_order=True).agg(
            low=pk.col("n").min(), high=pk.col("n").max()
        )
        shifted = (
            scan.select(
                "k", before=pk.col("n").shift(), after=pk.col("n").shift(-1)
            )
            .group_by("k", maintain_order=True)
            .agg(pk.col("before").first(), pk.col("after").last())
        )
        partitioned = (
            scan.select("k", prev=pk.col("n").shift(2).over("k"))
            .group_by("k", maintain_order=True)
            .agg(pk.col("prev").last())
        )
        for name, query, expected in (
            ("grouped shift", partitioned, [("A", 2), ("B", 5), ("Z", None)]),
            (
                "shifts",
                shifted,
                [("A", None, 99), ("B", 1, 2), ("Z", 2, None)],
            ),
            ("top-k", ranked, [("Z", 99, True)] + [("B", 5, True)] * 9),
            ("groups", grouped, [("A", 1, 2), ("B", 5, 5), ("Z", 99, 99)]),
        ):
            # Exclude the caller's input bytes from the measurement.
            tracemalloc.start()
            try:
                result = query.collect()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert result.rows() == expected
            print(f"CSV {name} on {size + 1:,} rows peaked at {peak:,} bytes")
            baseline = peaks.setdefault(name, peak)
            assert peak < 3 * baseline, (
                f"CSV {name} memory grew with input size"
            )


def check_predicate_join_scaling():
    for op, dtype in (
        ("eq", pk.Int64),
        ("gt", pk.Int64),
        ("eq", pk.UInt32),
        ("gt", pk.UInt32),
    ):
        samples = []
        for n in (500, 4_000):
            left = pk.DataFrame({"a": range(n)}, schema={"a": dtype})
            start = 0 if op == "eq" else n - 1
            right = pk.DataFrame({"b": range(start, start + n)})
            expr = getattr(pk.col("a"), op)(pk.col("b"))

            run = partial(left.join_where, right, expr)

            assert run().height == (n if op == "eq" else 0)
            samples.append(median(repeat(run, number=3, repeat=5)))
        ratio = samples[1] / samples[0]
        print(
            f"8× more rows on each side of {dtype}/Int64 {op} join took {ratio:.2f}× as long"
        )
        # A pairwise scan would examine 64 times as many pairs.
        assert ratio < 32, f"{op} join scanned the cross product"


def check_ndjson_memory():
    raw = b'{"group":"blue","n":5}\n' * 30_000
    tracemalloc.start()
    try:
        table = pk.read_ndjson(raw)
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert table.shape == (30_000, 2)
    print(f"NDJSON used {peak:,} bytes at peak, {retained:,} retained")
    # Retaining every decoded record dictionary costs more than the output columns.
    assert peak < 2 * retained, "NDJSON retained excess intermediate records"


def check_resampling_memory():
    # Keep input and output lengths fixed while changing the intermediate
    # sampling rate. Inserting zeros explicitly would cost millions of slots.
    x = np.arange(4096, dtype="float64")
    peaks = []
    for up in (8, 1024):
        tracemalloc.start()
        try:
            y = signal.upfirdn([1.0, 2.0, 3.0], x, up=up, down=up)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert y.tolist() == x.tolist()
        peaks.append(peak)
    print(
        f"128× higher intermediate rate used {peaks[1] / peaks[0]:.2f}× the memory"
    )
    assert peaks[1] < 4 * peaks[0], "Resampling allocated the upsampled vector"


def check_hessian_products():
    # A dense identity Hessian would need over 128 MiB of pointers.
    n = 4096

    def objective(x):
        values = x.tolist()
        return 0.5 * sum(v * v for v in values), values

    tracemalloc.start()
    try:
        fit = optimize.minimize(
            objective,
            [1.0] * n,
            method="trust-ncg",
            jac=True,
            hessp=lambda x, p: p,
            options={"initial_trust_radius": 128.0},
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert fit.success and fit.nit == 1 and fit.fun == 0 and fit.nhev == 1
    print(f"Trust-region CG used {peak / n:.1f} bytes per variable at peak")
    assert peak < 2048 * n, "Trust-region CG allocated a dense Hessian"


def check_limited_memory():
    # Six iterations fill the correction history. A dense inverse Hessian
    # would need over 128 MiB of pointers alone at this dimension.
    n = 4096

    def objective(x):
        values = x.tolist()
        gradient = [(i % 8 + 1) * v for i, v in enumerate(values)]
        return 0.5 * sum(a * b for a, b in zip(values, gradient)), gradient

    tracemalloc.start()
    try:
        fit = optimize.minimize(
            objective,
            [1.0] * n,
            jac=True,
            bounds=[(-0.5, 2.0)] * n,
            options={"maxiter": 6, "maxcor": 4},
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert fit.nit == 6 and fit.hess_inv.n_corrs == 4
    assert fit.fun < 0.1
    print(f"L-BFGS-B used {peak / n:.1f} bytes per variable at peak")
    assert peak < 4096 * n, "L-BFGS-B allocated excess workspace"


def check_sparse_workspace():
    # A pointer or accumulator for every logical column would cost at
    # least 8 MiB even though only two rows and columns are occupied.
    n = 2**20
    a = sparse.csr_array(([2.0, 3.0], ([0, 1], [n - 1, 2])), shape=(2, n))
    b = a.T
    tracemalloc.start()
    try:
        product = a @ b
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert product.diagonal().tolist() == [4.0, 9.0]
    print(
        f"Sparse product with {n:,} inner entries used {peak:,} bytes at peak"
    )
    assert peak < 256 * 1024, "Sparse multiplication allocated dense workspace"


def check_lsqr_workspace():
    n = 1024
    a = sparse.diags_array(
        [1.0] * 65, offsets=list(range(-32, 33)), shape=(n, n), format="csr"
    )
    b = np.ones(n)
    tracemalloc.start()
    try:
        result = sparse.linalg.lsqr(a, b, iter_lim=2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result[2] == 2
    print(f"LSQR used {peak / n:.1f} bytes per row at peak")
    assert peak < 768 * n, "LSQR copied the sparse transpose"


def check_exponential_workspace():
    # A full exponential would take at least 128 MiB at this size.
    n = 4096
    matrix = sparse.diags_array(
        [1.0, -2.0, 1.0], offsets=[-1, 0, 1], shape=(n, n), format="csr"
    )
    b = np.ones(n)
    tracemalloc.start()
    try:
        x = sparse.linalg.expm_multiply(matrix, b)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert abs(x[n // 2] - 1.0) < 1e-14 and 0 < x[0] < 1
    print(f"Exponential action used {peak / n:.1f} bytes per row at peak")
    assert peak < 1024 * n, "Exponential action allocated excess workspace"


def check_selected_eigenvectors():
    # A small spectral slice should store only the requested vectors.
    n = 2048
    diagonal = np.full(n, 2.0)
    off = np.full(n - 1, -1.0)
    tracemalloc.start()
    try:
        w, v = linalg.eigh_tridiagonal(
            diagonal, off, select="i", select_range=(0, 1)
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert v.shape == (n, 2) and 0 < w[0] < w[1] < 1e-5
    print(
        f"Two selected eigenvectors used {peak / n:.1f} bytes per row at peak"
    )
    assert peak < 1024 * n, "Eigensolver allocated a full basis"


def check_factor_workspace():
    n = 512
    a, b = np.eye(n), np.ones(n)
    for solve, factor in (
        (linalg.lu_solve, (a, np.arange(n))),
        (linalg.cho_solve, (a, False)),
    ):
        tracemalloc.start()
        try:
            x = solve(factor, b)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert x.tolist() == b.tolist()
        print(f"{solve.__name__} used {peak / n:.1f} bytes per row at peak")
        assert peak < 512 * n, "Solve copied the full factor"


def check_banded_workspace():
    # A packed three-diagonal solve should only need a handful of vectors.
    n = 4096
    bands = np.array([[-1.0] * n, [4.0] * n, [-1.0] * n])
    b = np.ones(n)
    tracemalloc.start()
    try:
        x = linalg.solve_banded((1, 1), bands, b)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert abs(x[n // 2] - 0.5) < 1e-14
    print(f"Tridiagonal solve used {peak / n:.1f} bytes per row at peak")
    assert peak < 512 * n, "Banded solve allocated excess workspace"


def check_linkage_workspace():
    # A packed pairwise matrix alone would cost over 4 MB for this input.
    n = 1024
    x = np.arange(2 * n, dtype="float64").reshape(n, 2)
    tracemalloc.start()
    try:
        tree = hierarchy.single(x)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert tree.shape == (n - 1, 4) and tree[-1, 3] == n
    print(f"Single linkage used {peak / n:.1f} bytes per observation at peak")
    assert peak < 1536 * n, "Single linkage allocated pairwise workspace"


def check_spline_workspace():
    x = np.arange(32768, dtype="float64")
    spline = interpolate.CubicSpline(x, x)
    linear = interpolate.interp1d(x, x)
    nearest = interpolate.interp1d(x, x, kind="nearest")
    tracemalloc.start()
    try:
        value = spline(123.25)
        slope = spline(123.25, nu=1)
        assert linear(123.25).item() == 123.25
        assert nearest(123.25).item() == 123.0
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert value.item() == 123.25 and slope.item() == 1
    print(f"Scalar interpolation queries used {peak:,} bytes at peak")
    assert peak < 65536, "Scalar queries copied interpolation data"


def check_spatial_search():
    # Keep the query batch fixed. A full distance scan grows in direct
    # proportion to the indexed data even for this one-dimensional grid.
    timings = []
    queries = np.arange(128, dtype="float64").reshape(128, 1) + 0.25
    for n in (1024, 32768):
        tree = KDTree(np.arange(n).reshape(n, 1))
        run = partial(tree.query, queries)
        distances, indices = run()
        assert indices.tolist() == list(range(128))
        assert distances.tolist() == [0.25] * 128
        timings.append(median(repeat(run, number=10, repeat=5)))
    ratio = timings[1] / timings[0]
    print(f"32× more indexed points took {ratio:.2f}× as long to query")
    assert ratio < 12, "Nearest-neighbor queries scanned the full index"


def check_prominence_scaling():
    # All peaks tie, so a separate window scan per peak costs O(n²).
    timings = []
    for n in (2048, 16384):
        x = np.asarray([0.0, 1.0] * (n // 2))
        run = partial(signal.find_peaks, x, prominence=0.5, wlen=n // 4)
        peaks, properties = run()
        assert peaks.size == n // 2 - 1
        assert properties["prominences"].min() == 1
        timings.append(median(repeat(run, number=3, repeat=5)))
    ratio = timings[1] / timings[0]
    print(f"8× more samples and a window 8× wider took {ratio:.2f}× as long")
    assert ratio < 32, "Prominence rescanned overlapping windows"


if __name__ == "__main__":
    check_spline_workspace()
    check_spatial_search()
    check_linkage_workspace()
    check_factor_workspace()
    check_banded_workspace()
    check_selected_eigenvectors()
    check_sparse_workspace()
    check_lsqr_workspace()
    check_exponential_workspace()
    check_limited_memory()
    check_hessian_products()
    check_resampling_memory()
    check_prominence_scaling()
    check_cross_join()
    check_window_scaling()
    check_top_k_memory()
    check_csv_memory()
    check_predicate_join_scaling()
    check_ndjson_memory()
