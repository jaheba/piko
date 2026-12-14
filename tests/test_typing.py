"""Type-check these calls against the installed wheels and exercise them in pytest."""

from io import BytesIO
from typing import assert_type

import piko.parquet as pq

import piko as pk
from piko import np, selectors


def test_frame_types() -> None:
    frame = pk.DataFrame({"n": [1, 2], "name": ["a", "b"]})
    column = assert_type(frame["n"], pk.Series)
    assert_type(column == 1, pk.Series)
    assert_type(pk.col("n") != 0, pk.Expr)
    assert_type(column[1:], pk.Series)
    assert_type(frame[:, "name"], pk.Series)
    assert_type(frame[["n"]], pk.DataFrame)
    assert_type(frame.to_dict()["n"], pk.Series)
    assert_type(pk.concat([column, column]), pk.Series)
    assert_type(pk.concat([frame, frame]), pk.DataFrame)
    assert_type(selectors.numeric() | selectors.string(), pk.Selector)

    label = (
        pk.when(pk.col("n") > 1).then(pk.lit("big")).otherwise(pk.lit("small"))
    )
    assert_type(label.str.to_uppercase(), pk.Expr)
    query = (
        frame.lazy()
        .with_columns(label=label)
        .group_by("label")
        .agg(pk.col("n").sum())
    )
    assert_type(query, pk.LazyFrame)
    assert_type(query.collect(), pk.DataFrame)


def test_array_types() -> None:
    a = assert_type(np.arange(6, dtype=np.float64).reshape(2, 3), np.ndarray)
    assert_type(a.dtype, np.dtype)
    assert_type(a.dtype.type, type)
    assert_type(np.float64(1).dtype, np.dtype)
    assert_type(a == 0, np.ndarray)
    assert_type(a.shape, tuple[int, ...])
    assert_type(a[:, 0], np.ndarray)
    assert_type(a.T + 1, np.ndarray)
    assert_type(np.maximum(a, 2), np.ndarray)
    assert_type(np.take(a, [0, 1]), np.ndarray)
    assert_type(np.where(a > 0, a, 0), np.ndarray)
    assert_type(np.sum(a, axis=0, keepdims=True), np.ndarray)
    assert_type(np.linalg.norm(a), np.floating)
    assert_type(np.ma.masked_invalid(a), np.ma.MaskedArray)
    rng = np.random.default_rng(42)
    assert_type(rng.normal(), float)
    assert_type(rng.normal(size=3), np.ndarray)
    assert_type(pk.from_numpy(a).to_numpy(), np.ndarray)
    assert_type(pk.Series(a.ravel()).to_numpy(), np.ndarray)


def test_parquet_types() -> None:
    frame = pk.DataFrame({"n": [1, 2]})
    data = assert_type(pq.write_parquet(frame, compression="zstd"), bytes)
    assert_type(frame.write_parquet(), bytes)
    assert_type(pq.write_parquet(frame, BytesIO()), None)
    assert_type(frame.write_parquet(BytesIO()), None)
    assert_type(pq.read_parquet(data), pk.DataFrame)
    assert_type(pk.read_parquet(data), pk.DataFrame)
    assert_type(pq.scan_parquet(data), pk.LazyFrame)


def test_science_types() -> None:
    from piko.science import signal, special, stats

    assert_type(special.ellipj(1, 0.5)[0], float | np.ndarray)
    assert_type(special.j0([0.0, 1.0]), float | np.ndarray)
    assert_type(special.i0e(700), float | np.ndarray)
    assert_type(special.comb(7, 3, exact=True), int)
    assert_type(special.factorial(40, exact=True), int)
    assert_type(special.digamma(1.0), float | np.ndarray)
    density = stats.gaussian_kde([-1, 0, 1])
    assert_type(density([0.0]), np.ndarray)
    assert_type(density.integrate_box([-1.0], [1.0]), float)
    model = stats.multivariate_normal([0, 1])
    assert_type(model.pdf([0.0, 1.0]), float | np.ndarray)
    assert_type(model.cdf([0.0, 1.0]), float | np.ndarray)

    samples = np.array([0, 2, 1, 3, 0])
    peaks, properties = signal.find_peaks(samples, prominence=1)
    assert_type(peaks, np.ndarray)
    assert_type(properties, dict[str, np.ndarray])
    assert_type(stats.rankdata(samples), np.ndarray)
    assert_type(stats.mode(samples).count, float | np.ndarray)
    assert_type(stats.ecdf(samples).cdf.evaluate(0.0), np.ndarray)
    assert_type(
        stats.ks_1samp(samples, stats.norm.cdf).statistic_location,
        float | np.ndarray,
    )
    assert_type(stats.chi2_contingency([[1, 2], [2, 3]]).dof, int)
    assert_type(
        stats.spearmanr(samples, samples).statistic, float | np.ndarray
    )
    assert_type(signal.lfilter([0.5], [1.0, -0.5], samples), np.ndarray)
    assert_type(
        signal.lfilter([0.5], [1.0, -0.5], samples, zi=[0.0]),
        tuple[np.ndarray, np.ndarray],
    )
    assert_type(signal.CZT(len(samples))(samples), np.ndarray)
    assert_type(signal.ZoomFFT(3, [0.0, 0.5]).points(), np.ndarray)
    assert_type(signal.zoom_fft(samples, 0.5), np.ndarray)
    assert_type(signal.czt(samples), np.ndarray)
    assert_type(signal.czt_points(3), np.ndarray)
    assert_type(signal.savgol_filter(samples, 3, 1), np.ndarray)


def test_science_submodules() -> None:
    from piko.science import interpolate, ndimage, optimize
    from piko.science.cluster import hierarchy, vq
    from piko.science.spatial import KDTree, distance
    from piko.science.spatial.transform import (
        RigidTransform,
        Rotation,
        RotationSpline,
        Slerp,
    )

    turns = Rotation.identity(2)
    path = RotationSpline([0, 1], turns)
    assert_type(path(0.2), Rotation)
    assert_type(path(0.2, order=2), np.ndarray)
    assert_type(Slerp([0, 1], turns)([0.4]), Rotation)
    assert_type(RigidTransform.from_rotation(turns).as_matrix(), np.ndarray)

    observations = np.array([[0, 0], [3, 4]])
    assert_type(distance.pdist(observations), np.ndarray)
    z = hierarchy.ward(observations)
    assert_type(hierarchy.to_tree(z).pre_order(), list[int])
    assert_type(
        vq.kmeans(observations, observations), tuple[np.ndarray, float]
    )
    tree = KDTree(observations)
    assert_type(tree.query_pairs(1.0), set[tuple[int, int]])
    assert_type(tree.query_pairs(1.0, output_type="ndarray"), np.ndarray)
    grid = interpolate.RegularGridInterpolator(([0, 1], [0, 2]), observations)
    assert_type(grid([[0.5, 1.0]]), np.ndarray)
    nearest = interpolate.NearestNDInterpolator(observations, [1, 2])
    assert_type(nearest([[0, 1]]), np.ndarray)
    curve = interpolate.CubicSpline([0, 1], observations)
    assert_type(curve(0.5), np.ndarray)
    assert_type(
        optimize.minimize(optimize.rosen, [-1.0, 1.0], jac=optimize.rosen_der),
        optimize.OptimizeResult,
    )
    assert_type(
        optimize.minimize(
            optimize.rosen,
            [-1.0, 1.0],
            method="trust-ncg",
            jac=optimize.rosen_der,
            hessp=optimize.rosen_hess_prod,
        ),
        optimize.OptimizeResult,
    )
    assert_type(optimize.nnls([[1.0]], [2.0]), tuple[np.ndarray, float])
    assert_type(
        optimize.linear_sum_assignment([[1.0]]), tuple[np.ndarray, np.ndarray]
    )
    assert_type(
        ndimage.gaussian_filter(observations, 1.0, output=np.float64),
        np.ndarray,
    )
    labels, _ = ndimage.label(observations)
    assert_type(labels, np.ndarray)
    assert_type(ndimage.distance_transform_edt(labels), np.ndarray)
    assert_type(
        ndimage.distance_transform_edt(labels, return_indices=True),
        tuple[np.ndarray, np.ndarray],
    )
    fit = optimize.least_squares(lambda x: x - 1, [0.0])
    assert_type(fit.x, np.ndarray)
    assert_type(fit.success, bool)
    assert_type(
        optimize.curve_fit(lambda x, m: m * x, [1, 2], [2, 4]),
        tuple[np.ndarray, np.ndarray],
    )
    assert_type(optimize.root(lambda x: x - 1, [0.0]), optimize.OptimizeResult)
    assert_type(optimize.fsolve(lambda x: x - 1, [0.0]), np.ndarray)
    assert_type(
        optimize.leastsq(lambda x: x - 1, [0.0]), tuple[np.ndarray, int]
    )
    result = optimize.root_scalar(lambda x: x * x - 2, bracket=(1, 2))
    assert_type(result.root, float)


def test_science_probabilities() -> None:
    from piko.science import integrate, special, stats

    trajectory = integrate.solve_ivp(
        lambda t, y: -y, (0.0, 1.0), [1.0], dense_output=True
    )
    assert_type(trajectory.success, bool)
    if trajectory.sol is not None:
        assert_type(trajectory.sol(0.5), np.ndarray)
    estimate, error = integrate.quad(lambda x: x * x, 0.0, 1.0)
    assert_type(estimate, float)
    assert_type(
        integrate.quad_vec(
            lambda x: np.array([x, x * x]), 0, 1, full_output=True
        )[2].success,
        bool,
    )
    assert_type(
        integrate.quad(lambda x: x * 1j, 0, 1, complex_func=True),
        tuple[complex, complex],
    )
    assert_type(
        integrate.dblquad(lambda y, x: x + y, 0, 1, 0, 1), tuple[float, float]
    )
    assert_type(
        integrate.tplquad(lambda z, y, x: z * x + y, 0, 1, 0, 1, 0, 1),
        tuple[float, float],
    )
    assert_type(
        integrate.nquad(lambda x: x, [(0.0, 1.0)], full_output=True)[2],
        dict[str, int],
    )
    assert_type(error, float)
    assert_type(special.softmax([1.0, 2.0]), np.ndarray)
    interval = stats.bootstrap(
        ([1.0, 2.0, 3.0, 5.0],), np.mean, n_resamples=51, rng=3
    )
    assert_type(interval.bootstrap_distribution, np.ndarray)
    assert_type(
        stats.permutation_test(
            ([1.0, 2.0, 3.0],), np.mean, permutation_type="samples"
        ).null_distribution,
        np.ndarray,
    )
    assert_type(stats.binom(10, 0.2).pmf(2), float | np.ndarray)
    assert_type(stats.poisson(mu=2.0).cdf(3), float | np.ndarray)
    assert_type(stats.f(dfn=2, dfd=10).sf(5), float | np.ndarray)
    assert_type(stats.beta(2, 4).pdf(0.5), float | np.ndarray)
    assert_type(stats.chi2(3).ppf(0.95), float | np.ndarray)
    assert_type(stats.lognorm(s=0.5).ppf(0.9), float | np.ndarray)
    assert_type(
        stats.norm.rvs(size=(1, 3), random_state=7), float | np.ndarray
    )
    assert_type(stats.poisson(1).rvs(size=2), int | np.ndarray)
    assert_type(stats.uniform(scale=3).sf(1), float | np.ndarray)
    assert_type(stats.norm(loc=1.0).cdf(2.0), float | np.ndarray)
    assert_type(stats.ttest_1samp([1, 2, 3], 0).df, float | np.ndarray)


def test_science_linalg_types() -> None:
    from piko.science import linalg

    a = [[3.0, 1.0], [1.0, 2.0]]
    lu = assert_type(linalg.lu_factor(a), tuple[np.ndarray, np.ndarray])
    assert_type(linalg.lu_solve(lu, [1.0, 2.0]), np.ndarray)
    assert_type(
        linalg.eig(a, left=True), tuple[np.ndarray, np.ndarray, np.ndarray]
    )
    assert_type(linalg.eig(a, right=False), np.ndarray)
    assert_type(linalg.eigvals(a), np.ndarray)
    assert_type(
        linalg.eigh_tridiagonal([2.0, 2.0], [1.0]),
        tuple[np.ndarray, np.ndarray],
    )
    assert_type(linalg.eigvalsh_tridiagonal([2.0, 2.0], [1.0]), np.ndarray)
    assert_type(linalg.svdvals(a), np.ndarray)
    assert_type(linalg.pinv(a, return_rank=True), tuple[np.ndarray, int])
    assert_type(
        linalg.qr(a, pivoting=True), tuple[np.ndarray, np.ndarray, np.ndarray]
    )
    q, r = linalg.qr(a)
    assert_type(
        linalg.qr_update(q, r, [1, 0], [1, 1]), tuple[np.ndarray, np.ndarray]
    )
    assert_type(linalg.lstsq(a, [1.0, 2.0])[0], np.ndarray)
    assert_type(linalg.cholesky(a), np.ndarray)


def test_spline_types() -> None:
    from piko.science import interpolate, sparse

    x = np.arange(8, dtype=float)
    curve = assert_type(
        interpolate.make_interp_spline(x, x), interpolate.BSpline
    )
    assert_type(curve.derivative(), interpolate.BSpline)
    assert_type(curve.design_matrix(x, curve.t, curve.k), sparse.csr_array)
    assert_type(interpolate.make_smoothing_spline(x, x), interpolate.BSpline)


def test_sparse_types() -> None:
    from piko.science import sparse
    from piko.science.sparse import linalg

    a = sparse.diags_array([-1.0, 4.0, -1.0], offsets=[-1, 0, 1], shape=(8, 8))
    assert_type(a.tocsr(), sparse.csr_array)
    factors = assert_type(linalg.splu(a), linalg.SuperLU)
    assert_type(factors.L, sparse.csc_array)
    assert_type(linalg.spsolve(a, np.ones(8)), np.ndarray)
    assert_type(a.toarray(), np.ndarray)
    op = assert_type(linalg.aslinearoperator(a), linalg.LinearOperator)
    assert_type(linalg.cg(op, np.ones(8)), tuple[np.ndarray, int])
    assert_type(linalg.expm_multiply(op, np.ones(8), 0, 1, 10), np.ndarray)
    assert_type(linalg.lsqr(a, np.ones(8))[0], np.ndarray)
    assert_type(op @ np.ones(8), np.ndarray)
    assert_type(op.H @ op, linalg.LinearOperator)
    assert_type(sparse.csgraph.connected_components(a), tuple[int, np.ndarray])
    assert_type(
        sparse.csgraph.dijkstra(a, indices=0, unweighted=True), np.ndarray
    )


def test_science_frequency_types() -> None:
    from piko.science import fft, signal

    spectrum = assert_type(fft.rfft([1, 0, -1, 0]), np.ndarray)
    assert_type(fft.irfft(spectrum), np.ndarray)
    assert_type(fft.dctn([[1, 2]], type=4), np.ndarray)
    assert_type(signal.iirdesign(0.1, 0.2, 1, 40, output="sos"), np.ndarray)
    assert_type(signal.cheby2(2, 30, 0.2, output="sos"), np.ndarray)
    assert_type(signal.iirfilter(3, [0.1, 0.5], output="sos"), np.ndarray)
    assert_type(signal.zpk2sos(*signal.cheb1ap(2, 1), analog=True), np.ndarray)
    sos = assert_type(signal.butter(3, 0.4, output="sos"), np.ndarray)
    assert_type(signal.freqz_sos(sos), tuple[np.ndarray, np.ndarray])
    assert_type(signal.sosfilt(sos, spectrum), np.ndarray)
    assert_type(signal.convolve([1, 2, 3], [2, 1]), np.ndarray)
