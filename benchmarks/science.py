"""Measure scientific kernels on Piko arrays with input setup excluded.

Size n is the workload parameter passed to cases(). Each kernel derives
its own dimensions from n, so timings are per call.
"""

import math
from functools import partial
from random import Random
from statistics import median
from timeit import repeat

from piko.science import (
    fft,
    integrate,
    interpolate,
    linalg,
    ndimage,
    optimize,
    signal,
    sparse,
    special,
    stats,
)
from piko.science.cluster import hierarchy, vq
from piko.science.spatial import KDTree, distance
from piko.science.spatial.transform import (
    RigidTransform,
    Rotation,
    RotationSpline,
)

from piko import np


def cases(n):
    rng = Random(42)
    x = np.asarray([rng.random() for _ in range(n)])
    y = np.asarray([rng.random() for _ in range(n)])
    periodic = np.asarray([0.0, 1.0] * (n // 2))
    knots = np.arange(n)
    spline = interpolate.CubicSpline(knots, y)
    bspline = interpolate.make_interp_spline(knots, y)
    yield "B-spline evaluation", partial(bspline, knots)
    fit_knots = [0.0] * 4 + list(range(8, n - 1, 8)) + [float(n - 1)] * 4
    yield (
        "B-spline QR",
        partial(interpolate.make_lsq_spline, knots, y, fit_knots),
    )
    yield "spline construction", partial(interpolate.CubicSpline, knots, y)
    yield "scalar spline", partial(spline, n / 2 + 0.25)
    yield "scalar spline derivative", partial(spline, n / 2 + 0.25, nu=1)
    yield "spline queries", partial(spline, x * n)
    rows = math.isqrt(n)
    matrix = x[: rows * rows].reshape(rows, rows) + np.eye(rows) * rows
    grid = interpolate.RegularGridInterpolator(
        (np.arange(rows), np.arange(rows)), matrix
    )
    yield (
        "bilinear interpolation",
        partial(grid, (x * (rows - 1), y * (rows - 1))),
    )
    right = y[:rows]
    factors = linalg.lu_factor(matrix)
    design = x.reshape(n // 8, 8)
    yield "singular values", partial(linalg.svd, design, compute_uv=False)
    yield "null space", partial(linalg.null_space, design)
    yield "least squares", partial(linalg.lstsq, design, y[: n // 8])
    yield "nonnegative fit", partial(optimize.nnls, design, y[: n // 8])
    yield "assignment", partial(optimize.linear_sum_assignment, matrix)
    bands = np.array([[-1.0] * n, [4.0] * n, [-1.0] * n])
    diagonal = sparse.diags_array(
        [-1.0, 4.0, -1.0], offsets=[-1, 0, 1], shape=(n, n)
    )
    csr = diagonal.tocsr()
    yield "DIA matvec", partial(diagonal.__matmul__, x)
    lu = sparse.linalg.splu(csr)
    yield "sparse LU", partial(sparse.linalg.splu, csr)
    yield "reuse sparse LU", partial(lu.solve, x)
    yield "CSR matvec", partial(csr.__matmul__, x)
    yield "exponential action", partial(sparse.linalg.expm_multiply, csr, y)
    yield "CSR product", partial(csr.__matmul__, csr)
    yield "conjugate gradient", partial(sparse.linalg.cg, csr, y)
    yield "tridiagonal solve", partial(linalg.solve_banded, (1, 1), bands, y)
    yield "Toeplitz product", partial(linalg.matmul_toeplitz, x, y)
    mask = matrix > 0.5
    yield "connected components", partial(ndimage.label, mask)
    yield (
        "Euclidean distance map",
        partial(ndimage.distance_transform_edt, mask),
    )
    yield "binary opening", partial(ndimage.binary_opening, mask)
    yield "image Gaussian", partial(ndimage.gaussian_filter, matrix, 2.0)
    yield "image rotation", partial(ndimage.rotate, matrix, 23.0)
    yield "image median", partial(ndimage.median_filter, matrix, 3)
    yield "moving maximum", partial(ndimage.maximum_filter1d, x, n // 4)
    symmetric = matrix + matrix.T
    yield "symmetric eigenvalues", partial(linalg.eigvalsh, symmetric)
    yield "symmetric eigensystem", partial(linalg.eigh, symmetric)
    yield "dense eigenvalues", partial(linalg.eigvals, matrix)
    yield "dense solve", partial(linalg.solve, matrix, right)
    q, r = linalg.qr(matrix)
    yield (
        "QR rank-one update",
        partial(linalg.qr_update, q, r, x[:rows], y[:rows]),
    )
    yield "reuse LU", partial(linalg.lu_solve, factors, right)
    points = x.reshape(n // 2, 2)
    vectors = x[: n // 3 * 3].reshape(-1, 3)
    turns = Rotation.from_rotvec(vectors)
    poses = RigidTransform.from_components(vectors, turns)
    yield "batched rotations", partial(turns.apply, vectors)
    yield "compose poses", partial(poses.__mul__, poses)
    path = RotationSpline(knots[:rows], turns[:rows])
    yield "spline angular rates", partial(path, x * (rows - 1), 1)
    tree = KDTree(points)
    yield "KDTree construction", partial(KDTree, points)
    yield "nearest neighbors", partial(tree.query, y.reshape(n // 2, 2))
    observations = x[: rows * 8].reshape(rows, 8)
    yield (
        "euclidean cdist",
        partial(distance.cdist, observations, observations),
    )
    yield (
        "cosine cdist",
        partial(distance.cdist, observations, observations, "cosine"),
    )
    yield "Ward linkage", partial(hierarchy.ward, observations)
    yield "vector quantization", partial(vq.vq, points, points[:64])
    flags = observations > 0.5
    yield "Jaccard pdist", partial(distance.pdist, flags, "jaccard")
    yield (
        "Mahalanobis pdist",
        partial(distance.pdist, observations, "mahalanobis"),
    )
    yield "resample 160/147", partial(signal.resample_poly, x, 160, 147)
    yield "cosine transform", partial(fft.dct, x)
    yield "real FFT", partial(fft.rfft, x)
    yield "ZoomFFT (256 bins)", partial(signal.ZoomFFT(n, [0.1, 0.2], 256), x)
    sos = np.asarray([[0.25, 0.5, 0.25, 1.0, -0.1, 0.1]] * 3)
    yield "SOS filter (3 sections)", partial(signal.sosfilt, sos, x)
    yield "STFT", partial(signal.stft, x)
    frames = signal.stft(x)[2]
    yield "inverse STFT", partial(signal.istft, frames)
    yield "Welch PSD", partial(signal.welch, x, nperseg=256)
    yield "convolution", partial(signal.convolve, x, y)
    yield "overlap-add", partial(signal.oaconvolve, x, y[:257])
    yield (
        "image convolution",
        partial(signal.convolve2d, matrix, matrix[:5, :5], "same"),
    )
    yield "softmax", partial(special.softmax, x)
    yield (
        "RK45 sample grid",
        partial(
            integrate.solve_ivp,
            lambda t, y: -y,
            (0.0, 1.0),
            [1.0],
            t_eval=knots / n,
        ),
    )
    yield "trapezoid", partial(integrate.trapezoid, x)
    yield "simpson", partial(integrate.simpson, x)
    yield (
        "Poisson sampling",
        partial(stats.poisson.rvs, 1e6, size=n, random_state=42),
    )
    yield "binomial quantiles", partial(stats.binom.ppf, x, 1_000_000, 0.4)
    yield "Smirnov inverse", partial(special.smirnovi, n, 0.2)
    yield "Kendall tau", partial(stats.kendalltau, x, y)
    yield "empirical distance", partial(stats.wasserstein_distance, x, y)
    kde = stats.gaussian_kde(x)
    yield "1D density, 512 queries", partial(kde, y[:512])
    yield (
        "bootstrap mean",
        partial(
            stats.bootstrap, (x[:rows],), np.mean, n_resamples=999, rng=42
        ),
    )
    yield "rankdata", partial(stats.rankdata, x)
    yield "zscore", partial(stats.zscore, x)
    yield "pearsonr", partial(stats.pearsonr, x, y)
    yield "linregress", partial(stats.linregress, x, y)
    yield "find_peaks", partial(signal.find_peaks, x)
    yield "peaks with widths", partial(signal.find_peaks, x, width=1)
    yield (
        "periodic prominence",
        partial(signal.find_peaks, periodic, prominence=0, wlen=n // 4),
    )
    yield "detrend", partial(signal.detrend, x)
    yield "savgol_filter", partial(signal.savgol_filter, x, 11, 3)


def main():
    print(f"{'operation':24} {'size n':>8} {'median ms':>12}")
    for n in (1024, 4096, 16384):
        for name, run in cases(n):
            run()
            elapsed = median(repeat(run, number=3, repeat=5)) / 3
            report(name, n, elapsed)
        size = 125 * (n // 128)
        run = partial(fft.fft, np.arange(size))
        run()
        report(
            "mixed radix FFT",
            size,
            median(repeat(run, number=3, repeat=5)) / 3,
        )


def report(name, n, elapsed):
    print(f"{name:24} {n:8} {elapsed * 1000:12.3f}")


if __name__ == "__main__":
    main()
