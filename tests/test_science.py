"""Numerical invariants and integration checks independent of SciPy."""

import math
import re
from pathlib import Path

import pytest
from piko.science import (
    fft,
    interpolate,
    linalg,
    optimize,
    signal,
    special,
    stats,
)
from piko.science.spatial import distance

import piko as pk
from piko import np


@pytest.mark.parametrize(
    "a,b,x,upper,expected",
    [
        (
            10000,
            34500000000,
            2.7252166265072523e-07,
            False,
            5.297113776805356e-10,
        ),
        (
            1000000000,
            10400000000,
            0.08771931149297582,
            True,
            0.4980016667028829,
        ),
        (
            2295000000000,
            120000000,
            0.9999477320478857,
            True,
            0.00019979764038802439,
        ),
    ],
)
def test_beta_concentrated_shapes(a, b, x, upper, expected):
    # Values from 55-digit quadrature of the standardized beta density.
    f = special.betaincc if upper else special.betainc
    assert f(a, b, x) == pytest.approx(expected, rel=5e-14, abs=0)


def test_inverse_beta_extreme_tails():
    # Verified by independent high-precision integration of the beta tails.
    x = special.betaincinv(
        16025.818028562568, 35.30114268133496, 3.324654979437461e-266
    )
    assert x == pytest.approx(0.9544035381135542, rel=1e-13)
    y = special.betainccinv(
        28.77342268675701, 3175.175611903, 6.4008604314194616e-276
    )
    assert y == pytest.approx(0.20969646220239568, rel=1e-13)


def test_gamma_invalid_probabilities():
    assert math.isnan(special.gammaincinv(0.001, -0.01))
    assert math.isnan(special.gammainccinv(0.001, 1.1))
    assert math.isnan(special.gammaincinv(0, 0.5))


def test_gamma_inverse_subnormal_probability():
    # Independently verified by evaluating both regularized gamma integrals
    # at 55 decimal digits, where rounding to a subnormal is immaterial.
    assert special.gammainccinv(0.5, 1e-323) == pytest.approx(
        739.8706474569543, rel=1e-14
    )
    assert special.gammaincinv(1000, 1e-323) == pytest.approx(
        218.4578177776802, rel=1e-14
    )


def test_gamma_large_shape_lower_tail():
    # Integrating the standardized gamma density independently avoids
    # a loss of precision in SciPy 1.18's lower tail at this scale.
    x = 1e9 - 4.608 * math.sqrt(1e9)
    assert special.gammainc(1e9, x) == pytest.approx(
        2.03071951360957e-6, rel=2e-13, abs=0
    )


@pytest.mark.parametrize("n", [3, 4, 10, 25, 52])
def test_binomial_probability_boundaries(n):
    distribution = stats.binom(n, 0.5)
    count = 0
    for k in range(n):
        count += math.comb(n, k)
        q = count / (1 << n)
        assert distribution.cdf(k) == q
        assert distribution.ppf(q) == k
        assert distribution.ppf(math.nextafter(q, 1.0)) == k + 1
        assert distribution.ppf(math.nextafter(q, 0.0)) == k


def test_binomial_rounded_jump():
    distribution = stats.binom(54, 0.5)
    assert distribution.ppf(distribution.cdf(32)) == 32


@pytest.mark.parametrize("size", [255, 256, 1009, 1024])
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
def test_orthonormal_trig_transforms(size, kind):
    x = [math.sin(0.13 * i) + math.cos(0.04 * i) for i in range(size)]
    for forward, inverse in ((fft.dct, fft.idct), (fft.dst, fft.idst)):
        transformed = forward(x, type=kind, norm="ortho")
        assert math.hypot(*transformed.tolist()) == pytest.approx(
            math.hypot(*x), rel=2e-13
        )
        assert inverse(
            transformed, type=kind, norm="ortho"
        ).tolist() == pytest.approx(x, abs=1e-12)


def test_sparse_polynomial_derivative_orders():
    y = interpolate.barycentric_interpolate(
        [-1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.5], der=[1000000, 2, 0, 2]
    )
    assert y.shape == (4, 2)
    assert y.ravel().tolist() == pytest.approx(
        [0.0, 0.0, 2.0, 2.0, 0.0, 0.25, 2.0, 2.0], abs=2e-15, rel=0
    )


def test_exponential_balancing():
    # A² = -I, so exp(A) = cos(1) I + sin(1) A, even at extreme scales.
    for scale in (1e8, 1e16, 1e100):
        a = [[0.0, scale], [-1 / scale, 0.0]]
        x, dx = linalg.expm_frechet(a, [[1.0, 0.0], [0.0, 1.0]])
        expected = [
            math.cos(1),
            scale * math.sin(1),
            -math.sin(1) / scale,
            math.cos(1),
        ]
        for actual in (x, dx, linalg.expm(a)):
            assert actual.ravel().tolist() == pytest.approx(
                expected, abs=0, rel=1e-13
            )


def test_triangular_close_eigenvalues():
    # Reference entries from a 55-digit matrix exponential.
    x = linalg.expm(
        [[3.0, 1e12, 0], [0.0, 3.000000001, -1e9], [0.0, 0.0, 3.0]]
    )
    assert x[0, 1] == pytest.approx(20085536933230.437, rel=1e-14)
    assert x[0, 2] == pytest.approx(-1.0042768464941424e22, rel=1e-14)


def test_frame_round_trip():
    frame = pk.DataFrame({"heat": [0, 2, 0, 1, 0, 5, 0]})
    peaks, info = signal.find_peaks(frame["heat"], prominence=2)
    assert peaks.tolist() == [1, 5]
    assert info["prominences"].tolist() == [2, 5]
    ranks = stats.rankdata(frame["heat"], method="dense")
    assert frame.with_columns(rank=ranks)["rank"].to_list() == [
        1,
        3,
        1,
        2,
        1,
        4,
        1,
    ]


def test_repeated_peak_windows():
    # A previous peak's optimal base can be just outside a clipped window.
    x = np.array([0, 5, 4, 5, 3, 5, 2, 5, 1, 5, 0])
    peaks, properties = signal.find_peaks(x, prominence=(None, None), wlen=7)
    assert peaks.tolist() == [1, 3, 5, 7, 9]
    assert properties["left_bases"].tolist() == [0, 0, 4, 6, 8]
    assert properties["right_bases"].tolist() == [4, 6, 8, 10, 10]
    assert properties["prominences"].tolist() == [2, 3, 2, 3, 4]


def test_plateau_midpoint_and_distance_ties():
    x = [0, 3, 3, 0, 3, 3, 0]
    peaks, props = signal.find_peaks(x, plateau_size=2, distance=4)
    assert peaks.tolist() == [4]
    assert props["left_edges"].tolist() == [4]
    assert props["right_edges"].tolist() == [5]


def test_polynomial_reproduction():
    grid = [i / 2 for i in range(-12, 13)]
    values = [x**3 - 2 * x + 1 for x in grid]
    first = signal.savgol_filter(values, 9, 3, deriv=1, delta=0.5)
    assert first.tolist() == pytest.approx(
        [3 * x**2 - 2 for x in grid], abs=1e-12
    )
    spline = interpolate.CubicSpline(grid, values)
    assert spline.integrate(-6, 6).item() == pytest.approx(12)
    assert spline(grid, 1).tolist() == pytest.approx(first.tolist(), abs=1e-12)


def test_scaling_invariance():
    a = [1.0, 2.0, -3.0, 5.0, 4.0]
    b = [-2.0, 4.0, 5.0, 1.0, 0.0]
    reference = stats.pearsonr(a, b)
    for k in (1e-200, 1e200):
        assert stats.pearsonr([k * v for v in a], b) == pytest.approx(
            reference
        )
    for k in (1e-100, 1e100):
        assert stats.kurtosis([k * v for v in a]) == pytest.approx(
            stats.kurtosis(a)
        )


@pytest.mark.parametrize("scale", [1e-250, 1e-160, 1e160, 1e250, 1e308])
def test_extreme_deviations(scale):
    values = [-scale, 0.0, scale]
    assert stats.zscore(values).tolist() == pytest.approx(
        [-math.sqrt(1.5), 0.0, math.sqrt(1.5)]
    )
    assert stats.sem(values) / scale == pytest.approx(1 / math.sqrt(3))
    assert stats.kurtosis(values) == pytest.approx(-1.5)


@pytest.mark.parametrize("factor", [1.7e308, 5e-324])
@pytest.mark.parametrize("equal_var", [False, True])
def test_extreme_ttests(factor, equal_var):
    x = [-1, 1, -1, 1]
    y = [-1, 1, 1, 1]
    a = [v * factor for v in x]
    b = [v * factor for v in y]
    assert stats.ttest_rel(a, b) == pytest.approx(stats.ttest_rel(x, y))
    for trim in (0, 0.25):
        result = stats.ttest_ind(a, b, equal_var=equal_var, trim=trim)
        ref = stats.ttest_ind(x, y, equal_var=equal_var, trim=trim)
        assert result == pytest.approx(ref)
        assert result.df == pytest.approx(ref.df)
    assert stats.ttest_ind_from_stats(
        -factor, factor, 5, factor, factor, 6, equal_var
    ) == pytest.approx(
        stats.ttest_ind_from_stats(-1, 1, 5, 1, 1, 6, equal_var)
    )


@pytest.mark.parametrize("offset", [2**53, -(2**54), 2.0**500])
def test_ttest_translation(offset):
    unit = math.ulp(float(offset))
    x = [0, 0, 1] * 20
    y = [0, -1, 0, 0] * 15
    a = [offset + v * unit for v in x]
    b = [offset + v * unit for v in y]
    expected = stats.ttest_1samp(x, 0)
    actual = stats.ttest_1samp(a, offset)
    assert actual == pytest.approx(expected)
    assert actual == pytest.approx(stats.ttest_rel(a, [offset] * len(a)))
    for equal_var in (True, False):
        for trim in (0, 0.1):
            opts = {"equal_var": equal_var, "trim": trim}
            result = stats.ttest_ind(a, b, **opts)
            ref = stats.ttest_ind(x, y, **opts)
            assert result == pytest.approx(ref)
            assert result.df == pytest.approx(ref.df)
            assert [
                v / unit for v in result.confidence_interval()
            ] == pytest.approx(ref.confidence_interval())


def test_trimmed_ttest_ignores_outliers_when_choosing_origin():
    base = 2**53
    x = [0, 0, 2] * 20
    y = [0] * 60
    result = stats.ttest_ind(
        [0] + [v + base for v in x], [0] + [base] * 60, trim=0.05
    )
    expected = stats.ttest_ind([-base] + x, [-base] + y, trim=0.05)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("factor", [1.0, 2.0**500, 2.0**-500])
def test_ttest_translates_interval_endpoints_after_adding_margin(factor):
    origin = 2**53 * factor
    x = [0, 0, 2] * 8
    shifted = [origin + v * factor for v in x]
    reference = stats.ttest_1samp(x, 0).confidence_interval()
    expected = tuple(origin + factor * v for v in reference)
    assert expected[0] != expected[1]
    result = stats.ttest_1samp(shifted, origin)
    assert result.confidence_interval() == expected
    # In a batch only the first slice is near the population mean.
    other = [v * factor for v in x]
    batch = stats.ttest_1samp([shifted, other], origin, axis=1)
    for endpoint, a, b in zip(
        batch.confidence_interval(), expected, reference
    ):
        assert endpoint[0] == a
        assert endpoint[1] / factor == pytest.approx(b)


def test_ttest_translation_preserves_mean_interval_and_distant_spread():
    a = [1000, 1002, 1004]
    centered = stats.ttest_1samp([0, 2, 4], 0).confidence_interval()
    interval = stats.ttest_1samp(a, 1000).confidence_interval()
    assert interval == pytest.approx([1000 + v for v in centered])
    assert math.isfinite(stats.ttest_1samp([1, 2, 3], 1e30).statistic)


def test_ttest_intervals_restore_units_per_axis():
    factors = [1.7e308, 1.0, 1e-305]
    data = [[-s, s, s, s] for s in factors]
    result = stats.ttest_1samp(data, 0, axis=1)
    bounds = result.confidence_interval(0.5)
    for endpoint in bounds:
        assert [x / s for x, s in zip(endpoint, factors)] == pytest.approx(
            [endpoint[1]] * 3
        )
    assert stats.ttest_1samp(data[0], -factors[0]) == pytest.approx(
        stats.ttest_1samp(data[1], -1)
    )


@pytest.mark.parametrize("factor", [1.7e308, 1e-310])
@pytest.mark.parametrize("x", [[-1.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, -1.0]])
def test_statistics_when_norm_is_outside_float_range(factor, x):
    huge = [v * factor for v in x]
    other = [-0.5, 0.25, 1.0, 0.25]
    assert stats.pearsonr(huge, huge).statistic == pytest.approx(1.0)
    assert stats.pearsonr(huge, other) == pytest.approx(
        stats.pearsonr(x, other)
    )
    assert stats.zscore(huge).tolist() == pytest.approx(
        stats.zscore(x).tolist()
    )
    assert stats.sem(huge) / factor == pytest.approx(stats.sem(x))
    assert stats.ttest_1samp(huge, 0).statistic == pytest.approx(
        stats.ttest_1samp(x, 0).statistic
    )
    assert stats.skew(huge) == pytest.approx(stats.skew(x))
    assert stats.kurtosis(huge) == pytest.approx(stats.kurtosis(x))
    summary = stats.describe(huge)
    assert summary.mean / factor == pytest.approx(stats.describe(x).mean)
    assert summary.skewness == pytest.approx(stats.skew(x))
    assert summary.kurtosis == pytest.approx(stats.kurtosis(x))
    fit = stats.linregress(huge, huge)
    assert fit.slope == pytest.approx(1.0)
    assert fit.intercept == fit.stderr == fit.intercept_stderr == 0
    fit = stats.linregress(x, [v * factor for v in other])
    expected = stats.linregress(x, other)
    assert fit.slope / factor == pytest.approx(expected.slope)
    assert fit.stderr / factor == pytest.approx(expected.stderr)
    assert fit.intercept_stderr / factor == pytest.approx(
        expected.intercept_stderr
    )


def test_distance_output_aliases_input():
    x = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert distance.cdist(x, x, out=x) is x
    assert x.tolist() == [[0.0, 5.0], [5.0, 0.0]]


def test_endpoint_and_failing_callback():
    result = optimize.root_scalar(math.sin, bracket=(0, 1))
    assert result.root == 0
    assert result.converged

    def fail(_):
        raise LookupError("measurement missing")

    with pytest.raises(LookupError, match="measurement missing"):
        optimize.brentq(fail, -1, 1)


def test_solvers_count_callbacks():
    calls = []

    def objective(x):
        calls.append(x)
        return (x - 0.1) ** 2

    result = optimize.minimize_scalar(objective, bounds=(-2, 2))
    assert result.nfev == len(calls)
    assert result.success and result.x == pytest.approx(0.1)
    assert all(-2 <= v <= 2 for v in calls)


def test_science_documentation():
    root = Path(__file__).resolve().parents[1]
    api = (root / "docs/api.md").read_text()
    section = api.split("## Scientific computing\n", 1)[1].split("\n## ", 1)[0]
    recipes = (
        (root / "docs/recipes.md")
        .read_text()
        .split("## Scientific computing on CPython\n", 1)[1]
    )
    for text in (
        section,
        recipes,
        (root / "piko-science/README.md").read_text(),
    ):
        examples = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
        assert examples
        for code in examples:
            exec(code, {})  # noqa: S102 - examples in the checked-in docs


def test_scale_moments_before_taking_powers():
    x = [-1e154, 1e154] * 2
    assert stats.moment(x, 2) == pytest.approx(1e308)
    assert stats.kstat(x, 2) == pytest.approx(4 / 3 * 1e308)
    assert stats.kstatvar(x, 1) == pytest.approx(1e308 / 3)
    assert stats.kstat(x, 3) == stats.moment(x, 3) == 0
    assert stats.moment(x, 4) == math.inf
    assert stats.kstat(x, 4) == -math.inf
    assert stats.moment(x, 7, center=0) == 0
    assert stats.moment(x, 8) == math.inf
    assert stats.moment([1.0, -1.0], 2000) == pytest.approx(1.0)
    assert stats.moment([2.0, -2.0], 2000) == math.inf
    assert stats.moment([1, 2, 4], 5, center=1) == pytest.approx(244 / 3)


def test_statistics_with_large_offset():
    # The exact mean is 2**45 + 1/3, which cannot be stored in a double.
    # All observations are exactly representable. Centering should retain
    # their small differences even when the mean rounds.
    x = [0.0, 0.0, 1.0]
    offset = [v + 2**45 for v in x]
    expected = [-1 / math.sqrt(2), -1 / math.sqrt(2), math.sqrt(2)]
    assert stats.zscore(offset).tolist() == pytest.approx(expected, abs=1e-14)
    assert stats.sem(offset) == pytest.approx(1 / 3, abs=1e-14)
    assert stats.skew(offset) == pytest.approx(1 / math.sqrt(2), abs=1e-14)
    assert stats.kurtosis(offset) == pytest.approx(-1.5, abs=1e-14)
    assert stats.linregress(offset, [0.0, 0.0, 7.0]).slope == pytest.approx(
        7.0, abs=1e-14
    )
    assert stats.pearsonr(offset, x).statistic == pytest.approx(1.0, abs=1e-14)
    missing = [*offset, math.nan]
    assert stats.zscore(missing, nan_policy="omit").tolist()[
        :3
    ] == pytest.approx(expected, abs=1e-14)


def test_transform_axis_required():
    for f in (signal.hilbert, signal.detrend, signal.welch):
        with pytest.raises(TypeError):
            f([1, 2, 3], axis=None)
    with pytest.raises(ValueError):
        signal.peak_widths([0, 1, 0], [1], prominence_data=([-1], [0], [2]))
