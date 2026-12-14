"""Euclidean transforms and connected component measurements."""

import numpy
import pytest
from piko.science import ndimage
from scipy import ndimage as reference

from piko import np


@pytest.mark.parametrize(
    "shape", [(1,), (20,), (4, 8), (5, 7, 9), (3, 1, 7, 4)]
)
@pytest.mark.parametrize("sampling", [None, 2.5, "axis"])
def test_distances(shape, sampling):
    rng = numpy.random.default_rng(42)
    if sampling == "axis":
        sampling = tuple(0.5 * (i + 1) for i in range(len(shape)))
    for fraction in (0.0, 0.2, 0.9, 1.0):
        x = rng.random(shape) < fraction
        data = np.array(x.tolist())[::-1]
        dist, sites = ndimage.distance_transform_edt(
            data, sampling, return_indices=True
        )
        expected, locations = reference.distance_transform_edt(
            x[::-1], sampling, return_indices=True
        )
        assert dist.dtype == "float64"
        assert sites.dtype == "int32"
        assert sites.shape == (len(shape),) + shape
        numpy.testing.assert_allclose(dist.tolist(), expected)
        numpy.testing.assert_array_equal(sites.tolist(), locations)
        assert (
            ndimage.distance_transform_edt(
                data, sampling, False, True
            ).tolist()
            == sites.tolist()
        )
        assert (
            ndimage.distance_transform_edt(data, sampling).tolist()
            == dist.tolist()
        )


def test_close_distance_tie():
    x = [[1, 0], [1, 1], [1, 1], [0, 1]]
    dist, sites = ndimage.distance_transform_edt(
        x, (0.1, 0.3), return_indices=True
    )
    assert dist[0, 0] == 0.3
    assert sites[:, 0, 0].tolist() == [0, 1]


def test_supplied_arrays():
    x = [[1, 1, 0], [0, 1, 1]]
    dist = np.zeros((3, 2)).T
    sites = np.zeros((2, 2, 3), dtype="int32")[:, :, ::-1]
    result = ndimage.distance_transform_edt(
        x, return_indices=True, distances=dist, indices=sites
    )
    assert result is None
    d, i = reference.distance_transform_edt(x, return_indices=True)
    numpy.testing.assert_allclose(dist.tolist(), d)
    numpy.testing.assert_array_equal(sites.tolist(), i)
    assert (
        ndimage.distance_transform_edt(
            x, return_indices=True, indices=sites
        ).tolist()
        == dist.tolist()
    )
    assert (
        ndimage.distance_transform_edt(
            x, return_indices=True, distances=dist
        ).tolist()
        == sites.tolist()
    )


def test_distance_errors():
    for opts in (
        {"return_distances": False},
        {"distances": np.zeros(2, dtype="int32")},
        {"indices": np.zeros((1, 2), dtype="int32")},
        {"sampling": [1, 2]},
    ):
        with pytest.raises(RuntimeError):
            ndimage.distance_transform_edt([0, 1], **opts)


@pytest.mark.parametrize("scale", [1e-250, 1e250])
def test_extreme_sampling(scale):
    dist = ndimage.distance_transform_edt(
        [[0, 1], [1, 1]], (3 * scale, 4 * scale)
    )
    assert dist[1, 1] / scale == pytest.approx(5.0)


@pytest.mark.parametrize(
    "shape", [(50,), (12, 16), (4, 1, 7), (7, 4, 8), (2, 3, 5, 4)]
)
@pytest.mark.parametrize("connection", [None, 1, 2, 4])
def test_components(shape, connection):
    rng = numpy.random.default_rng(42)
    if connection is None:
        structure = None
    else:
        mask = ndimage.generate_binary_structure(len(shape), connection)
        assert mask.dtype == "bool"
        structure = mask.tolist()
        assert (
            structure
            == reference.generate_binary_structure(
                len(shape), connection
            ).tolist()
        )
    for density in (0.0, 0.2, 0.5, 0.8, 1.0):
        x = rng.random(shape) < density
        labels, count = ndimage.label(np.array(x.tolist())[::-1], structure)
        expected, n = reference.label(x[::-1], structure)
        assert count == n
        assert labels.dtype == "int32"
        assert labels.tolist() == expected.tolist()
        assert ndimage.find_objects(labels) == reference.find_objects(expected)


def test_component_output():
    x = [[1, 0, 1], [0, 1, 0], [1, 1, 1]]
    out = np.zeros((3, 3), dtype="uint16").T
    assert ndimage.label(x, output=out) == 3
    assert out.tolist() == [[1, 0, 2], [0, 3, 0], [3, 3, 3]]
    labels, count = ndimage.label(x, output="float32")
    assert labels.dtype == "float32" and count == 3
    with pytest.raises(RuntimeError):
        ndimage.label([0, 1] * 256, output="uint8")
    with pytest.raises(ValueError):
        ndimage.label(x, structure=[[0, 0, 0], [0, 1, 1], [0, 0, 0]])
    with pytest.raises(ValueError):
        ndimage.label(x, structure=[[1, 1], [1, 1]])


def test_empty_and_scalar_components():
    labels, n = ndimage.label(np.zeros((3, 0)))
    assert labels.shape == (3, 0) and n == 0
    assert ndimage.label(1)[0].item() == 1
    assert ndimage.find_objects(2) == [None, ()]
    assert ndimage.find_objects([0, -1, 3, 3], max_label=4) == [
        None,
        None,
        (slice(2, 4),),
        None,
    ]
    assert ndimage.find_objects([2, 0, 4], max_label=1) == [None]


def test_value_indices():
    data = numpy.random.default_rng(37).integers(-4, 6, size=(3, 4, 5))
    actual = ndimage.value_indices(
        np.array(data.tolist())[:, ::-1], ignore_value=-1
    )
    expected = reference.value_indices(data[:, ::-1], ignore_value=-1)
    assert list(actual) == list(expected)
    for value, coords in actual.items():
        for axis, indices in enumerate(coords):
            assert indices.dtype == "int64"
            assert indices.tolist() == expected[value][axis].tolist()
    assert ndimage.value_indices([0, 2**60])[2**60][0].tolist() == [1]
    with pytest.raises(ValueError):
        ndimage.value_indices([1.0, 2.0])


@pytest.mark.parametrize(
    "name",
    [
        "sum_labels",
        "mean",
        "median",
        "variance",
        "standard_deviation",
        "minimum",
        "maximum",
        "minimum_position",
        "maximum_position",
        "center_of_mass",
    ],
)
@pytest.mark.parametrize("index", [None, 1, [3, 1, 1, 0, 2]])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_grouped_measurements(name, index, dtype):
    rng = numpy.random.default_rng(42)
    x = rng.normal(size=(4, 9, 5)).astype(dtype)
    labels = rng.integers(0, 4, size=x.shape)
    data = np.array(x.tolist(), dtype=dtype)
    values = getattr(ndimage, name)(data, labels.tolist(), index)
    expected = getattr(reference, name)(x, labels, index)
    if isinstance(values, np.ndarray):
        assert values.dtype == str(expected.dtype)
        values = values.tolist()
    numpy.testing.assert_allclose(values, expected, rtol=2e-5, atol=2e-6)


def test_centers_and_positions():
    x = [[0, 5, 0], [1, 4, 0], [3, 0, 0]]
    labels = [[0, 1, 0], [1, 1, 0], [2, 0, 0]]
    centers = ndimage.center_of_mass(x, labels, [1, 2])
    numpy.testing.assert_allclose(centers, [[0.5, 0.9], [2.0, 0.0]])
    low, high, first, last = ndimage.extrema(x, labels, [1, 2])
    assert low.tolist() == [1, 3] and high.tolist() == [5, 3]
    assert first == [(1, 0), (2, 0)]
    assert last == [(0, 1), (2, 0)]
    assert ndimage.extrema(x) == (0, 5, (0, 0), (0, 1))
    with pytest.warns(RuntimeWarning):
        center = ndimage.center_of_mass([-1, 1])
    assert center == (numpy.inf,)


def test_missing_groups():
    data = [[4, 5, 6], [1, 2, 3]]
    labels = [1, 2, 3]
    assert ndimage.sum_labels(data, labels, [1, 1, 2, 8]).tolist() == [
        5.0,
        5.0,
        7.0,
        0.0,
    ]
    assert ndimage.maximum(data, labels, [1, 2, 8]).tolist() == [4, 5, 0]
    with pytest.warns(RuntimeWarning):
        assert numpy.isnan(ndimage.variance(data, labels, 8))
    with pytest.raises(ValueError):
        ndimage.minimum(data, labels, 9)
    assert ndimage.mean(data) == 3.5
    assert ndimage.mean(data, [-1, 0, 1]) == 4.5
    assert ndimage.sum_labels(
        [1, 2, 3], [2**60, 0, 2**60], [2**60]
    ).tolist() == [4.0]
    assert ndimage.variance([2**45, 2**45, 2**45 + 1]) == pytest.approx(2 / 9)
