"""Binary morphology, propagation and mask semantics."""

import numpy
import pytest
from piko.science import ndimage
from scipy import ndimage as reference

from piko import np


@pytest.mark.parametrize(
    "name",
    ["binary_dilation", "binary_erosion", "binary_opening", "binary_closing"],
)
@pytest.mark.parametrize(
    "structure",
    [None, [[1, 1, 1], [0, 1, 1]], [[0, 0, 1], [0, 1, 0], [1, 1, 1]]],
)
@pytest.mark.parametrize("iterations", [1, 3])
@pytest.mark.parametrize("border", [0, 1])
@pytest.mark.parametrize("masked", [False, True])
def test_morphology(name, structure, iterations, border, masked):
    rng = numpy.random.default_rng(42)
    a = rng.random(size=(6, 4, 8)) > 0.5
    mask = (rng.random(size=a.shape) > 0.25).tolist() if masked else None
    opts = {
        "structure": structure,
        "iterations": iterations,
        "border_value": border,
        "axes": (0, 2),
        "mask": mask,
    }
    actual = getattr(ndimage, name)(np.array(a.tolist())[::-1], **opts)
    expected = getattr(reference, name)(a[::-1], **opts)
    assert actual.dtype == "bool"
    assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("origin", [-1, 0, 1])
@pytest.mark.parametrize("name", ["binary_dilation", "binary_erosion"])
def test_until_stable(name, origin):
    x = [0, 1, 0, 1, 1, 1, 1, 0, 0]
    assert (
        getattr(ndimage, name)(x, origin=origin, iterations=-1).tolist()
        == getattr(reference, name)(x, origin=origin, iterations=-1).tolist()
    )


@pytest.mark.parametrize("iterations", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "structure",
    [[1, 1, 0], [0, 1], [1, 0, 1, 0], [[1, 0, 1], [1, 1, 1], [0, 1, 0]]],
)
def test_iterated_structures(iterations, structure):
    actual = ndimage.iterate_structure(structure, iterations, origin=1)
    expected = reference.iterate_structure(structure, iterations, origin=1)
    if iterations > 1:
        assert actual[1] == expected[1]
        assert actual[0].tolist() == expected[0].tolist()
    else:
        assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize("axes", [None, (0, 1), (1, 2)])
def test_propagation(axes):
    rng = numpy.random.default_rng(12)
    mask = rng.random(size=(11, 9, 13)) > 0.35
    x = (rng.random(size=mask.shape) > 0.96) & mask
    actual = ndimage.binary_propagation(
        x.tolist(), mask=mask.tolist(), axes=axes
    )
    assert (
        actual.tolist()
        == reference.binary_propagation(x, mask=mask, axes=axes).tolist()
    )
    filled = ndimage.binary_fill_holes(mask.tolist(), axes=axes)
    assert (
        filled.tolist()
        == reference.binary_fill_holes(mask, axes=axes).tolist()
    )
    hits = ndimage.binary_hit_or_miss(mask.tolist(), axes=axes)
    assert (
        hits.tolist() == reference.binary_hit_or_miss(mask, axes=axes).tolist()
    )


def test_outputs_and_aliasing():
    x = np.array([0, 0, 1, 1, 1, 0, 0])
    assert ndimage.binary_dilation(x, output=x) is x
    assert x.tolist() == [0, 1, 1, 1, 1, 1, 0]
    assert ndimage.binary_hit_or_miss(x, output=x) is None
    assert x.tolist() == [0, 0, 1, 1, 1, 0, 0]
    x[3] = 0
    assert ndimage.binary_fill_holes(x, output=x) is None
    assert x.tolist() == [0, 0, 1, 1, 1, 0, 0]


def test_empty_and_invalid():
    assert ndimage.binary_dilation(np.zeros((3, 0))).shape == (3, 0)
    assert ndimage.binary_erosion([0, 1], structure=[0, 0, 0]).tolist() == [
        True,
        True,
    ]
    with pytest.raises(RuntimeError, match="fixed point"):
        ndimage.binary_dilation([1, 0], structure=[1, 0, 1], iterations=0)
    with pytest.raises(RuntimeError):
        ndimage.binary_erosion([1, 0], mask=[True])
