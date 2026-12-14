"""Differential and geometric checks for orientation splines."""

import numpy as np
import pytest
from piko.science.spatial.transform import Rotation, RotationSpline
from scipy.spatial.transform import Rotation as Ref
from scipy.spatial.transform import RotationSpline as RefSpline


@pytest.mark.parametrize("n", [2, 3, 7, 30, 100])
@pytest.mark.parametrize("scale", [1e-8, 0.2, 2.0])
def test_spline(n, scale):
    rng = np.random.default_rng(42)
    times = np.cumsum(rng.uniform(0.6, 1.4, n))
    v = rng.normal(size=(n, 3)) * scale
    spline = RotationSpline(times.tolist(), Rotation.from_rotvec(v.tolist()))
    ref = RefSpline(times, Ref.from_rotvec(v))
    q = rng.uniform(times[0] - 0.25, times[-1] + 0.25, 100)
    for x in [times, q, q[0].item()]:
        t = x.tolist() if isinstance(x, np.ndarray) else x
        a, b = spline(t), ref(x)
        assert a.shape == b.shape
        np.testing.assert_allclose(
            a.as_matrix().tolist(), b.as_matrix(), atol=2e-11, rtol=2e-11
        )
        for k in (1, 2):
            np.testing.assert_allclose(
                spline(t, k).tolist(), ref(x, k), atol=3e-10, rtol=2e-10
            )


def test_derivatives():
    spline = RotationSpline(
        [0, 1, 2, 4],
        Rotation.from_rotvec(
            [[0, 0, 1], [0.3, 0.5, 1.0], [0.1, 1.2, 0], [2.0, 1.0, 0.2]]
        ),
    )
    for t in (0.25, 1, 1.4, 2, 2.8):
        h = 1e-5
        rate = (spline(t - h).inv() * spline(t + h)).as_rotvec() / (2 * h)
        np.testing.assert_allclose(
            rate.tolist(), spline(t, 1).tolist(), atol=3e-9
        )
        accel = (spline(t + h, 1) - spline(t - h, 1)) / (2 * h)
        np.testing.assert_allclose(
            accel.tolist(), spline(t, 2).tolist(), atol=5e-5
        )
        np.testing.assert_allclose(
            spline(t - h, 2).tolist(), spline(t + h, 2).tolist(), atol=2e-4
        )


def test_validation():
    r = Rotation.identity(3)
    for t in ([1, 1, 2], [3, 2, 1], [0.0, 1.0], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            RotationSpline(t, r)
    f = RotationSpline([0, 1, 2], r)
    assert f([]).shape == (0,)
    assert f([], 2).shape == (0, 3)
    with pytest.raises(ValueError):
        f([[1]])
    with pytest.raises(ValueError):
        f(1, 3)
