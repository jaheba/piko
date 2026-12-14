"""Shortest-arc interpolation between successive orientations."""

import math
from bisect import bisect_left

from piko.science._axis import floats, real_array
from piko.science.spatial import _quaternion as quat
from piko.science.spatial._rotation import Rotation


def _times(times, rotations):
    if not isinstance(rotations, Rotation):
        raise TypeError("Expected a Rotation batch")
    if len(rotations.shape) != 1 or len(rotations) < 2:
        raise ValueError(
            "Expected a one-dimensional sequence of at least two rotations"
        )
    t = real_array(times)
    if t.shape != rotations.shape or not all(map(math.isfinite, t._flat())):
        raise ValueError("Expected one finite time for each rotation")
    t = list(map(float, t._flat()))
    intervals = [v - t[i] for i, v in enumerate(t[1:])]
    if not all(d > 0 and math.isfinite(d) for d in intervals):
        raise ValueError("Expected strictly increasing rotation times")
    return t, intervals


class Slerp:
    """Piecewise spherical interpolation at constant angular velocity per segment."""

    def __init__(self, times, rotations):
        """Cache relative rotation vectors for the supplied keyframes."""
        t, durations = _times(times, rotations)
        self.times = floats(t, (len(t),))
        self.timedelta = floats(durations, (len(durations),))
        self.rotations = rotations[:-1]
        self.rotvecs = (self.rotations.inv() * rotations[1:]).as_rotvec()

    def __call__(self, times):
        """Interpolate scalar or one-dimensional times within the closed interval."""
        t = real_array(times)
        if t.ndim > 1:
            raise ValueError(
                "Expected a scalar or vector of interpolation times"
            )
        knots = self.times._data
        vectors = self.rotvecs._data
        bases = self.rotations._data._data
        results = []
        for value in t._flat():
            if not knots[0] <= value <= knots[-1]:
                raise ValueError("Interpolation time is outside the keyframes")
            i = max(0, bisect_left(knots, value) - 1)
            alpha = (value - knots[i]) / self.timedelta._data[i]
            x, y, z = vectors[3 * i : 3 * i + 3]
            step = quat.from_vector((alpha * x, alpha * y, alpha * z))
            results.append(quat.unit(quat.product(bases[i], step)))
        return Rotation._new(results, t.shape)
