"""Spatial rotations backed by scalar-last unit quaternions."""

import math
import warnings
from itertools import batched

from piko.np._array import _view
from piko.science._axis import floats, real_array
from piko.science.spatial import _euler
from piko.science.spatial import _quaternion as quat
from piko.science.spatial._batch import Batch, _batch, _vectors

from piko import np


def _degrees(row, convert):
    return tuple(map(math.radians, row)) if convert else row


def _mean(row, weights):
    from piko.science.linalg._eigh import _eigen

    # Maximize the weighted sum of squared quaternion inner products.
    # This is the same objective as minimizing squared matrix distances.
    columns = list(zip(*row))
    if weights is None:
        scaled = columns
    else:
        largest = max(weights)
        if not largest:
            raise ValueError("Expected a positive total weight")
        scaled = [
            [x * (w / largest) for x, w in zip(col, weights)]
            for col in columns
        ]
    gram = [[math.sumprod(a, b) for a in columns] for b in scaled]
    _, basis = _eigen(gram, True)
    return quat.unit(basis[-1])


class Rotation(Batch):
    """A single 3D orientation or a batch of rotations with broadcast operations."""

    def __init__(self, quat, normalize=True, copy=True, scalar_first=False):
        """Construct from quaternions, storing an independent snapshot."""
        from piko.science.spatial._quaternion import unit

        shape, rows = _vectors(quat, 4)
        values = []
        for row in rows:
            if scalar_first:
                row = row[1:] + row[:1]
            values.append(unit(row) if normalize else tuple(map(float, row)))
        self._data = _view(values, shape, "object")

    @classmethod
    def from_quat(cls, quat, *, scalar_first=False):
        """Normalize one quaternion or a batch with four components per entry."""
        return cls(quat, scalar_first=scalar_first)

    @classmethod
    def from_rotvec(cls, rotvec, degrees=False):
        """Construct from axes scaled by rotation angles."""
        shape, rows = _vectors(rotvec, 3)
        return cls._new(
            [quat.from_vector(_degrees(row, degrees)) for row in rows], shape
        )

    @classmethod
    def from_matrix(cls, matrix, *, assume_valid=False):
        """Convert right-handed 3 by 3 matrices, projecting to rotations as needed."""
        a = real_array(matrix)
        if a.shape[-2:] != (3, 3):
            raise ValueError("Expected shape (..., 3, 3)")
        rows = batched(a._flat(), 9, strict=True)
        return cls._new(
            [quat.from_matrix(row, assume_valid) for row in rows], a.shape[:-2]
        )

    @classmethod
    def from_mrp(cls, mrp):
        """Construct from modified Rodrigues parameters."""
        shape, rows = _vectors(mrp, 3)
        return cls._new(list(map(quat.from_mrp, rows)), shape)

    @classmethod
    def from_euler(cls, seq, angles, degrees=False):
        """Compose rotations about one to three intrinsic or extrinsic axes."""
        axes, intrinsic = _euler.sequence(seq, False)
        a = real_array(angles)
        shape, rows = _vectors(a.reshape(1) if not a.ndim else a, len(axes))
        return cls._new(
            [
                _euler.compose(axes, intrinsic, _degrees(row, degrees))
                for row in rows
            ],
            shape,
        )

    @classmethod
    def identity(cls, num=None, *, shape=None):
        """Create identity rotations of the requested shape."""
        shape = _batch(num, shape)
        return cls._new([quat.IDENTITY] * math.prod(shape), shape)

    @classmethod
    def random(cls, num=None, rng=None, *, shape=None, random_state=None):
        """Sample uniform rotations by normalizing isotropic Gaussian vectors."""
        shape = _batch(num, shape)
        if random_state is not None:
            if rng is not None:
                raise TypeError("Pass rng or random_state, not both")
            rng = random_state
        if not isinstance(rng, np.random.Generator):
            rng = np.random.default_rng(rng)
        return cls._new(
            [
                quat.unit([rng.normal() for _ in range(4)])
                for _ in range(math.prod(shape))
            ],
            shape,
        )

    @classmethod
    def concatenate(cls, rotations):
        """Join rotations along their leading dimension."""
        return cls._concatenate(rotations)

    def as_quat(self, canonical=False, *, scalar_first=False):
        """Return quaternion components with optional canonical sign and scalar order."""
        data = []
        for q in self._data._flat():
            if canonical:
                q = quat.canonical(q)
            data.extend(q[-1:] + q[:-1] if scalar_first else q)
        return floats(data, self.shape + (4,))

    def as_matrix(self):
        """Return orthogonal matrices with determinant one."""
        return floats(
            [v for q in self._data._flat() for v in quat.matrix(q)],
            self.shape + (3, 3),
        )

    def as_mrp(self):
        """Return modified Rodrigues parameters for angles at most pi."""
        return floats(
            [v for q in self._data._flat() for v in quat.mrp(q)],
            self.shape + (3,),
        )

    def as_rotvec(self, degrees=False):
        """Return principal rotation vectors with optional degree units."""
        data = [v for q in self._data._flat() for v in quat.vector(q)]
        return floats(
            list(map(math.degrees, data)) if degrees else data,
            self.shape + (3,),
        )

    def as_euler(self, seq, degrees=False, *, suppress_warnings=False):
        """Return Euler angles, setting the third angle to zero at gimbal lock."""
        axes, intrinsic = _euler.sequence(seq, True)
        values = []
        for q in self._data._flat():
            values.extend(
                _euler.extract(q, axes, intrinsic, suppress_warnings)
            )
        return floats(
            list(map(math.degrees, values)) if degrees else values,
            self.shape + (3,),
        )

    def inv(self):
        """Return inverse rotations."""
        return self._new(
            list(map(quat.inverse, self._data._flat())), self.shape
        )

    def magnitude(self):
        """Return principal angles in radians."""
        values = list(map(quat.magnitude, self._data._flat()))
        return values[0] if self.single else floats(values, self.shape)

    def __mul__(self, other):
        """Compose rotations, applying the right operand first."""
        if not isinstance(other, Rotation):
            return NotImplemented
        shape, pairs = self._pairs(other)
        return self._new(
            [quat.unit(quat.product(p, q)) for p, q in pairs], shape
        )

    def __pow__(self, n, modulus=None):
        """Scale principal angles by a scalar exponent."""
        if modulus is not None:
            raise NotImplementedError("Modular powers are unsupported")
        n = float(n)
        if n == 0:
            return self.identity(shape=self.shape)
        if n == 1:
            return self._new(list(self._data._flat()), self.shape)
        if n == -1:
            return self.inv()
        return self._new(
            [
                quat.from_vector(tuple(n * v for v in quat.vector(q)))
                for q in self._data._flat()
            ],
            self.shape,
        )

    def approx_equal(self, other, atol=None, degrees=False):
        """Test whether the angular distance is below the specified tolerance."""
        if atol is None:
            if degrees:
                warnings.warn(
                    "degrees has no effect without atol",
                    UserWarning,
                    stacklevel=2,
                )
            atol = 1.0e-8
        elif degrees:
            atol = math.radians(atol)
        shape, pairs = self._pairs(other)
        data = [
            quat.magnitude(quat.product(quat.inverse(p), q)) < atol
            for p, q in pairs
        ]
        return _view(data, shape, "bool") if shape else data[0]

    def apply(self, vectors, inverse=False):
        """Rotate vectors, broadcasting their leading dimensions with this batch."""
        outer, rows = _vectors(vectors, 3)
        data = []
        if self.single:
            q = self._data._data[0]
            m = quat.matrix(quat.inverse(q) if inverse else q)
            a, b, c, d, e, f, g, h, i = m
            for x, y, z in rows:
                data.extend(
                    (
                        a * x + b * y + c * z,
                        d * x + e * y + f * z,
                        g * x + h * y + i * z,
                    )
                )
            return floats(data, outer + (3,))
        shape, pairs = self._vectors(outer, rows)
        for q, v in pairs:
            data.extend(quat.apply(quat.inverse(q) if inverse else q, v))
        return floats(data, shape + (3,))

    def mean(self, weights=None, axis=None):
        """Return chordal least-squares means over the specified batch axes."""
        return self._reduce(weights, axis, _mean)

    @classmethod
    def align_vectors(cls, a, b, weights=None, return_sensitivity=False):
        """Fit a rotation taking b to a, with optional weighting and sensitivity."""
        from piko.science.spatial._alignment import align

        return align(cls, a, b, weights, return_sensitivity)

    @classmethod
    def create_group(cls, group, axis="Z"):
        """Generate a finite cyclic, dihedral or polyhedral rotation group."""
        from piko.science.spatial._groups import group_values

        values = group_values(group, axis)
        return cls._new(values, (len(values),))

    def reduce(self, left=None, right=None, return_indices=False):
        """Minimize rotation magnitude over left and right symmetry groups."""
        from piko.science.spatial._groups import reduce_group

        return reduce_group(self, left, right, return_indices)

    @classmethod
    def from_davenport(cls, axes, order, angles, degrees=False):
        """Compose rotations around one to three consecutive perpendicular axes."""
        from piko.science.spatial._davenport import compose

        return compose(cls, axes, order, angles, degrees)

    def as_davenport(
        self, axes, order, degrees=False, *, suppress_warnings=False
    ):
        """Recover Davenport angles for the supplied three axes."""
        from piko.science.spatial._davenport import extract

        return extract(self, axes, order, degrees, suppress_warnings)
