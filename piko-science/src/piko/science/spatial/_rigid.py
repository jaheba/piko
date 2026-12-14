"""Three-dimensional rigid transforms in rotation-translation form."""

import math
from itertools import batched

from piko.np._array import _broadcast_shape, _view
from piko.science._axis import floats, real_array
from piko.science.spatial import _quaternion as quat
from piko.science.spatial._batch import Batch, _batch, _vectors
from piko.science.spatial._jacobian import jacobian
from piko.science.spatial._rotation import Rotation, _mean

_ZERO = (0.0, 0.0, 0.0)


def _negative(t):
    return -t[0], -t[1], -t[2]


def _translate(t, u):
    return t[0] + u[0], t[1] + u[1], t[2] + u[2]


def _inverse(q, t):
    p = quat.inverse(q)
    return p, quat.apply(p, _negative(t))


def _average(row, weights):
    rotations, translations = zip(*row)
    q = _mean(rotations, weights)
    if weights is None:
        t = tuple(sum(col) / len(col) for col in zip(*translations))
    else:
        scale = max(weights)
        w = [v / scale for v in weights]
        total = sum(w)
        t = tuple(math.sumprod(w, col) / total for col in zip(*translations))
    return q, t


class RigidTransform(Batch):
    """A rotation followed by a translation, individually or in batches."""

    def __init__(self, matrix, normalize=True, copy=True):
        """Read homogeneous transforms, keeping an independent snapshot."""
        a = real_array(matrix)
        if a.shape[-2:] != (4, 4):
            raise ValueError(
                "Expected homogeneous matrices of shape (..., 4, 4)"
            )
        values = []
        for row in batched(map(float, a._flat()), 16, strict=True):
            if row[-4:] != (0.0, 0.0, 0.0, 1.0):
                raise ValueError("Expected a final row of [0, 0, 0, 1]")
            q = quat.from_matrix(row[:3] + row[4:7] + row[8:11], not normalize)
            values.append((q, row[3:12:4]))
        self._data = _view(values, a.shape[:-2], "object")

    @classmethod
    def from_matrix(cls, matrix):
        """Construct from homogeneous matrices with a right-handed linear part."""
        return cls(matrix)

    @classmethod
    def from_components(cls, translation, rotation):
        """Broadcast a translation and a Rotation to a common batch shape."""
        if not isinstance(rotation, Rotation):
            raise TypeError("Expected a Rotation")
        outer, rows = _vectors(translation, 3)
        translations = _view(
            [tuple(map(float, row)) for row in rows], outer, "object"
        )
        shape = _broadcast_shape(translations, rotation._data)
        return cls._new(
            list(
                zip(
                    rotation._data._broadcast(shape),
                    translations._broadcast(shape),
                    strict=True,
                )
            ),
            shape,
        )

    @classmethod
    def from_translation(cls, translation):
        """Translate without rotating."""
        return cls.from_components(translation, Rotation.identity())

    @classmethod
    def from_rotation(cls, rotation):
        """Rotate without translating."""
        return cls.from_components(_ZERO, rotation)

    @classmethod
    def identity(cls, num=None, *, shape=None):
        """Create identity transforms of the requested shape."""
        shape = _batch(num, shape)
        return cls._new([(quat.IDENTITY, _ZERO)] * math.prod(shape), shape)

    @classmethod
    def concatenate(cls, transforms):
        """Join transforms along the first batch dimension."""
        return cls._concatenate(transforms)

    @classmethod
    def from_exp_coords(cls, exp_coords):
        """Apply the SE(3) exponential map to six-component coordinates."""
        shape, rows = _vectors(exp_coords, 6)
        values = []
        for row in rows:
            w, v = row[:3], row[3:]
            values.append((quat.from_vector(w), jacobian(w, v)))
        return cls._new(values, shape)

    @classmethod
    def from_dual_quat(cls, dual_quat, *, scalar_first=False):
        """Decode real and dual quaternion parts, normalizing their common scale."""
        shape, rows = _vectors(dual_quat, 8)
        values = []
        for row in rows:
            real, dual = row[:4], row[4:]
            if scalar_first:
                real, dual = real[1:] + real[:1], dual[1:] + dual[:1]
            norm = math.hypot(*real)
            q = quat.unit(real) if norm else quat.IDENTITY
            # The component parallel to q contributes only to the
            # discarded scalar part of dual * conjugate(q).
            d = tuple(x / (norm or 1.0) for x in dual)
            t = quat.product(d, quat.inverse(q))[:3]
            values.append((q, tuple(2 * x for x in t)))
        return cls._new(values, shape)

    @property
    def rotation(self):
        """Return the orientation as a Rotation."""
        return Rotation._new([q for q, _ in self._data._flat()], self.shape)

    @property
    def translation(self):
        """Return translation vectors with a trailing dimension of three."""
        return floats(
            [x for _, t in self._data._flat() for x in t], self.shape + (3,)
        )

    def as_components(self):
        """Return the translation vectors and the Rotation."""
        return self.translation, self.rotation

    def as_matrix(self):
        """Return homogeneous matrices with a final row of [0, 0, 0, 1]."""
        data = []
        for q, (x, y, z) in self._data._flat():
            a, b, c, d, e, f, g, h, i = quat.matrix(q)
            data.extend(
                (a, b, c, x, d, e, f, y, g, h, i, z, 0.0, 0.0, 0.0, 1.0)
            )
        return floats(data, self.shape + (4, 4))

    def as_exp_coords(self):
        """Return principal exponential coordinates, rotation first."""
        data = []
        for q, t in self._data._flat():
            w = quat.vector(q)
            data.extend(w)
            data.extend(jacobian(w, t, inverse=True))
        return floats(data, self.shape + (6,))

    def as_dual_quat(self, *, scalar_first=False):
        """Encode transforms as unit dual quaternions."""
        data = []
        for q, t in self._data._flat():
            dual = quat.product((t[0] / 2, t[1] / 2, t[2] / 2, 0.0), q)
            for part in (q, dual):
                data.extend(part[-1:] + part[:3] if scalar_first else part)
        return floats(data, self.shape + (8,))

    def inv(self):
        """Return inverse transforms, including rotated translation offsets."""
        return self._new(
            [_inverse(q, t) for q, t in self._data._flat()], self.shape
        )

    def apply(self, vector, inverse=False):
        """Map one or more points between coordinate frames."""
        outer, rows = _vectors(vector, 3)
        data = []
        if self.single:
            q, t = self._data._data[0]
            if inverse:
                q, t = _inverse(q, t)
            a, b, c, d, e, f, g, h, i = quat.matrix(q)
            u, v, w = t
            for x, y, z in rows:
                data.extend(
                    (
                        a * x + b * y + c * z + u,
                        d * x + e * y + f * z + v,
                        g * x + h * y + i * z + w,
                    )
                )
            return floats(data, outer + (3,))
        shape, pairs = self._vectors(outer, rows)
        for (q, t), v in pairs:
            if inverse:
                data.extend(
                    quat.apply(quat.inverse(q), _translate(v, _negative(t)))
                )
            else:
                data.extend(_translate(quat.apply(q, v), t))
        return floats(data, shape + (3,))

    def __mul__(self, other):
        """Compose transforms, applying the right operand first."""
        if isinstance(other, Rotation):
            other = self.from_rotation(other)
        if not isinstance(other, RigidTransform):
            return NotImplemented
        shape, pairs = self._pairs(other)
        values = [
            (quat.unit(quat.product(p, q)), _translate(u, quat.apply(p, v)))
            for (p, u), (q, v) in pairs
        ]
        return self._new(values, shape)

    def __rmul__(self, other):
        """Compose a Rotation on the left of this transform."""
        if isinstance(other, Rotation):
            return self.from_rotation(other) * self
        return NotImplemented

    def __pow__(self, n):
        """Scale principal exponential coordinates by a real exponent."""
        n = float(n)
        if n == 0:
            return self.identity(shape=self.shape)
        if n == 1:
            return self._new(list(self._data._flat()), self.shape)
        if n == -1:
            return self.inv()
        return self.from_exp_coords(self.as_exp_coords() * n)

    def mean(self, weights=None, axis=None):
        """Average translation vectors and chordal rotations independently."""
        return self._reduce(weights, axis, _average)
