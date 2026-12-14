"""Chirp z transforms for spirals and uniformly spaced frequency sweeps."""

import cmath
import math
import operator

from piko.np._array import _view
from piko.science._axis import Vectors, numeric_array, real_array
from piko.science._fft import _radix2, chirp_convolution, forward
from piko.science.signal._response import _evaluate


def _length(n):
    try:
        n = operator.index(n)
    except TypeError as exc:
        raise ValueError("Expected an integer transform length") from exc
    if n < 1:
        raise ValueError("Transform length must be positive")
    return n


def _points(m, w, a):
    a = complex(a)
    if w is None:
        return [a * cmath.rect(1, math.tau * i / m) for i in range(m)]
    w = complex(w)
    if not w or not cmath.isfinite(w):
        raise ValueError("The ratio must be finite and nonzero")
    return [a * w ** (-i) for i in range(m)]


def czt_points(m, w=None, a=1 + 0j):
    """Return m sample locations on the complex spiral starting at a."""
    m = _length(m)
    return _view(_points(m, w, a), (m,), "complex128")


class CZT:
    """Reusable chirp z transform for n samples and m output points."""

    def __init__(self, n, m=None, w=None, a=1 + 0j):
        """Prepare weights for a spiral with points a times w to the power -k."""
        self.n = _length(n)
        self.m = self.n if m is None else _length(m)
        self.a = complex(a)
        self.w = cmath.rect(1, -math.tau / self.m) if w is None else complex(w)
        if not (
            self.a
            and self.w
            and cmath.isfinite(self.a)
            and cmath.isfinite(self.w)
        ):
            raise ValueError("The ratio and start must be finite and nonzero")
        self._circle = w is None
        self._direct = False
        if self._circle:
            self._weights = (
                None
                if self.a == 1
                else [self.a ** (-j) for j in range(self.n)]
            )
            return

        length = max(self.m, self.n)
        # Large radial variations amplify roundoff in the convolution.
        # Evaluate the polynomial directly when the chirp is ill-conditioned.
        if (
            self.n * self.m <= 512
            or abs(math.log(abs(self.w))) * length * length > 16
        ):
            self._direct = True
            self._weights = [1 / z for z in _points(self.m, self.w, self.a)]
            return
        phase = [self.w ** (0.5 * k * k) for k in range(length)]
        self._prepare(phase, [self.a ** (-k) for k in range(self.n)])

    def _prepare(self, phase, modulation):
        # Split w^(jk) using 2jk = j² + k² - (j-k)². Negative kernel
        # indices wrap to the end of the zero-padded circular convolution.
        n, m = self.n, self.m
        size = 1 << (n + m - 2).bit_length()
        inverse = [1 / v for v in phase]
        padded = (
            inverse[:m] + [0j] * (size - m - n + 1) + inverse[n - 1 : 0 : -1]
        )
        self._kernel = _radix2(padded)
        self._before = [v * p for v, p in zip(modulation, phase, strict=False)]
        self._after = phase[:m]

    def _apply(self, row):
        if self._circle:
            # At the roots of unity the input folds modulo m. This
            # preserves all n samples even when m is smaller than n.
            if self._weights is not None:
                row = [v * w for v, w in zip(row, self._weights, strict=True)]
            if self.m == self.n:
                return forward(row)
            values = list(row[: self.m]) + [0j] * max(0, self.m - self.n)
            for i in range(self.m, self.n):
                values[i % self.m] += row[i]
            return forward(values)
        if self._direct:
            return [_evaluate(row, x) for x in self._weights]
        return chirp_convolution(row, self._before, self._kernel, self._after)

    def __call__(self, x, *, axis=-1):
        """Evaluate the prepared transform along one axis."""
        vectors = Vectors.along(numeric_array(x), axis)
        if vectors.length != self.n:
            raise ValueError("The selected axis must have the prepared length")
        data = []
        for row in vectors:
            data.extend(self._apply(row))
        return vectors.restore(data, self.m, dtype="complex128")

    def points(self):
        """Return the sample locations used by this transform."""
        return czt_points(self.m, None if self._circle else self.w, self.a)


class ZoomFFT(CZT):
    """Reusable Fourier transform over a specified frequency interval."""

    def __init__(self, n, fn, m=None, *, fs=2, endpoint=False):
        """Sample from f1 to f2, with a scalar fn interpreted as the upper limit."""
        self.n = _length(n)
        self.m = self.n if m is None else _length(m)
        limits = real_array(fn)
        if not limits.ndim:
            self.f1, self.f2 = 0.0, float(limits.item())
        elif limits.shape == (2,):
            self.f1, self.f2 = map(float, limits._flat())
        else:
            raise ValueError("Expected a scalar or two frequencies")
        self.fs = float(fs)
        if not (
            self.fs > 0
            and all(map(math.isfinite, (self.f1, self.f2, self.fs)))
        ):
            raise ValueError(
                "Expected finite frequencies and a positive sample rate"
            )
        if endpoint and self.m == 1:
            raise ValueError(
                "Including both endpoints requires at least two samples"
            )
        start = self.f1 / self.fs
        step = (self.f2 - self.f1) / self.fs / (self.m - int(endpoint))
        self.w = cmath.rect(1, -math.tau * step)
        self.a = cmath.rect(1, math.tau * start)
        self._circle = self._direct = False
        self._start, self._step = start, step
        # Reduce the quadratic phase as integers to avoid phase drift
        # on long sweeps. No powers of an approximate unit root are needed.
        num, den = step.as_integer_ratio()
        phase = [
            cmath.rect(1, -math.pi * ((k * k * num) % (2 * den) / den))
            for k in range(max(self.n, self.m))
        ]
        modulation = [
            cmath.rect(1, -math.tau * math.remainder(k * start, 1))
            for k in range(self.n)
        ]
        self._prepare(phase, modulation)

    def points(self):
        """Return the unit-circle locations of the sampled frequencies."""
        return _view(
            [
                cmath.rect(1, math.tau * (self._start + k * self._step))
                for k in range(self.m)
            ],
            (self.m,),
            "complex128",
        )


def czt(x, m=None, w=None, a=1 + 0j, *, axis=-1):
    """Sample the z transform on a spiral or the unit circle."""
    x = numeric_array(x)
    return CZT(x.shape[axis], m, w, a)(x, axis=axis)


def zoom_fft(x, fn, m=None, *, fs=2, endpoint=False, axis=-1):
    """Sample a frequency band at m equally spaced frequencies."""
    x = numeric_array(x)
    return ZoomFFT(x.shape[axis], fn, m, fs=fs, endpoint=endpoint)(
        x, axis=axis
    )
