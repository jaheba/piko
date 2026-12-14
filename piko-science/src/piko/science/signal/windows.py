"""Real symmetric and periodic windows for filtering and spectral analysis."""

import math
import operator

from piko.science import _bessel
from piko.science._axis import floats, real_array

__all__ = [
    "bartlett",
    "blackman",
    "blackmanharris",
    "boxcar",
    "cosine",
    "flattop",
    "gaussian",
    "general_cosine",
    "get_window",
    "hamming",
    "hann",
    "kaiser",
    "nuttall",
    "triang",
    "tukey",
]


def _length(M, xp, device):
    if xp is not None or device is not None:
        raise NotImplementedError(
            "Only the default array backend is supported"
        )
    M = operator.index(M)
    if M < 0:
        raise ValueError("Window length must be nonnegative")
    return M


def _window(M, sym, xp, device, evaluate):
    n = _length(M, xp, device)
    if n < 2:
        return floats([1.0] * n, (n,))
    length = n if sym else n + 1
    # Reflect the first half. A periodic window omits the final sample.
    half = [float(evaluate(i, length)) for i in range((length + 1) // 2)]
    values = half + half[: length // 2][::-1]
    if not sym:
        values.pop()
    return floats(values, (n,))


def _cosines(M, coeffs, sym, xp, device):
    def evaluate(i, n):
        phase = math.tau * i / (n - 1) - math.pi
        return coeffs[0] + sum(
            c * math.cos(j * phase) for j, c in enumerate(coeffs[1:], 1)
        )

    return _window(M, sym, xp, device, evaluate)


def general_cosine(M, a, sym=True):
    """Return a cosine sum with coefficients ordered from the constant term."""
    coeffs = real_array(a)
    if coeffs.ndim != 1 or not coeffs.size:
        raise ValueError("Expected a nonempty coefficient vector")
    return _cosines(M, tuple(coeffs._flat()), sym, None, None)


def hann(M, sym=True, *, xp=None, device=None):
    """Return a Hann window of length M."""
    return _cosines(M, (0.5, 0.5), sym, xp, device)


def hamming(M, sym=True, *, xp=None, device=None):
    """Return a Hamming window of length M."""
    return _cosines(M, (0.54, 0.46), sym, xp, device)


def blackman(M, sym=True, *, xp=None, device=None):
    """Return a Blackman window of length M."""
    return _cosines(M, (0.42, 0.5, 0.08), sym, xp, device)


def blackmanharris(M, sym=True, *, xp=None, device=None):
    """Return a Blackman-Harris window of length M."""
    return _cosines(M, (0.35875, 0.48829, 0.14128, 0.01168), sym, xp, device)


def flattop(M, sym=True, *, xp=None, device=None):
    """Return a flat-top window of length M."""
    return _cosines(
        M,
        (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368),
        sym,
        xp,
        device,
    )


def nuttall(M, sym=True, *, xp=None, device=None):
    """Return a Nuttall window of length M."""
    return _cosines(
        M, (0.3635819, 0.4891775, 0.1365995, 0.0106411), sym, xp, device
    )


def boxcar(M, sym=True, *, xp=None, device=None):
    """Return a rectangular window."""
    n = _length(M, xp, device)
    return floats([1.0] * n, (n,))


def bartlett(M, sym=True, *, xp=None, device=None):
    """Return a triangular window with zero endpoints."""
    return _window(M, sym, xp, device, lambda i, n: 2 * i / (n - 1))


def triang(M, sym=True, *, xp=None, device=None):
    """Return a triangular window with nonzero endpoints."""
    return _window(
        M,
        sym,
        xp,
        device,
        lambda i, n: (2 * i + 1) / n if n % 2 == 0 else 2 * (i + 1) / (n + 1),
    )


def cosine(M, sym=True, *, xp=None, device=None):
    """Return a sine-shaped cosine window."""
    return _window(
        M, sym, xp, device, lambda i, n: math.sin(math.pi * (i + 0.5) / n)
    )


def tukey(M, alpha=0.5, sym=True, *, xp=None, device=None):
    """Return a rectangular window with cosine tapers over fraction alpha."""
    if alpha <= 0:
        return boxcar(M, sym, xp=xp, device=device)
    if alpha >= 1:
        return hann(M, sym, xp=xp, device=device)

    def evaluate(i, n):
        t = 2 * i / (alpha * (n - 1))
        return 0.5 - 0.5 * math.cos(math.pi * t) if t < 1 else 1.0

    return _window(M, sym, xp, device, evaluate)


def gaussian(M, std, sym=True, *, xp=None, device=None):
    """Return a Gaussian window with standard deviation in samples."""
    if std <= 0:
        raise ValueError("Expected a positive standard deviation")
    return _window(
        M,
        sym,
        xp,
        device,
        lambda i, n: math.exp(-0.5 * ((i - (n - 1) / 2) / std) ** 2),
    )


def kaiser(M, beta, sym=True, *, xp=None, device=None):
    """Return a Kaiser window with shape parameter beta."""
    beta = abs(float(beta))
    scaled = beta >= 700
    normalizer = _bessel.i(beta, 0, scaled)

    def evaluate(i, n):
        t = (2 * i - n + 1) / (n - 1)
        radius = math.sqrt(1 - t * t)
        ratio = _bessel.i(beta * radius, 0, scaled) / normalizer
        if not scaled:
            return ratio
        # The unscaled Bessel values can both overflow. Restore the
        # exponential ratio without subtracting nearly equal radii.
        return ratio * math.exp(-beta * t * t / (1 + radius))

    return _window(M, sym, xp, device, evaluate)


_WINDOWS = {
    f.__name__: f
    for f in (
        hann,
        hamming,
        blackman,
        blackmanharris,
        flattop,
        nuttall,
        boxcar,
        bartlett,
        triang,
        cosine,
        tukey,
        gaussian,
        kaiser,
    )
}


def get_window(window, Nx, fftbins=True, *, xp=None, device=None):
    """Select a periodic or symmetric window by name, tuple or Kaiser beta."""
    if operator.index(Nx) < 1:
        raise ValueError("Nx must be a positive integer")
    if isinstance(window, (float, int)):
        window = ("kaiser", window)
    if isinstance(window, tuple):
        name, *params = window
    else:
        name, params = window, []
    if not isinstance(name, str):
        raise TypeError("Expected a window name")
    name = name.lower()
    if name.endswith("_periodic"):
        name, fftbins = name.removesuffix("_periodic"), True
    elif name.endswith("_symmetric"):
        name, fftbins = name.removesuffix("_symmetric"), False
    if name not in _WINDOWS:
        raise ValueError(f"Unknown window {name!r}")
    if name in ("gaussian", "kaiser") and not params:
        raise ValueError("Window requires a shape parameter")
    return _WINDOWS[name](Nx, *params, sym=not fftbins, xp=xp, device=device)
