"""Pure Python subset of the SciPy API for Piko arrays."""

from importlib import import_module

__all__ = [
    "cluster",
    "fft",
    "integrate",
    "interpolate",
    "linalg",
    "ndimage",
    "optimize",
    "signal",
    "sparse",
    "spatial",
    "special",
    "stats",
]


def __getattr__(name):
    """Import only the requested scientific submodule."""
    if name in __all__:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Expose available submodules to introspection before they are loaded."""
    return sorted(set(globals()).union(__all__))
