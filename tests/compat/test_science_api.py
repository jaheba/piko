"""Keep the optional science package within the public SciPy API."""

from types import ModuleType

import pytest
import scipy

from piko import science


def check_exports(module, reference):
    assert len(module.__all__) == len(set(module.__all__))
    for name in module.__all__:
        actual = getattr(module, name)
        expected = getattr(reference, name)
        if isinstance(actual, ModuleType):
            assert isinstance(expected, ModuleType)
            check_exports(actual, expected)
        else:
            assert callable(actual) == callable(expected), (
                module.__name__,
                name,
            )


@pytest.mark.parametrize("name", science.__all__)
def test_science_exports(name):
    check_exports(getattr(science, name), getattr(scipy, name))
