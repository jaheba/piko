"""Run selected tests from the NumPy 2.5.5 wheel pinned in uv.lock."""

import argparse
from pathlib import Path

import numpy
import pytest

from piko import np

# Map each upstream class to the operation being checked. The default run
# selects individual methods. --broad runs all methods in these classes.
ROOT = Path(numpy.__file__).parent
CLASSES = {
    "_core/tests/test_shape_base.py": {
        "TestHstack": "hstack",
        "TestVstack": "vstack",
    },
    "_core/tests/test_function_base.py": {"TestLinspace": "linspace"},
    "_core/tests/test_numeric.py": {"TestArgwhere": "argwhere"},
    "_core/tests/test_multiarray.py": {
        "TestRepeat": "repeat",
        "TestWhere": "where",
    },
    "lib/tests/test_function_base.py": {
        "TestInterp": "interp",
        "TestDiff": "diff",
        "TestTrimZeros": "trim_zeros",
        "TestMedian": "median",
    },
    "lib/tests/test_shape_base.py": {
        "TestExpandDims": "expand_dims",
        "TestTile": "tile",
    },
    "lib/tests/test_arraypad.py": {"TestConstant": "pad"},
    "lib/tests/test_twodim_base.py": {"TestEye": "eye"},
    "lib/tests/test_type_check.py": {
        "TestIsnan": "isnan",
        "TestIsfinite": "isfinite",
        "TestNanToNum": "nan_to_num",
    },
}

_STACK = ("non_iterable", "empty_input", "0D_array", "1D_array", "2D_array")
_REAL = ("goodvalues", "posinf", "neginf", "ind", "integer")
CASES = {
    "hstack": _STACK,
    "vstack": (*_STACK, "2D_array2"),
    "linspace": (
        "basic",
        "corner",
        "type",
        "dtype",
        "equivalent_to_arange",
        "round_negative",
    ),
    "argwhere": ("nd", "2D"),
    "where": ("ndim", "dtype_mix", "foreign", "error", "empty_result"),
    "interp": ("basic", "scalar_interpolation_point", "if_len_x_is_small"),
    "diff": ("basic", "nd"),
    "trim_zeros": ("size_zero", "trim_arg"),
    "median": (
        "axis_keyword",
        "array_like",
        "extended_axis_empty_kept_dim",
        "keepdims",
    ),
    "expand_dims": ("functionality",),
    "tile": ("tile_one_repetition_on_array_gh4679", "empty", "kroncompare"),
    "pad": (
        "check_constant_zeros",
        "check_constant_float",
        "check_constant_float2",
        "check_large_integers",
    ),
    "eye": ("diag", "2d", "diag2d"),
    "isnan": _REAL,
    "isfinite": _REAL,
}


class _Namespace:
    # Preserve NumPy's lazy imports, fixtures and expected-value calculations.
    def __getattr__(self, name):
        return getattr(numpy, name)


class _Operations:
    @pytest.fixture(autouse=True)
    def substitute(self, request, monkeypatch):
        module = request.module
        path = request.path.relative_to(ROOT).as_posix()
        name = CLASSES[path][request.cls.__name__]
        operation = getattr(np, name)
        called = False

        def run(*args, **kwargs):
            nonlocal called
            called = True
            return operation(*args, **kwargs)

        # Only patch this test module, including any direct function import.
        # NumPy's assertion helpers must continue using the real NumPy module.
        namespace = _Namespace()
        setattr(namespace, name, run)
        monkeypatch.setattr(module, "np", namespace)
        if hasattr(module, name):
            assert getattr(module, name) is getattr(numpy, name)
            monkeypatch.setattr(module, name, run)

        yield

        assert called, f"upstream test did not call piko.np.{name}"


def _nodes(broad):
    for path, classes in CLASSES.items():
        for cls, operation in classes.items():
            node = f"{ROOT / path}::{cls}"
            if broad:
                yield node
            else:
                for method in CASES.get(operation, ()):
                    yield f"{node}::test_{method}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--broad", action="store_true", help="include known failures"
    )
    parser.add_argument(
        "--control", action="store_true", help="run against NumPy"
    )
    options, extra = parser.parse_known_args()

    # This method only calls ndarray.nonzero(), never the where operation.
    args = [
        "-p",
        "no:cacheprovider",
        f"--rootdir={ROOT}",
        "--deselect=_core/tests/test_multiarray.py::TestWhere::test_largedim",
        *_nodes(options.broad),
        *extra,
    ]
    raise SystemExit(
        pytest.main(args, plugins=[] if options.control else [_Operations()])
    )
