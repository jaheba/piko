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

# An entry of None selects every method in the class. Leave out methods
# requiring platform-specific extended precision or native result types.
CASES = {
    "hstack": None,
    "vstack": None,
    "linspace": (
        "basic",
        "corner",
        "type",
        "dtype",
        "start_stop_array",
        "complex",
        "equivalent_to_arange",
        "retstep",
        "object",
        "round_negative",
        "any_step_zero_and_not_mult_inplace",
    ),
    "argwhere": ("nd", "2D"),
    "where": (
        "exotic",
        "ndim",
        "dtype_mix",
        "foreign",
        "error",
        "scalar_overflow",
        "empty_result",
        "kwargs",
    ),
    "interp": (
        "exceptions",
        "empty_x",
        "basic",
        "right_left_behavior",
        "scalar_interpolation_point",
        "non_finite_behavior_exact_x",
        "non_finite_any_nan",
        "non_finite_inf",
        "non_finite_half_inf_xf",
        "non_finite_half_inf_x",
        "non_finite_half_inf_f",
        "if_len_x_is_small",
        "period",
    ),
    "diff": ("basic", "nd", "times"),
    "trim_zeros": None,
    "median": (
        "axis_keyword",
        "overwrite_keyword",
        "array_like",
        "out",
        "out_nan",
        "empty",
        "object",
        "extended_axis_empty_kept_dim",
        "keepdims",
        "keepdims_out",
        "nat_behavior",
    ),
    "expand_dims": (
        "functionality",
        "axis_tuple",
        "repeated_axis",
        "subclasses",
    ),
    "tile": ("tile_one_repetition_on_array_gh4679", "empty", "kroncompare"),
    "pad": None,
    "eye": ("uint64", "diag", "2d", "diag2d"),
    "isnan": None,
    "isfinite": None,
}


class _Namespace:
    # Preserve NumPy's lazy imports, fixtures and expected-value calculations.
    def __getattr__(self, name):
        return getattr(numpy, name)


def _numpy_result(value):
    """Diagnose tests that require native NumPy result types."""
    if isinstance(value, np.ma.MaskedArray):
        return numpy.ma.array(
            numpy.asarray(value.data), mask=numpy.asarray(value.mask)
        )
    if isinstance(value, np.ndarray):
        return numpy.asarray(value)
    if isinstance(value, np.number):
        return numpy.dtype(value.dtype.name).type(value.item())
    if isinstance(value, tuple):
        return tuple(_numpy_result(v) for v in value)
    return value


class _Operations:
    def __init__(self, numpy_results):
        self.numpy_results = numpy_results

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
            result = operation(*args, **kwargs)
            return _numpy_result(result) if self.numpy_results else result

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
            if broad or CASES.get(operation, ()) is None:
                yield node
            else:
                for method in CASES.get(operation, ()):
                    yield f"{node}::test_{method}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--broad", action="store_true", help="include known failures"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--numpy-results",
        action="store_true",
        help="convert Piko results to NumPy for type-sensitive assertions",
    )
    mode.add_argument(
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
        pytest.main(
            args,
            plugins=[]
            if options.control
            else [_Operations(options.numpy_results)],
        )
    )
