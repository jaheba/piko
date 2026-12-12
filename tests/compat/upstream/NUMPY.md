# Upstream NumPy tests

The runner uses the tests shipped with [NumPy 2.5.5](https://github.com/numpy/numpy/tree/afcbc6d21a88a7b59c5bfe115198e24ed51b3dae/numpy), pinned by `uv.lock`. NumPy is a development dependency. No test sources are copied or edited.

The ordinary Piko test suite runs a selected set of upstream cases in a separate pytest process. Run the same selection directly to see individual test names.

```sh
uv run --locked python tests/compat/upstream/run_numpy.py -v
```

For a broader compatibility check, run the selected classes with NumPy as a control and then with Piko. The Piko run includes known failures and returns a nonzero exit status when cases fail.

```sh
uv run --locked python tests/compat/upstream/run_numpy.py --broad --control -q
uv run --locked python tests/compat/upstream/run_numpy.py --broad -q --tb=short
uv run --locked python tests/compat/upstream/run_numpy.py --broad -k TestDiff -v
```

For a separate diagnostic, convert returned arrays and numeric scalars to NumPy before the assertions run.

```sh
uv run --locked python tests/compat/upstream/run_numpy.py --broad --numpy-results -q
```

This helps identify assertions that depend on NumPy types, including comparisons that use scalar truth testing on a Piko array. The conversion can hide differences in identity, subclass and view behavior. It leaves exceptions unchanged. Count these results separately from the ordinary run.

## What a pass means

Each upstream class maps to one operation in `CLASSES`. The Piko run redirects both direct imports and calls through the test module's `np` name for that operation alone. NumPy still constructs inputs, computes reference values and runs its original assertions. A guard checks that each case calls Piko. The runner excludes `TestWhere.test_largedim` in both modes because it only exercises NumPy's `ndarray.nonzero` method.

This checks individual functions with upstream inputs. It does not measure a wholesale package replacement. Failures can involve unsupported signatures, dtypes, subclass behavior, or assertion helpers that expect NumPy array identity. An exception test can pass for the wrong reason, so cover successful calls with the same keywords in direct tests as well. NumPy's own `AxisError` and `piko.np.exceptions.AxisError` are distinct classes.

Keep direct Piko array comparisons in [test_np.py](../test_np.py). To extend coverage, add an upstream class and its operation, check the control and broad runs, then list the supported methods in `CASES`. Set the entry to `None` to include the whole class. Pytest retains their original parametrization. Recheck the selection when upgrading NumPy.
