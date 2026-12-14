---
hide:
  - navigation
---

# Piko API reference

The examples use `import piko as pk`. See
[Using Piko](usage.md) for complete CPython and Monty queries.

Starting with 0.3.1, each distribution ships type stubs for its own API
(`piko`, `piko.np`, or `piko.parquet`). Type checkers can
infer return types for calls such as `frame["name"]` (`Series`) and
`frame[["name"]]` (`DataFrame`). Array shapes and element types are
determined at runtime.

## Column types

| Type name | Python values |
| --- | --- |
| `Boolean` | `bool` |
| `Int8`, `Int16`, `Int32`, `Int64`, `Int128` | Signed integers with the indicated bit width |
| `UInt8`, `UInt16`, `UInt32`, `UInt64`, `UInt128` | Nonnegative integers with the indicated bit width |
| `Float16`, `Float32`, `Float64` | Python `float` values rounded to the declared precision |
| `String` | `str` |
| `Binary` | Arbitrary Python `bytes` |
| `Decimal(precision=38, scale=0)` | Finite `decimal.Decimal` values with up to 76 digits and an exact scale |
| `DatetimeNs`, `DatetimeNsUTC` | Signed 64-bit nanoseconds since 1970-01-01, naive or UTC |
| `TimeNs` | Integer nanoseconds since midnight, less than one day |
| `Map(key, value)` | Ordered pairs with non-null keys and nullable values |
| `Null` | `None` |
| `Date`, `Datetime`, `Duration` | Python `datetime.date`, `datetime.datetime`, and `datetime.timedelta` |
| `List(T)` | A list of values of type `T`, with optional `None` elements |
| `Struct(fields)` | A dictionary with typed and ordered fields, with optional null field values |

A column has one type for its non-null values and may also contain `None`. The
type names are string constants exported by Piko, such as `pk.Int64`. Piko
infers `Null` for empty and all-null columns and `List(Null)` for list columns
with no non-null elements. Operations that produce an empty frame retain
their output schema. Grouped collection also produces list columns.

Declare maps explicitly with `pk.Map(key_type, value_type)`. Input cells can
be mappings, lists of pairs or lists of dictionaries with `key` and `value`
fields. Piko exports the last form to preserve duplicate keys and order.
Polars 2.2 exports a Python dictionary and keeps the last value for each key.
A dictionary without a declared map type still infers a struct.

Decimal inference uses the greatest fractional scale in the column and at
least 38 digits of precision. An explicit decimal dtype also accepts integer
and string inputs. Values that would need rounding or overflow are rejected.
The nanosecond types use integer cells so they preserve the exact counts
when Python's datetime objects would truncate them.

### Numeric widths

Python integer columns default to `Int64`. For larger values, Piko uses
the first of `UInt64`, `Int128`, and `UInt128` that covers the entire column.
Piko checks the full range regardless of input order. Polars can reject some
mixed ranges depending on which value appears first. Python floating-point
columns default to `Float64`. CSV inference has separate rules described below.

```python
frame = pk.DataFrame(
    {"id": [2**63, 2**63 + 1], "score": [255, None]},
    schema_overrides={"score": pk.UInt8},
)
assert frame.dtypes == [pk.UInt64, pk.UInt8]
assert frame.select(pk.col("score").sum()).dtypes == [pk.Int64]
assert frame["score"].cast(pk.Int8, strict=False).to_list() == [None, None]
```

Widths govern valid values and result types. Piko uses ordinary Python
lists, so choosing a smaller dtype does not guarantee a smaller allocation.
Integer overflow raises `OverflowError`, including in arithmetic where
Polars can wrap. With `strict=False`, out-of-range casts produce null.
String-to-number casts reject surrounding whitespace, underscores and
non-ASCII digits. Unsigned casts also reject a leading minus sign, even in
`"-0"`.

Floating-point arithmetic uses Python floats and rounds results to the
output precision. Float16 and Float32 products round after each multiplication.
Sums, variances and standard deviations can differ from Polars because of
intermediate rounding and summation order.

## Numeric arrays

The optional `piko-np` distribution provides `piko.np` on CPython.
It implements a pure-Python subset of the NumPy array API and only
depends on the matching version of `piko-piko`. Use `from piko import np`
or `import piko.np as np`. Array conversions also require `piko-np`,
including when the input is a NumPy array. Ordinary dataframe operations
work with the core package alone.

```python
import piko as pk
from piko import np

points = pk.DataFrame({"x": [3, 5], "y": [4, 12]})
a = points.to_numpy()
assert a.shape == (2, 2)
assert a.mean(axis=0).tolist() == [4.0, 8.0]
centered = a - a.mean(axis=0)
assert centered.tolist() == [[-1.0, -4.0], [1.0, 4.0]]

distance = np.linalg.norm(a, axis=1)
result = points.with_columns(distance=distance).filter(distance > 10)
assert result.rows() == [(5, 12, 13.0)]
assert pk.from_numpy(a, schema=["x", "y"]).equals(points)
```

### Converting columns and frames

- `Series.to_numpy(*, dtype=None)` returns a vector. `DataFrame.to_numpy(*, dtype=None)`
  returns a matrix of shape `(height, width)` in column-name order. These
  return mutable `piko.np.ndarray` objects. `np.asarray(series)` and
  `np.asarray(frame)` perform the same conversions.
- `pk.from_numpy(data, schema=None, *, schema_overrides=None, orient=None)`
  and `pk.DataFrame(data)` accept a vector as one column or a matrix as
  rows. Use `orient="col"` to treat the first axis as columns. A schema
  matching only the first axis also selects columns when orientation is omitted.
- `pk.Series(a)`, `pk.Series("x", a)`, `pk.DataFrame({"x": a})` and named
  columns in `select` and `with_columns` accept vectors. `Series.filter`
  and `DataFrame.filter` accept Boolean vectors.
- Conversions between arrays and Piko tables copy data in both directions.
  The same inputs accept numeric NumPy arrays when NumPy is installed.
  Use `numpy.asarray(a)` to copy a Piko array into NumPy.

Supported columns are Boolean, signed and unsigned 8–64 bit integers,
16–64 bit floats and Null. A matrix uses one common numeric dtype. Nulls
become NaN, promoting nullable integer and Boolean columns to float64.
Converting back preserves NaN as a floating-point value. Promotion to a
float can lose precision for large integers. Cast other column types before
export. Requesting integer or Boolean output with nulls raises `ValueError`.

### Array operations

| Purpose | Supported API |
| --- | --- |
| Create | `array`, `asarray`, `arange`, `linspace`, `zeros`, `ones`, `zeros_like`, `ones_like`, scalar `full`, `eye`, `empty` (zeros for numeric arrays, `None` for objects) |
| Inspect and convert | `shape`, `ndim`, `size`, `dtype`, `issubdtype`, `item()`, `tolist()`, `astype(dtype, copy=True)`, `copy`, `array_equal` |
| Reshape | `reshape` with one inferred dimension, `transpose`, `.T`, `squeeze`, `expand_dims`, `ravel`, `.flatten()`, `tile`, `repeat`, constant `pad` |
| Combine | `concatenate`, `append`, numeric `r_`, `stack`, `hstack`, `vstack` |
| Select | `where` with one or three arguments, `nonzero`, `flatnonzero`, `argwhere`, `take`, `searchsorted`, `trim_zeros` with optional axes |
| Compute | Arithmetic, comparisons, `&`, `\|`, `~`, `greater`, `invert`, `clip`, `round`, `abs`, `sqrt`, `square`, `mod`, `exp`, `log`, `log10`, `sin`, `cos`, linear and periodic `interp` |
| Cumulative and pairwise | `diff`, `cumsum`, `minimum`, `maximum`, `minimum.accumulate`, `maximum.accumulate` |
| Reduce | `sum`, `mean`, `min`, `max`, `std`, `var`, `median`, scalar `percentile`, `argmin`, `argmax`, `all`, `any` |
| Missing values | `nan`, `inf`, `isnan`, `isfinite`, `isnat`, `nan_to_num`, `nanmean`, `nansum`, `nanmin`, `nanmax`, `nanmedian`, `ma` |
| Order | `sort`, in-place `.sort()`, `argsort`, flattened `unique` |
| Linear algebra | `@`, `matmul` and `dot` for vectors and matrices, Euclidean or Frobenius `linalg.norm` |
| Sample | `random.default_rng(seed)` with `random`, `uniform`, `normal`, `standard_normal`, `integers`, `choice` and `dirichlet` |

Dtypes compare equal to their names and to the corresponding scalar classes.
For example, `np.dtype("float32") == np.float32`. Dtypes expose `name`, `kind`,
`type` and `itemsize`. Python `bool`, `int`, `float` and `complex` select Boolean,
int64, float64 and complex128 storage. `complex64` uses two float32 components.
Numeric indexing and reductions return typed subclasses of Python numbers. Use `.item()` for a plain Python number.
`np.bool_` is Python's `bool`. Fixed-width integer array arithmetic wraps on
overflow. Floating-point operations use Python intermediates and can differ
in their last digits from NumPy. NumPy's warning and error configuration
is unsupported.

Use explicit `dtype=object` for Python objects, `"U4"` for up to four Unicode
characters or `"S4"` for up to four bytes. `datetime64` and `timedelta64`
require a fixed unit (`D`, `h`, `m`, `s`, `ms` or `us`) and use Python's
date and time range. For example, `np.diff(np.array(["2024-02-28",
"2024-03-01"], dtype="datetime64[D]"))` gives a two-day duration.
`None` represents NaT. Use `isnat` to check for it. Duration medians retain
the unit in a zero-dimensional array for scalar results. These dtypes support
storage and selection. Arithmetic and reductions are limited. Convert to
a supported column dtype before importing these arrays or complex values
into a Piko table.

Basic slices, transposes and contiguous reshapes share storage. Reshaping
a strided view can copy. `flatten()`, Boolean masks and integer gathers
produce copies. Use a single index array alongside slices, or supply
broadcastable integer coordinates for every axis. `np.asarray(a)` reuses a
Piko array when the dtype matches. Use `np.array(a)` for a copy.

Broadcasting aligns dimensions from the right. Matching lengths and axes
of length one are compatible. Reductions accept an integer axis, a tuple of
axes or `None` for the whole array. Use `keepdims=True` to retain reduced
axes with length one. `std` and `var` default to `ddof=0`. Invalid axis
indices raise `np.exceptions.AxisError`, a subclass of both `IndexError`
and `ValueError`. `median` supports `out` and computes on private copies
even when `overwrite_input=True`.

- `linspace` broadcasts the endpoints. Use `axis` to place the sample
  dimension and `retstep=True` to return the spacing as well.
- `eye(order="F")` stores columns contiguously. Inspect storage with
  `a.flags.f_contiguous` and `a.flags.c_contiguous`.
- `expand_dims` accepts multiple axes. `trim_zeros` returns a view of
  an array and preserves the sequence type for lists and tuples.
- Constant `pad` accepts a scalar, a pair, or per-axis pairs for widths
  and fill values. Later axes determine corner values.
- `hstack` and `vstack` accept `dtype` and `casting`. `diff` accepts
  `prepend` and `append` and preserves masks at the boundaries.
- `interp` accepts real sample coordinates and real or complex values.
  Use `left` and `right` outside the sample range. Specifying `period`
  wraps the coordinates and ignores both fill values.
- `nan_to_num` accepts broadcastable `nan`, `posinf` and `neginf`
  replacements. It treats complex components independently. Use
  `copy=False` to update an existing array in place.

`random.RandomState` and the module-level sampling functions also support
`seed`, `rand`, `randn`, `randint` and `random_sample`. Python's random generator
produces different sequences from NumPy. Weighted `choice` requires replacement.

### Masked arrays

Use `np.ma.array(data, mask=...)` to hide cells marked `True`, or
`np.ma.masked_invalid(data)` to hide NaNs and infinities.

```python
from piko import np

values = np.ma.masked_invalid([[2.0, np.nan], [4.0, 8.0]])
assert values.mean(axis=0).tolist() == [3.0, 8.0]
assert values.count(axis=0).tolist() == [2, 1]
assert values[0, 1] is np.ma.masked
assert values.filled(-1).tolist() == [[2.0, -1.0], [4.0, 8.0]]
```

Slices, array methods for reshaping, elementwise arithmetic and reductions
respect the mask. A fully masked sum or mean is masked. Use `.compressed()`
for a vector of visible values. `np.ma.getmaskarray`, `np.ma.count` and
`np.ma.count_masked` work on ordinary and masked arrays.
`np.ma.getdata(a)` and `np.asarray(a)` expose the underlying values without
the mask. Other operations that convert inputs with `asarray` can also
discard masks. Use `.filled(value)` to choose replacements explicitly.
Series and DataFrame constructors and `pk.from_numpy` import masked
cells as nulls and preserve numeric widths.

## Scientific computing

Install `piko-science` on CPython 3.14 or newer. This independent implementation
of a subset of the SciPy API uses `piko.np` arrays. NumPy and SciPy are optional.
See the [scientific computing recipes](recipes.md#scientific-computing-on-cpython)
for examples that use dataframes.

```python
from piko import np
from piko.science import signal, stats

samples = np.array([0, 2, 0, 1, 0, 5, 0])
peaks, info = signal.find_peaks(samples, prominence=2)
assert peaks.tolist() == [1, 5]
assert info["prominences"].tolist() == [2.0, 5.0]
assert stats.rankdata(samples[peaks]).tolist() == [1.0, 2.0]
```

Use real numeric arrays, rectangular sequences or numeric Series. Masked
inputs are unsupported. Linear algebra, Fourier transforms and selected
signal functions also accept complex data. Calculations use Python floats. Results can
differ in rounding, dtype promotion and warnings for degenerate samples.

### Statistics

Import `from piko.science import stats`. For functions accepting `nan_policy`,
choose `"propagate"` (default), `"omit"` or `"raise"`. A single integer axis
selects a dimension and `axis=None` combines all observations.

For tightly clustered samples, Piko subtracts any residual mean from the
centered values. This retains precision when the mean falls between
representable numbers. Results such as z-scores and regression slopes may
differ from SciPy when the offset is much larger than the spread.
For one-sample and independent t-tests on tightly clustered observations,
Piko subtracts a nearby common offset before averaging to retain differences
smaller than the spacing between representable means.
For extreme magnitudes, Piko rescales samples by powers of two before
computing correlations, regression coefficients, t-tests and moments.
For example, the variance below fits in a float even though the sum
of squared deviations would overflow.

```python
import math
from piko.science import stats

values = [-1e154, 1e154, -1e154, 1e154]
assert math.isclose(stats.moment(values, order=2), 1e308)
assert stats.pearsonr(values, values).statistic == 1.0
```

| Function | Supported behavior |
| --- | --- |
| `describe`, `mode` | Sample size, extrema, mean, variance, skewness and kurtosis, or the smallest most frequent value and its count. Empty slices after omission use NaN for missing statistics. |
| `kstat`, `kstatvar` | Unbiased cumulants through order four and variance estimates for the first two. |
| `trim1`, `trimboth` | Drop a proportion of observations from one or both ends. Retained values are sorted. |
| `tmean`, `tmin`, `tmax`, `tvar`, `tstd`, `tsem` | Summarize observations within value limits, with configurable endpoint inclusion. |
| `skewtest`, `kurtosistest`, `normaltest`, `jarque_bera` | Assess skewness, kurtosis or departure from normality. The Jarque–Bera p-value uses the large-sample chi-square approximation. |
| `kendalltau` | Kendall’s tau-b and tau-c. Exact tests require untied observations. The asymptotic method counts inversions in O(n log n) time. |
| `wilcoxon` | Signed ranks of differences with Wilcox, Pratt or split-zero handling. Automatic selection counts sign permutations for small tied samples. Explicit asymptotic tests also return `zstatistic`. |
| `rankdata` | One-based ranks with average, min, max, dense or ordinal ties. Flattens by default. |
| `gmean`, `hmean`, `pmean` | Geometric, harmonic and finite power means for nonnegative data. Optional floating dtype and weights that broadcast with the data. |
| `entropy` | Shannon entropy or relative entropy with automatic normalization and an optional logarithm base. |
| `zmap`, `gzscore` | Standardize against a reference sample or compute z-scores of log-transformed data. |
| `zscore` | Standardize along an axis with configurable `ddof`. Constant samples yield NaN. |
| `sem`, `median_abs_deviation` | Standard error and median absolute deviation with optional retained dimensions. MAD supports the median center and numeric or normal scale. |
| `iqr`, `trim_mean`, `percentileofscore` | Percentile ranges with linear, nearest, midpoint, lower or higher interpolation, symmetric trimming and percentile ranks within a reference vector. |
| `moment`, `skew`, `kurtosis`, `variation` | Single integer moment about the mean or a scalar center, skewness and kurtosis with optional bias correction, and signed coefficient of variation. |
| `pearsonr` | Correlation and analytic p-value, with Fisher confidence intervals. |
| `spearmanr` | Rank correlations for two or more variables. Missing observations can be dropped per pair. |
| `ranksums`, `mannwhitneyu` | Independent sample rank tests. Mann–Whitney supports exact, asymptotic and automatic p-values. The exact method assumes no ties. |
| `kruskal`, `tiecorrect` | Kruskal–Wallis test for two or more groups and a variance correction for a vector of ranks. |
| `f_oneway` | Compare group means using one-way ANOVA or Welch’s ANOVA (`equal_var=False`). |
| `bartlett`, `levene` | Compare group variances. Levene’s test accepts median, mean and trimmed centers. Trimming affects only the center. |
| `linregress` | Least-squares slope, intercept, correlation, p-value and both standard errors. |
| `ttest_1samp`, `ttest_rel` | Compare a sample to a scalar population mean or test paired differences. |
| `ttest_ind`, `ttest_ind_from_stats` | Pooled or Welch tests. Raw samples support symmetric trimming and broadcast non-sample dimensions. Supply scalar summaries when using `ttest_ind_from_stats`. |
| `binomtest` | Exact binomial test with integer success and trial counts. The result’s `proportion_ci()` method supports exact, Wilson and continuity-corrected Wilson intervals. |
| `chi2_contingency`, `contingency.chi2_contingency` | Test independence in a frequency table. Returns the statistic, p-value, degrees of freedom and expected frequencies. |
| `contingency.margins`, `contingency.expected_freq`, `contingency.association` | Marginal totals and expected frequencies for multidimensional tables. Nominal association for integer matrices supports Cramér, Tschuprow and Pearson coefficients. |
| `fisher_exact` | Exact conditional test on a two-by-two table of nonnegative integer counts, returning the sample odds ratio and a one- or two-sided p-value. |
| `bootstrap` | Percentile, basic and bias-corrected and accelerated (BCa) confidence intervals. Degenerate BCa estimates return NaN with a `DegenerateDataWarning`. |
| `permutation_test` | Independent partitions, within-sample pairings, swaps between paired observations and one-sample sign changes. A NaN observed statistic gives a NaN p-value for that slice. |
| `false_discovery_control` | Benjamini–Hochberg and Benjamini–Yekutieli adjustments along an axis or across all p-values. |
| `ks_1samp`, `ks_2samp`, `kstest` | Kolmogorov–Smirnov tests with location and sign. Supply observed data and a callable CDF, a continuous distribution name supported here (`kstest`), or a second sample. No sampling from generators. |
| `ecdf` | Empirical distribution and survival functions for uncensored samples. Supports `evaluate` and linear or log-log Greenwood confidence intervals. No plotting. |
| `wasserstein_distance`, `energy_distance` | Distances between one-dimensional distributions with optional nonnegative weights. |
| `chisquare`, `power_divergence` | Category counts with uniform or supplied expected frequencies and scalar degrees-of-freedom adjustment. Choose a numeric power or a named divergence statistic. |

Correlation, regression, binomial and t-tests accept `alternative="two-sided"`, `"less"` or `"greater"`.
For Pearson correlation and linear regression, match the sample length along the selected axis. Other dimensions broadcast.
Resampling methods are unsupported.

KS tests assume continuous distributions. For one sample the finite distribution
uses a matrix calculation for small problems and series approximations in
the large-sample and tail regions. For two samples `auto` uses exact path
probabilities up to 10,000 observations in each sample. Unequal lengths
can require quadratic time. Use `method="asymp"` for faster estimates.

Raw-sample t-tests return a statistic and p-value with additional
`df` and `confidence_interval()` attributes. For independent groups,
use `equal_var=False` for Welch’s test.

```python
from piko.science import stats

before = [4, 8, 6, 9, 7]
after = [3, 5, 6, 8, 6]
result = stats.ttest_rel(before, after)
assert result.df == 4
low, high = result.confidence_interval()
assert low < 1.2 < high
```

#### Resampling

Supply one real scalar statistic per sample slice. Callbacks that accept
`axis` receive batches with the sample dimension last. Set
`vectorized=False` to call the statistic on individual 1D arrays.
Set `batch` to control temporary storage. The default adapts to sample
size. Use `rng` with an integer seed or a Piko generator for reproducible
random draws. Random streams differ from SciPy's.

```python
from piko import np
from piko.science import stats

sample = [2., 4., 5., 8., 13.]
result = stats.bootstrap((sample,), np.mean, n_resamples=999, rng=42)
assert result.bootstrap_distribution.shape == (999,)
low, high = result.confidence_interval
assert low < np.mean(sample) < high

test = stats.permutation_test(
    (sample,), np.mean, permutation_type="samples", alternative="greater"
)
assert test.null_distribution.shape == (32,)
assert test.pvalue == 1/32
```

With `paired=True`, bootstrap uses the same resampled indices for each
input. To change confidence levels without drawing again, pass the
previous result as `bootstrap_result` with `n_resamples=0`. Permutation
tests enumerate all arrangements when `n_resamples` reaches their count.
The returned null distribution has one entry per arrangement, so exact
tests can require substantial memory. BCa intervals use the midpoint
rank of the observed statistic among resamples. Small differences in
callback arithmetic can change which values tie, especially with few
observations, and can affect the resulting interval.

#### Probability distributions

Use `stats.norm` for a normal distribution or `stats.expon` for an exponential.
Other location-scale families include `stats.uniform`, `stats.cauchy`,
`stats.laplace`, `stats.logistic`, `stats.gumbel_r` and `stats.gumbel_l`.
For nonnegative measurements, `stats.rayleigh` and `stats.halfnorm` have
a lower support bound of `loc`. For `stats.lognorm(s, scale=exp(mu))`,
`s` is the standard deviation and `mu` is the mean in log space.
`stats.truncnorm(a, b)` uses standardized bounds. For limits `lo` and `hi`,
pass `a=(lo-loc)/scale` and `b=(hi-loc)/scale`. Infinite bounds are allowed.
`stats.t` and `stats.chi2` take positive degrees of freedom (`df`).
`stats.gamma` takes a positive shape (`a`), `stats.beta` takes two (`a`, `b`),
and `stats.f` takes numerator and denominator degrees of freedom (`dfn`, `dfd`).
Pass `loc` and `scale` to an individual method or fix the parameters once.
Scalar and array parameters broadcast with the query values.

For reproducible draws, pass an integer seed or a Piko generator as
`random_state`. The stream differs from NumPy's. Pass `size` by keyword
on an unfrozen distribution. The requested shape must accommodate the
broadcast parameters, e.g. `stats.norm.rvs(loc=[1, 2], size=(10, 2))`.

For discrete counts, `stats.binom(n, p)` models successes in `n` independent
trials and `stats.poisson(mu)` takes a nonnegative mean. Both accept `loc`
and omit `scale`. As in SciPy, the discrete quantile at zero is one step
below the lower support limit. Log probabilities can stay finite in
extreme tails where SciPy 1.18 underflows to negative infinity.

| Methods | Result |
| --- | --- |
| `pdf`, `logpdf` | Density or log density of a continuous distribution |
| `entropy` | Differential entropy in nats for continuous distributions |
| `rvs` | Draw samples with optional `size` and `random_state` |
| `pmf`, `logpmf` | Probability mass or log mass of a discrete distribution |
| `cdf`, `sf`, `logcdf`, `logsf` | Lower or upper tail probability, optionally in log space |
| `ppf`, `isf`, `interval`, `support` | Quantiles, central intervals and support limits |
| `mean`, `median`, `var`, `std`, `stats` | Summary statistics. Use `moments="mvsk"` to include skewness and excess kurtosis. |

```python
from piko.science import stats

readings = stats.norm(loc=100, scale=5)
assert readings.cdf(100) == 0.5
assert readings.sf(140) > 0
```

#### Multivariate normals and density estimation

`stats.multivariate_normal` accepts a mean vector and scalar, diagonal or
full covariance. Query points have coordinates on the **last axis**.
Use `pdf`, `logpdf`, `cdf`, `logcdf`, `entropy`, `marginal` and `rvs` directly
or freeze the parameters to reuse the eigendecomposition. With
`allow_singular=True`, densities use the nonzero eigenvalues and vanish
outside the support. `fit` estimates mean and covariance from observations
in rows and accepts `fix_mean` and `fix_cov`. SciPy covariance objects are
unsupported.

`stats.gaussian_kde` takes observations in **columns**. Set `weights`
and select Scott's or Silverman's rule, a positive scalar bandwidth
factor, or a callable. Use `set_bandwidth` to change it. The model
requires nonsingular sample covariance. It supports `evaluate` (also
`pdf` and direct calls), `logpdf`, `marginal`, `resample`, `integrate_box_1d`,
`integrate_box`, `integrate_gaussian` and `integrate_kde`. The fitted model
caches centered, whitened samples. Large batches of one-dimensional
density queries reuse local polynomial expansions. Log densities use
direct shifted sums even in the far tails.

Box probabilities use `lower_limit` for the lower endpoints of a normal CDF.
Independent dimensions factor out. Correlated blocks of two or three
variables use deterministic quadrature. Larger blocks use randomly shifted
Halton points. Supply `rng` for repeatability and `maxpts` to bound the number
of points per block and query. The requested tolerances are estimates.
Very small probabilities may lose relative accuracy or underflow before
`logcdf` takes the logarithm. Random samples use Piko's generator and
differ from SciPy for the same seed.

```python
from math import isclose
from piko.science import stats

cloud = stats.multivariate_normal(cov=[[1, 0.5], [0.5, 1]])
assert isclose(cloud.cdf([0, 0]), 1 / 3)
density = stats.gaussian_kde([-2, -1, 1, 2])
assert isclose(density.integrate_box_1d(0, float("inf")), 0.5)
```

### Special functions

Import `from piko.science import special`. Elementwise functions accept
real scalars or broadcastable arrays. Functions with an `out` parameter accept a floating Piko array
to store the result. Other NumPy ufunc keywords are unsupported.

| Group | Functions |
| --- | --- |
| Logistic transforms | `expit`, `log_expit`, `logit` |
| Kolmogorov and Smirnov survival functions and inverses | `kolmogorov`, `kolmogi`, `smirnov`, `smirnovi` |
| Normal and Student probabilities | `ndtr`, `ndtri`, `ndtri_exp`, `log_ndtr`, `stdtr`, `stdtrit` |
| Error functions | `erf`, `erfc`, `erfcx`, `erfinv`, `erfcinv` |
| Gamma functions | `gamma`, `loggamma`, `rgamma`, `gammaln`, `gammasgn`, `multigammaln` (positive integer dimension), `gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv` |
| Bessel functions of orders zero and one | `j0`, `j1`, `y0`, `y1`, `i0`, `i1`, `k0`, `k1`. Use `i0e`, `i1e` to include a factor of exp(−abs(x)) and `k0e`, `k1e` to include exp(x). |
| Elliptic integrals | `ellipk`, `ellipkm1`, `ellipe`, `ellipkinc`, `ellipeinc`. Use the parameter m, or its complement 1−m for `ellipkm1`. |
| Jacobi elliptic functions | `ellipj(u, m)` for 0 ≤ m ≤ 1 returns sn, cn, dn and amplitude. Use a tuple of four arrays or `None` entries for `out`. |
| Carlson symmetric integrals | `elliprc`, `elliprf`, `elliprd`, `elliprg`, `elliprj` for real arguments, including principal values for a negative final argument in RC and RJ |
| Gamma derivatives | `digamma` (also `psi`), `polygamma` for integer orders 0 to 170 |
| Zeta functions | `zeta(x)` for Riemann zeta, `zeta(x, q)` for Hurwitz zeta with x > 1, `zetac` for Riemann zeta minus one |
| Combinatorics | `binom`, `comb`, `perm`, `factorial`, `factorial2`, `factorialk` |
| Beta functions | `beta`, `betaln`, `betainc`, `betaincc`, `betaincinv`, `betainccinv` |
| Entropy and logarithmic products | `entr`, `rel_entr`, `kl_div`, `xlogy`, `xlog1py` |

Use `exact=True` with integer inputs to get exact factorials. Arrays use
object storage when values exceed signed 64-bit range. Factorials support
`extend="zero"` only. Exact `comb` and `perm` take scalar inputs. Use
`binom` for the real extension, including fractional arguments.

`zetac` retains small positive tails beyond the cutoff in SciPy 1.18.
For odd integer exponents and negative half-integer shifts, `zeta`
cancels opposite terms analytically to avoid loss of precision.

For `gammaincinv` and `gammainccinv`, use a positive finite shape
and probabilities in [0, 1]. Out-of-range probabilities give NaN.
Large shapes use a uniform asymptotic expansion. Far from the mean,
some results differ from SciPy 1.18 when its lower tail loses precision.

`softmax`, `log_softmax` and `logsumexp` use all entries by default or
an integer axis or tuple of axes. `logsumexp` supports broadcastable real weights
`b`, `keepdims` and `return_sign`. Use `log_softmax` for log probabilities
when the corresponding probabilities might underflow.

```python
from piko.science import special

assert special.log_softmax([1000, 0]).tolist() == [0.0, -1000.0]
```

### Dense linear algebra

Import `from piko.science import linalg`. Supply a real or complex matrix
with two dimensions and a vector or matrix of right-hand sides. Inputs
are checked for finite values by default. Overwrite flags are accepted
as hints. The current solvers use private copies.

| Function | Supported behavior |
| --- | --- |
| `norm`, `issymmetric`, `ishermitian` | Vector and matrix norms, including spectral and nuclear norms, and square matrix symmetry checks with optional tolerances. |
| `solve`, `inv` | General, diagonal, upper or lower triangular, symmetric, Hermitian and positive-definite systems. Use `assume_a` to select the structure. For symmetric, Hermitian or positive-definite matrices, `lower` selects which triangle to read. |
| `block_diag`, `fiedler` | Assemble a dense block diagonal matrix with broadcast batch axes or compute all pairwise absolute differences along a final axis. |
| `hadamard`, `helmert`, `dft` | Construct a power-of-two Hadamard matrix, orthonormal contrasts or a dense Fourier matrix. For transforming data directly, use `fft.fft`. |
| `hilbert`, `invhilbert`, `pascal`, `invpascal` | Construct Hilbert and Pascal matrices or their inverses. Exact integer results use object storage above order 14 for inverse Hilbert and 34 for Pascal matrices. |
| `companion`, `fiedler_companion`, `leslie`, `convolution_matrix` | Build polynomial companions from descending coefficients, population projections or matrices for full, same or valid convolution. Input vectors occupy the final axis. |
| `toeplitz`, `hankel`, `circulant` | Construct structured matrices from defining vectors. Toeplitz defaults to a conjugate first row and Hankel to a zero last row after the first entry. |
| `solve_toeplitz`, `matmul_toeplitz` | Pass a column or a `(column, row)` pair. Levinson recursion requires nonsingular leading principal minors. Multiplication supports rectangular matrices and uses FFTs for large inputs. |
| `solve_circulant` | Solve by Fourier diagonalization. Batch dimensions broadcast. Select `singular="lstsq"` to discard frequency components below the tolerance. |
| `solve_banded` | Pass `(lower, upper)` and the packed diagonals with `ab[upper + i - j, j] = a[i, j]`. Partial pivoting stays within the lower band. |
| `solveh_banded`, `cholesky_banded`, `cho_solve_banded` | Solve positive-definite Hermitian banded systems or reuse a packed Cholesky factor. The main diagonal is the last row in upper storage and the first row with `lower=True`. |
| `solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov` | Solve matrix equations through Schur factors. The default discrete solver works directly in triangular coordinates. The optional bilinear transformation requires nonsingular A + I. Nearly singular triangular equations warn and perturb small denominators. |
| `solve_triangular` | Solve a triangular system with optional unit diagonal, transpose or conjugate transpose. |
| `sinm`, `cosm`, `tanm`, `sinhm`, `coshm`, `tanhm` | Trigonometric and hyperbolic matrix functions. These and `expm` accept batches with square matrices on the last two axes. |
| `expm`, `expm_frechet` | Matrix exponential of a finite square matrix and its directional derivative. The default method differentiates the scaling and squaring algorithm. `method="blockEnlarge"` evaluates a doubled block matrix. |
| `det` | Determinant of a square matrix with pivoting and exponent scaling. |
| `lu`, `lu_factor`, `lu_solve` | Pivoted LU decomposition of rectangular matrices. Reuse packed factors to solve square systems, including transposed and conjugate-transposed systems. |
| `hessenberg`, `schur`, `rsf2csf` | Unitary similarity reduction to upper Hessenberg, real quasi-triangular or complex triangular form. The columns of `Z` form an orthonormal basis. Schur sorting and explicit workspace sizes are unsupported. |
| `eig`, `eigvals` | General eigenvalues with optional left and right eigenvectors. For a second matrix `b`, a pivoted LU solve reduces the problem to an ordinary one. Use a nonsingular, well-conditioned `b`. Homogeneous eigenvalues use a denominator of one. |
| `eigh_tridiagonal`, `eigvalsh_tridiagonal` | Real symmetric matrices given by the diagonal and one adjacent diagonal. Select all eigenvalues, an inclusive index range (`select="i"`) or a value range open on the left (`select="v"`). Only the default driver is supported. |
| `eigh`, `eigvalsh`, `pinvh` | Symmetric and Hermitian eigenproblems, eigenvalues alone and Hermitian pseudoinverses. Select by inclusive index range or by a value interval open on the left. Generalized problems accept a positive-definite second matrix and types 1–3. Only the default driver is supported. |
| `polar`, `orthogonal_procrustes`, `subspace_angles` | Left or right polar decomposition, best unitary alignment and descending principal angles between column spaces. |
| `sqrtm` | Principal matrix square root on the final two axes. A negative real eigenvalue can give complex output. A singular triangular problem with no principal root raises `LinAlgError`. |
| `svd`, `svdvals`, `diagsvd` | Full or reduced singular value decomposition, singular values alone and rectangular diagonal matrices. |
| `pinv`, `lstsq` | Moore–Penrose pseudoinverse and minimum-norm linear least squares. Rank thresholds discard small singular values. |
| `orth`, `null_space` | Orthonormal bases for the column space and right null space. |
| `qr_update`, `qr_insert`, `qr_delete` | Apply a rank-one or rank-k change, insert or delete rows or columns of full or economic QR factors. Givens rotations preserve triangular structure. |
| `qr` | Full, economic, triangular-only or raw Householder factors. Optional column pivoting returns the permutation indices. Explicit workspace sizing is unsupported. |
| `cholesky`, `cho_factor`, `cho_solve` | Upper or lower factors of positive-definite matrices and solves with those factors. |

The singular value routines use one-sided Jacobi rotations and support
only the default driver options. Singular vectors may differ by sign,
phase or basis within repeated singular values. For overdetermined systems,
`lstsq` returns the residual sum of squares per right-hand side or NaN
when column rank is deficient. Other nonempty systems return an empty
residual vector.

A singular solve raises `linalg.LinAlgError`. A zero pivot in `lu_factor`
issues `linalg.LinAlgWarning`. Condition number warnings are unsupported.

```python
import math
from piko.science import linalg

a = [[4.0, 1.0], [1.0, 3.0]]
factor = linalg.cho_factor(a)
first = linalg.cho_solve(factor, [6.0, 7.0])
second = linalg.cho_solve(factor, [1.0, 3.0])
assert math.isclose(first[0], 1.0)
assert math.isclose(second[1], 1.0)
```

Fit a line using a column of ones for the intercept.

```python
import math
from piko.science import linalg

design = [[1, 0], [1, 1], [1, 2], [1, 3]]
coef, residual, rank, singular = linalg.lstsq(design, [2, 5, 8, 11])
assert rank == 2 and residual < 1e-20
assert math.isclose(coef[0], 2.0) and math.isclose(coef[1], 3.0)
```

To get the two lowest modes of a chain with fixed endpoints, supply
just the diagonal and the off-diagonal. For a small number of selected
modes, Piko uses bisection and inverse iteration. With a fixed number
of modes, the workspace grows linearly with the length of the chain.

```python
import math
from piko.science import linalg

n = 128
values, modes = linalg.eigh_tridiagonal(
    [2.0] * n, [-1.0] * (n - 1), select="i", select_range=(0, 1)
)
assert modes.shape == (n, 2)
assert math.isclose(values[0], 4 * math.sin(math.pi / (2 * (n + 1))) ** 2)
```

### Sparse arrays

Import `from piko.science import sparse`. The `sparray` base covers
`coo_array` (coordinates), `csr_array` (compressed rows), `csc_array`
(compressed columns) and `dia_array` (padded diagonals). All four support
matrices. COO and CSR also support vectors. Use `issparse` to recognize
these arrays. Legacy sparse matrix classes are unsupported.

```python
from piko.science import sparse

# Two measurements contribute to the first cell.
a = sparse.coo_array(([3, -1, 4], ([0, 0, 1], [0, 0, 2])), shape=(2, 3))
assert a.nnz == 3
b = a.tocsr()
assert b.nnz == 2
assert (b @ [1, 2, 3]).tolist() == [2, 12]
assert b[:, 2].toarray().tolist() == [0, 4]
```

- Construct from a shape, dense values, another sparse array or storage
  buffers. COO accepts `(data, coords)`. CSR and CSC also accept
  `(data, indices, indptr)`. DIA uses `(data, offsets)` and a shape.
- `nnz` and `size` include stored zeros and duplicates. Use
  `count_nonzero()` for a mathematical count and `find(a)` for the
  row, column and value vectors. `sum_duplicates()` merges entries in
  place. A full `sum()` also merges duplicates in place using the storage
  dtype before summing in the requested dtype. `eliminate_zeros()` removes
  explicit zeros outside DIA storage.
- Convert with `asformat`, `tocoo`, `tocsr`, `tocsc`, `todia` and
  `toarray`. Conversions and transposes can share buffers. Use `copy()`
  for independent storage. `toarray()` allocates the full dense shape.
  `todia()` can also require substantial padding for widely spaced bands.
- Use integer indices and basic slices on COO, CSR and CSC. Fancy indexing
  and assignment are unsupported. Other operations include `astype`,
  `reshape`, `transpose`, `diagonal`, `sum`, `mean`, `conjugate`,
  `power`, `multiply`, `dot` and `@`. Put the sparse operand on the left
  for dense products. Sparse elementwise operations require equal shapes.
  Dense factors can broadcast to the sparse shape.
- Construct matrices with `eye_array`, `diags_array`, `block_array`,
  `block_diag`, `hstack`, `vstack` and `kron`. Pass `dtype=None` to
  `diags_array` to preserve integer inputs. Choose an explicit format if
  layout matters. For example, `kron` defaults to COO and products may
  change formats. BSR storage is unsupported.

#### Sparse linear algebra

Use `sparse.linalg.is_sptriangular` and `spbandwidth` to inspect the
storage pattern, including explicit zeros. `spsolve_triangular` solves
lower or upper triangular systems with one or more dense right-hand
sides. `norm` supports vector norms, the Frobenius norm and induced
one and infinity norms. Singular value norms are unsupported.

Use `spsolve` for square systems with dense or sparse right-hand sides.
For repeated solves, `factorized` returns a callable and `splu` returns
a `SuperLU` object exposing `solve`, `L`, `U`, `perm_r` and `perm_c`.
The pure Python implementation uses threshold partial pivoting and
automatic bandwidth reduction, or `permc_spec="NATURAL"` to preserve
column order. Permutations and factor sparsity may differ from SciPy.
External backends and their tuning options are unsupported. A singular
system with a dense right-hand side triggers `MatrixRankWarning` and
returns NaNs from `spsolve`. Use `inv` only if you need the inverse itself,
which may have many more entries than the input.

```python
from piko.science import sparse

a = sparse.csc_array([[0., 2.], [3., 1.]])
factor = sparse.linalg.splu(a)
assert factor.solve([2., 4.]).tolist() == [1., 1.]
assert factor.solve([3., 5.], trans="T").tolist() == [2., 1.]
```

`sparse.linalg.cg` solves Hermitian positive-definite systems.
Use `bicgstab` or restarted `gmres` for general square systems. Each
returns a solution and a status. Zero indicates convergence, a positive
value indicates an iteration limit or failure to converge, and a negative
value signals a breakdown. Pass an approximate inverse as `M` for
preconditioning. Before reporting convergence, `cg` and `bicgstab` check
the residual of the returned vector and restart if needed. `lsqr` handles rectangular least squares, optional
damping and a starting point. Its ten results include the solution,
stopping code, iteration count and residual estimates. Iteration logging
is unsupported. Iteration counts and convergence diagnostics can differ
from SciPy because the solvers use double-precision intermediates.

```python
from piko import np
from piko.science import sparse

a = sparse.diags_array([-1., 4., -1.], offsets=[-1, 0, 1], shape=(100, 100))
b = np.ones(100)
x, info = sparse.linalg.cg(a, b, rtol=1e-10)
assert info == 0
assert max(abs(a @ x - b).tolist()) < 1e-9
```

Use `aslinearoperator` to wrap a matrix or define a `LinearOperator`
with a shape and a matrix-vector callback. Supply `rmatvec` for the
adjoint when using `lsqr`. Operators support `.H`, `.T`, composition
and sums. Set `dtype` to avoid an extra callback for type inference.

```python
from piko import np
from piko.science.sparse.linalg import LinearOperator, lsqr

# Fit a constant to three measurements without storing a design matrix.
design = LinearOperator(
    (3, 1), lambda x: np.ones(3) * x[0],
    rmatvec=lambda y: np.array([y.sum()]), dtype=float,
)
estimate, status, *_ = lsqr(design, [2., 4., 9.])
assert status == 2
assert abs(estimate[0] - 5) < 1e-12
```

Use `sparse.linalg.expm_multiply(A, b)` to compute `exp(A) @ b` without
forming the matrix exponential. Pass `start`, `stop` and `num` for a time
grid. The leading output axis indexes time. A matrix right-hand side
gives one solution per column. For a callback operator, pass `traceA` to
avoid estimating the trace. Piko always returns dense output and rejects
problems that require more than a million Taylor steps.

```python
from piko.science import sparse

# Exchange between two compartments conserves the total amount.
rates = sparse.csr_array([[-2., 1.], [2., -1.]])
amount = sparse.linalg.expm_multiply(rates, [1., 0.], 0, 5, 51)
assert amount.shape == (51, 2)
assert max(abs(amount.sum(axis=1) - 1).tolist()) < 1e-12
```

#### Graph algorithms

Import `from piko.science.sparse import csgraph`. Use a real square
adjacency matrix, with edge weights at `[source, destination]`. A stored
sparse zero is a valid edge. The default `csgraph_from_dense` treats
values within `1e-8` of zero, infinities and NaNs as missing. To represent
zero-cost edges in dense input, choose another `null_value`. Use
`csgraph_to_dense` to fill absent edges explicitly.

- `connected_components` finds weak or strong components. The
  `breadth_first_order` and `depth_first_order` walks return visited
  vertices and optionally predecessors. Build trees using
  `breadth_first_tree`, `depth_first_tree` or `reconstruct_path`.
  Undirected tree reconstruction uses the smaller nonzero weight,
  or infinity if neither direction has a nonzero weight.
  `minimum_spanning_tree` builds an undirected spanning forest.
- `shortest_path` accepts methods `"D"` (`dijkstra`), `"BF"`
  (`bellman_ford`), `"J"` (`johnson`) and `"FW"` (`floyd_warshall`).
  Automatic selection uses Johnson for negative weights and Dijkstra
  otherwise. Negative cycles raise `NegativeCycleError` in algorithms
  supporting negative weights. Dijkstra rejects negative costs. Use
  `indices` to limit the number of source rows and `min_only=True`
  with Dijkstra for a single nearest-source search. Unreachable
  distances are infinite. Missing predecessors use `-9999`.
- `reverse_cuthill_mckee` returns an ordering for reducing matrix
  bandwidth. Vertices with equal degrees can have different orderings.
- `laplacian` accepts incoming or outgoing degrees, normalization and
  symmetrization. Use `form="lo"` or `form="function"` for products
  without building a separate Laplacian matrix.

```python
from piko.science import sparse
from piko.science.sparse import csgraph

routes = sparse.csr_array(([2, 8, 3], ([0, 0, 1], [1, 2, 2])), shape=(3, 3))
cost, previous = csgraph.dijkstra(routes, indices=0, return_predecessors=True)
assert cost.tolist() == [0., 2., 5.]
assert previous.tolist() == [-9999, 0, 1]
```

### Fourier transforms

Import `from piko.science import fft`. Fourier transforms return Piko arrays.
Use `norm="backward"` (default), `"forward"` or `"ortho"`. Each transform
runs on a single worker without a precomputed plan. The input stays
unchanged even when `overwrite_x=True`.

| Functions | Behavior |
| --- | --- |
| `dct`, `idct`, `dst`, `idst` | Discrete cosine and sine transforms and their inverses. Types I through IV are supported. Type II is the default. DCT-I requires at least two samples. |
| `dctn`, `idctn`, `dstn`, `idstn` | Transform across selected dimensions with `s` and `axes`. For both one- and multidimensional transforms, `orthogonalize` defaults to true when `norm="ortho"`. |
| `fft`, `ifft`, `rfft`, `irfft` | Forward and inverse complex transforms and one-sided transforms of real signals. Pass `n` to trim or zero-pad along an integer axis. Specify the original `n` when inverting an odd-length real signal. |
| `fft2`, `ifft2`, `rfft2`, `irfft2` | Default to the last two axes. Pass `s` and `axes` to choose lengths and dimensions. |
| `fftn`, `ifftn`, `rfftn`, `irfftn` | Default to every axis. Real transforms store only the nonnegative frequencies of the final selected axis. |
| `hfft`, `ihfft`, `hfft2`, `ihfft2`, `hfftn`, `ihfftn` | Transform a one-sided Hermitian signal to a real spectrum or recover its nonredundant samples. Supply the full length explicitly for odd sizes. |
| `next_fast_len`, `prev_fast_len` | Round a target up or down to a length with small prime factors. The complex convention uses 2, 3, 5, 7 and 11. For `real=True`, only 2, 3 and 5 are used. |
| `fftfreq`, `rfftfreq` | Frequency bins for sample spacing `d`, using the default array backend. |
| `fftshift`, `ifftshift` | Center or restore the frequency ordering on selected axes. |

```python
from piko.science import fft

spectrum = fft.rfft([1, 0, -1, 0])
assert spectrum.tolist() == [0j, 2+0j, 0j]
assert fft.rfftfreq(4, d=0.25).tolist() == [0, 1, 2]
```

### Image filtering

Import `from piko.science import ndimage`. Filters accept arrays of any
rank. By default the result has the input dtype and intermediate passes
use that same precision. Integer images can lose fractions at every
pass. Pass `output="float64"` to preserve them, or supply a Piko array
of the appropriate shape to write into it. Rounding near integer
boundaries may depend on the platform.

| Functions | Behavior |
| --- | --- |
| `correlate1d`, `convolve1d`, `correlate`, `convolve` | Apply a real or complex kernel. Correlation conjugates the weights. |
| `gaussian_filter1d`, `gaussian_filter` | Gaussian smoothing and derivatives. Supply `sigma`, optional `order` and either `truncate` or an explicit `radius`. |
| `uniform_filter1d`, `uniform_filter` | Moving averages with one window length per selected axis or a common size. |
| `minimum_filter1d`, `maximum_filter1d`, `minimum_filter`, `maximum_filter` | Linear-time sliding extrema for rectangular windows. Multidimensional variants also accept a Boolean `footprint`. |
| `rank_filter`, `median_filter`, `percentile_filter` | Select a sample within a rectangular window or footprint. Even-sized medians select the higher of the two middle samples. |
| `prewitt`, `sobel`, `laplace` | Directional edges or the sum of centered second differences. |
| `gaussian_laplace`, `gaussian_gradient_magnitude` | Second derivatives or gradient magnitude after smoothing. Gradient magnitude smooths all dimensions before combining selected derivatives. |

Choose `mode="reflect"` (default, repeats the endpoint), `"mirror"`
(reflects about the endpoint), `"nearest"`, `"wrap"` or `"constant"`
with `cval`. The `grid-mirror`, `grid-wrap` and `grid-constant` aliases
are also available. One-dimensional filters take `axis`. For
multidimensional filters that accept `axes`, supply one entry per
selected dimension for sequence parameters. Use real inputs for
order statistics. NaN handling in neighborhood filters is unspecified.

```python
from piko.science import ndimage

pixels = [[0, 0, 0], [0, 9, 0], [0, 0, 0]]
mean = ndimage.uniform_filter(pixels, 3, output="float64")
assert mean[1, 1] == 1
assert ndimage.median_filter(pixels, size=3)[1, 1] == 0
```

#### Geometric transforms

`map_coordinates` takes one coordinate array per input dimension.
`affine_transform` maps output coordinates back to input coordinates
with a diagonal vector, a square matrix and offset, or a homogeneous
matrix. Use `shift` for translations, `zoom` for resizing and `rotate`
for angles in degrees. Rotation expands the output by default. Choose
`reshape=False` to preserve the original dimensions.

These functions support nearest-neighbor (`order=0`), linear
(`order=1`) and spline interpolation through order five. Cubic
interpolation is the default. At exact half-pixel boundaries, nearest-neighbor
rotation can select a different tied pixel from SciPy because of floating-point
rounding. `spline_filter` and `spline_filter1d`
compute coefficients for reuse with `prefilter=False`. Use the same
boundary mode for both operations. The automatic prefilter adds padding
in `nearest` and `grid-constant` modes. `grid-wrap` is periodic, while
`wrap` overlaps the first and last samples.

#### Binary morphology

Use `generate_binary_structure(rank, connectivity)` to define neighbors
and `iterate_structure` to expand a structuring element. By default,
each sample connects to its immediate neighbors along each axis.

- `binary_dilation`, `binary_erosion`, `binary_opening` and
  `binary_closing` support a mask, border value, origin, selected axes
  and iteration count. An iteration count below one repeats until stable.
  A nonconvergent cycle raises `RuntimeError`. Both values of
  `brute_force` use the same packed representation.
- `binary_propagation` dilates to stability. `binary_fill_holes` fills
  background disconnected from the exterior. `binary_hit_or_miss` checks
  foreground and background patterns together. The latter two functions
  return `None` when writing to a supplied output array.

#### Connected components and measurements

`ndimage.label` assigns positive integers to connected components of
nonzero samples. Supply a centrosymmetric structure of width three per axis
to change connectivity. The return value is a label array and the component
count, or just the count when writing to a supplied array. `find_objects`
returns a list indexed by label minus one with a bounding slice tuple or
`None` for each label. Use `value_indices` for a dictionary of coordinates
when integer values are sparse.

```python
from piko.science import ndimage

image = [[2, 0, 4], [2, 0, 0]]
labels, count = ndimage.label(image)
assert count == 2
assert ndimage.sum_labels(image, labels, [1, 2]).tolist() == [4.0, 4.0]
assert ndimage.center_of_mass(image, labels, 1) == (0.5, 0.0)
```

`sum_labels`, `mean`, `median`, `variance`, `standard_deviation`,
`center_of_mass`, `minimum`, `maximum`, `minimum_position`,
`maximum_position` and `extrema` accept a label array and a scalar or
vector of labels as `index`. Without an index, all positively labeled
pixels form one group. Without labels the entire image forms one group.
Missing groups give NaN for the median. Tied extrema can have different
positions from SciPy.

`distance_transform_edt` computes Euclidean distance to the nearest
zero-valued pixel. Use `sampling` for per-axis spacing and
`return_indices=True` to obtain nearest coordinates too. To reuse storage,
supply a float64 `distances` array matching the input and/or an int32
`indices` array with one additional leading dimension of length
`input.ndim`. Only newly allocated outputs are returned.

### Signal processing

Import `from piko.science import signal`.

| Function | Supported behavior |
| --- | --- |
| `convolve`, `correlate` | Equal-rank, nonempty arrays with full, same or valid output. Select `method="direct"`, `"fft"` or `"auto"`. Correlation conjugates the second input. |
| `fftconvolve`, `oaconvolve` | Convolve along selected `axes` with broadcasting on other axes. Overlap-add splits the most asymmetric axis into blocks and reuses the kernel spectrum. |
| `convolve2d`, `correlate2d` | Matrix inputs with `fill`, `wrap` or `symm` boundaries. With even kernel lengths, `correlate2d` centers `same` output one element later than `correlate`. |
| `choose_conv_method`, `correlation_lags` | Estimate which algorithm to use without timing it, or compute lag indices for the selected mode. |
| `periodogram`, `welch`, `csd`, `coherence` | Spectra and coherence for real or complex inputs. Use equal-shaped paired signals. Detrend each segment with `"constant"`, `"linear"` or `False`. Use mean or median aggregation for Welch and cross spectra. |
| `hilbert` | Analytic signal from real samples with optional padding or truncation. |
| `find_peaks` | Local maxima in a vector. Filter by plateau size, height, threshold, distance, prominence and width. Pass `(None, None)` for a property to measure it without filtering. Equal-height distance ties favor the rightmost candidate. |
| `peak_prominences`, `peak_widths` | Peak geometry with optional `wlen`. Reuse the prominence tuple as `prominence_data` for widths. |
| `firwin`, `kaiserord`, `kaiser_beta`, `kaiser_atten` | Design a linear-phase FIR filter with one or more bands, or estimate Kaiser parameters for the transition width. |
| `czt`, `CZT`, `czt_points` | Evaluate a z transform on a spiral or the unit circle and inspect its sample locations. |
| `zoom_fft`, `ZoomFFT` | Sample an evenly spaced frequency band along one axis. The upper endpoint is excluded by default. |
| `resample` | Fourier resampling of periodic data, with optional times, frequency window and precomputed spectrum. |
| `upfirdn`, `resample_poly` | Filter and convert sample rates by positive integer factors. Use constant, edge, reflect, symmetric, wrap, smooth or line padding. For real data, `resample_poly` also supports mean, median, minimum and maximum padding. |
| `butter`, `cheby1`, `cheby2`, `ellip`, `iirfilter` | Design lowpass, highpass, bandpass and bandstop filters in coefficient (`"ba"`), root (`"zpk"`) or second-order section (`"sos"`) form. Supported families are Butterworth, Chebyshev types I and II, and elliptic. |
| `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `iirdesign` | Select the minimum order and critical frequencies or design the filter directly. Specify the maximum passband loss and minimum stopband attenuation in dB, with `0 < gpass < gstop`. |
| `iirnotch`, `iirpeak`, `iircomb` | Design a notch, a resonant peak or a periodic series of either. The quality factor `Q` must be positive. Comb spacing must divide the sample rate evenly. |
| `buttap`, `cheb1ap`, `cheb2ap`, `ellipap` | Get a normalized analog prototype. Specify passband ripple `rp` for type I or stopband attenuation `rs` for type II in dB. Elliptic designs take both. |
| `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk`, `bilinear_zpk` | Transform a proper analog prototype with positive frequencies. Frequency inversion requires nonzero roots. The bilinear map takes a sample rate and applies no prewarping. |
| `zpk2tf`, `zpk2sos`, `sos2tf`, `sos2zpk` | Convert one system at a time. Real sections require conjugate root pairs. Analog and minimal sections may have leading zeros and are unsuitable for `sosfilt`. |
| `normalize`, `tf2zpk`, `tf2sos` | Normalize coefficient vectors, find polynomial roots or form real sections. Negligible leading numerator terms trigger `BadCoefficients`. Repeated roots are ill-conditioned, so prefer direct section design where possible. |
| `findfreqs`, `freqs`, `freqs_zpk` | Construct logarithmic grids or evaluate analog responses in radians per second. Supply a vector of frequencies to skip automatic grid selection. |
| `group_delay` | Digital group delay in samples. Values at numerically singular frequencies are set to zero with a warning. |
| `freqz`, `freqz_zpk`, `freqz_sos` | Evaluate a single digital filter on a uniform grid or at specified frequencies. Return double-precision frequencies and complex responses. |
| `lfilter`, `sosfilt` | Apply a linear filter to floating-point or complex data along one axis. Supply `zi` to receive the final state with the output. |
| `lfilter_zi`, `sosfilt_zi` | Compute delays for a steady unit step, ready to scale by the first sample. |
| `filtfilt`, `sosfiltfilt` | Forward and backward filtering with odd, even, constant or no padding. Only the padding method is supported. |
| `detrend` | Constant or linear trends along one axis. Integer breakpoints split a linear fit into segments. |
| `savgol_coeffs`, `savgol_filter` | Savitzky–Golay smoothing and derivatives. Use convolution or dot-product coefficients and interp, mirror, nearest, wrap or constant boundaries. Only the default backend is supported. |

#### Designing and applying filters

For digital filters, supply `fs` to express cutoff frequencies in the same
units as the sample rate. Otherwise, 1 represents half the sample rate.
Prefer second-order sections for higher orders. When poles have equal
radii, the section order can differ from SciPy's. Keep the same section
order whenever you reuse filter state. For minimum-order bandstop designs,
Piko balances the two transition bands analytically. The returned edges
can differ slightly from SciPy's numerical search.

```python
import math
from piko.science import signal

sos = signal.butter(4, 10, fs=100, output="sos")
frequencies, gain = signal.freqz_sos(sos, worN=[0, 10], fs=100)
assert math.isclose(abs(gain[0]), 1.0)
assert math.isclose(abs(gain[1]), math.sqrt(0.5))
```

To design from a specification, pass the passband and stopband edges
as `wp` and `ws`. Here the component at 10 Hz loses at most 1 dB and
the component at 20 Hz loses at least 40 dB.

```python
from piko.science import signal

sos = signal.iirdesign(wp=10, ws=20, gpass=1, gstop=40, fs=100, output="sos")
_, h = signal.freqz_sos(sos, worN=[10, 20], fs=100)
assert abs(h[0]) >= 10 ** (-1 / 20) - 1e-12
assert abs(h[1]) <= 0.01 + 1e-12
```

For `lfilter`, replace the sample axis length with
`max(len(a), len(b)) - 1` to get the shape of the state. For `sosfilt`, use
two delays and add a leading dimension for the section count. Pass the
returned state into the next call to continue a stream.

```python
from piko.science import signal

b, a = [0.5], [1.0, -0.5]
initial = signal.lfilter_zi(b, a) * 2.0
first, state = signal.lfilter(b, a, [2.0, 4.0], zi=initial)
second, state = signal.lfilter(b, a, [5.0, 0.0], zi=state)
assert first.tolist() + second.tolist() == [2.0, 3.0, 4.0, 2.0]
```

#### Changing the sample rate

To inspect a narrow band repeatedly, prepare a `ZoomFFT` once for the
input length and reuse it across frames. Increasing the number of bins
samples the same spectrum more finely. Resolving closely spaced tones
still requires a long enough observation.

```python
from piko.science import signal

band = signal.ZoomFFT(128, [40, 60], 81, fs=256, endpoint=True)
bins = band([1.0] + [0.0] * 127)
assert bins.shape == band.points().shape == (81,)
```

Use `resample` to specify an exact output length for periodic samples.
For nonperiodic data use `resample_poly` with a ratio of sample rates. Its
default lowpass filter uses a Kaiser window. Pass a coefficient vector as
`window` to supply a filter at the intermediate sampling rate.

```python
from piko.science import signal

samples = [1.0, 0.0, -1.0, 0.0] * 100
slower = signal.resample_poly(samples, up=3, down=4)
assert slower.shape == (300,)
periodic, times = signal.resample(samples, 200, t=[0.0, 0.25])
assert times[1] == 0.5
```

#### Windows and spectra

`signal.get_window(name, length)` defaults to periodic windows for Fourier
analysis. Individual functions in `signal.windows` default to symmetric
windows. Use `fftbins=False` or `sym=False` to change those defaults.
Named windows include `boxcar`, `hann`, `hamming`, `blackman`,
`blackmanharris`, `flattop`, `nuttall`, `bartlett`, `triang`, `cosine`,
`tukey`, `gaussian` and `kaiser`. Supply shape parameters in a tuple,
for example `("kaiser", 8.0)`. Use `windows.general_cosine` for custom
coefficients.

```python
from piko import np
from piko.science import signal

samples = [1, 0, -1, 0] * 64
frequencies, power = signal.welch(samples, fs=100, nperseg=64)
assert frequencies[np.argmax(power)] == 25
```

Use `signal.stft` to retain one complex spectrum per frame. The frequency
axis replaces the input sample axis and the new time axis comes last.
`signal.istft` uses weighted overlap-add. Pass the original window,
segment length, overlap, FFT length and scaling for reconstruction.
Use `check_NOLA` to check that the squared windows cover every sample
and `check_COLA` to check for a constant window sum.

```python
from piko import np
from piko.science import signal

x = np.arange(1000)
assert signal.check_NOLA("hann", 128, 64)
freq, time, frames = signal.stft(x, fs=8000, nperseg=128)
_, restored = signal.istft(frames, fs=8000, nperseg=128)
assert max(abs(a - b) for a, b in zip(restored[:1000], x)) < 1e-10
```

By default, the transform pads the end to complete the last frame.
For complex input use two-sided spectra and `input_onesided=False` on
inversion. For multidimensional outputs, the time vector returned by
`istft` follows the first output dimension, as in SciPy. Use
`signal.spectrogram` for complete frames only. Its modes include `psd`,
`complex`, `magnitude`, `angle` and `phase`. These functions require
nonempty sample axes and consistent spectrum sizes.

### Interpolation

Import `from piko.science import interpolate`. Univariate interpolators accept an
integer axis and return a callable. Evaluating it replaces that axis with
the shape of the query points. Use at least two distinct, finite knots.
Interpolating cubic splines require strictly increasing sites and finite samples.
`PPoly`, `CubicSpline`, `CubicHermiteSpline` and `interp1d` also accept
complex samples. Coordinates must be real.

| Constructor | Supported behavior |
| --- | --- |
| `interp1d` | Linear, nearest, nearest-up, previous, next, zero, slinear and cubic. Sorts knots by default. Choose a broadcastable fill, a pair of fills for the lower and upper sides, or `"extrapolate"`. The default axis is the last. |
| `CubicSpline` | Not-a-knot, natural, clamped or periodic boundaries. For separate ends, pass a pair of boundary names or `(order, values)` entries specifying a first or second derivative. Periodic fits require matching endpoints and default to periodic extrapolation. |
| `BarycentricInterpolator`, `barycentric_interpolate` | Polynomial interpolation at distinct real nodes. Reuse weights with `set_yi` or `wi`, and request derivatives with `derivative` or `derivatives`. The optional random seed is an integer. |
| `Akima1DInterpolator` | Local cubic interpolation with `method="akima"` or `"makima"`. Defaults to no extrapolation. |
| `CubicHermiteSpline` | Provide values and first derivatives at each knot. |
| `PchipInterpolator` | Shape-preserving cubic interpolation with computed slopes. |
| `PPoly` | Construct directly from local coefficients in descending degree order. |

Splines and `PPoly` default to axis zero. Evaluate derivatives with
`spline(x, nu=1)`, construct new polynomials with `derivative()` and
`antiderivative()`, or compute a definite integral with `integrate(a, b)`.
Choose `extrapolate=False` to return NaN outside the domain or
`extrapolate="periodic"` to wrap queries into the original interval.

```python
from piko.science.interpolate import CubicSpline

curve = CubicSpline([0, 1, 2, 3], [0, 1, 8, 27])
assert curve([0.5, 1.5]).tolist() == [0.125, 3.375]
assert curve.integrate(0, 3).item() == 20.25
```

#### B-splines

`BSpline(t, c, k)` uses nondecreasing knots, coefficients and degree
`k`. The base interval is `[t[k], t[-k-1]]`. Use `basis_element` for one
basis function and `design_matrix` for a CSR array with `k+1` stored
weights per query. `insert_knot` refines a nonperiodic spline. Evaluation,
differentiation, integration and periodic extrapolation are supported.

- `make_interp_spline` accepts explicit knots or constructs them using
  the degree and boundary constraints. Select not-a-knot, clamped,
  natural or periodic endpoints, or supply endpoint derivatives.
  Periodic construction generates its own knots and preserves complex
  coefficients. Some versions of SciPy discard the imaginary part there.
- `make_lsq_spline` fits fixed knots with weighted banded QR. Each
  residual is multiplied by its weight before squaring.
  `method="norm-eq"` uses banded normal equations.
- `make_smoothing_spline` fits a natural cubic to five or more real
  observations. Each positive weight multiplies the squared residual.
  Set `lam=0` for interpolation, increase it to smooth the curve, or
  omit it for generalized cross-validation. Automatic selection can
  differ from SciPy, especially for tightly spaced samples where Piko
  searches on a logarithmic scale.

```python
from piko.science.interpolate import BSpline, make_interp_spline

curve = make_interp_spline([0, 1, 2, 3], [0, 1, 8, 27])
weights = BSpline.design_matrix([0.5, 1.5], curve.t, curve.k)
assert weights.shape == (2, 4)
assert abs((weights @ curve.c)[1] - 3.375) < 1e-12
```

#### Multidimensional interpolation

Use `RegularGridInterpolator(points, values)` for repeated queries on a
rectilinear grid, or `interpn(points, values, xi)` for a single call.
Each coordinate vector must be strictly ascending or descending. Leading
dimensions of `values` match the grids. Trailing dimensions allow multiple
values per point. Choose `method="linear"` (default) or `"nearest"`.
Integer samples are promoted to floating point, including on descending grids.
Queries outside the grid raise by default. With `bounds_error=False`,
the default fill is NaN. Set `fill_value=None` to extrapolate.

Use `NearestNDInterpolator(x, y)` for scattered observations with at least
two coordinates. Set `rescale=True` to scale each dimension to unit range.
Pass `tree_options` at construction and search options such as
`distance_upper_bound` at evaluation. Missing neighbors yield NaN.
Both grid and scattered interpolators accept real coordinates on the last
axis or as a tuple of broadcastable arrays, and real or complex samples.

```python
from piko.science.interpolate import RegularGridInterpolator

surface = RegularGridInterpolator(([0, 1], [0, 2]), [[0, 2], [4, 6]])
assert surface([[0.5, 1], [1, 2]]).tolist() == [3.0, 6.0]
```

### Numerical integration

Import `from piko.science import integrate`. For sampled data the last axis
is the default. Provide scalar spacing `dx`, a vector of coordinates `x` or
coordinates matching the shape of the data.

| Function | Supported behavior |
| --- | --- |
| `trapezoid`, `cumulative_trapezoid` | Integrate in the supplied order. For cumulative results, set `initial=0` to preserve the input shape. |
| `simpson`, `cumulative_simpson` | Integrate quadratic segments, using trapezoids for two samples. Use distinct coordinates for Simpson integration and strictly increasing coordinates for its cumulative form. The cumulative form accepts a scalar initial value. |
| `romb` | Romberg extrapolation for an equally spaced grid of `2**k + 1` samples. Table printing is unsupported. |
| `fixed_quad` | Fixed-order Gauss-Legendre quadrature on a finite interval. The callback receives a Piko array and its last output dimension must match the order. |
| `quad` | Adaptive scalar integration on finite or infinite intervals, with optional interior breakpoints on finite intervals. Set `complex_func=True` to integrate real and imaginary parts separately. Weighted integrals are unsupported. |
| `quad_vec` | Integrate a fixed-shape real or complex array with shared sample points. Use `norm="2"`, `norm="max"` or a norm callback. Supports serial `gk15`, `gk21` and finite-interval `trapezoid` rules. |
| `dblquad`, `tplquad`, `nquad` | Nested real integrals with fixed or variable bounds. Put the innermost variable first in the integrand and in `nquad` ranges and options. |

`quad` returns the integral and an estimated absolute error. It uses a
21-point Gauss-Kronrod rule on finite intervals and a 15-point rule for
infinite bounds. It subdivides the interval with the largest estimated
error and can extrapolate near algebraic endpoint singularities. Error
estimates and evaluation counts can differ from SciPy’s. Narrow features
can fall between all the samples. Pass their boundaries in `points`.

By default `quad` emits `IntegrationWarning` if it exhausts the subdivision
limit. With `full_output=True` it returns a diagnostics dictionary and
appends a message on failure. For complex integrands the dictionary
contains separate `real` and `imag` tuples. For `nquad` the diagnostics
report the number of calls to the innermost function.

```python
import math
from piko.science import integrate

area, error = integrate.quad(math.sin, 0, math.pi)
assert abs(area - 2) <= error

# Area below y = x² over the unit interval.
area, error = integrate.dblquad(lambda y, x: 1., 0, 1, 0, lambda x: x*x)
assert abs(area - 1/3) <= error
assert integrate.cumulative_trapezoid([0, 2, 4], initial=0).tolist() == [0, 1, 4]
```

For multiple related integrals, return one array from the callback.
With `quad_vec`, `cache_size` limits the bytes used to retain subinterval
values. Evicted values appear as NaNs in `info.integrals` and are
recomputed when a subinterval needs further refinement.

```python
from piko import np
from piko.science import integrate

orders = np.arange(1, 5)
values, error, info = integrate.quad_vec(
    lambda x: x ** orders, 0, 1, full_output=True
)
assert info.success
assert max(abs(values - 1 / (orders + 1)).tolist()) < 1e-12
```

#### Initial-value problems

`solve_ivp(fun, t_span, y0)` integrates a first-order system with the
adaptive `"RK45"` or `"RK23"` method. The derivative `fun(t, y)` receives
a time and a Piko array. Return a vector of the same length. With
`vectorized=True`, preserve the extra column dimension. Complex systems
need complex initial values. Choose `rtol`, `atol`, `max_step` and
`first_step` to control accuracy and step sizes. Implicit methods and
Jacobian options are unsupported.

Pass an ordered `t_eval` vector for specific output times or set
`dense_output=True` to retain a callable interpolant as `result.sol`.
The columns of `result.y` correspond to `result.t`. Inspect
`result.success` and `result.message` before using a partial trajectory.
For manual stepping, use `RK23` or `RK45` with `step()` and
`dense_output()`.

An event is a scalar function of time and state. Set its `direction`
attribute to +1 or −1 to select a crossing direction. Set `terminal`
to true or a positive occurrence count to stop. A single step can miss
multiple crossings of the same event. Limit `max_step` when needed.

```python
import math
from piko.science import integrate

def half(t, y):
    return y[0] - 0.5

half.terminal = True
result = integrate.solve_ivp(
    lambda t, y: -y, (0, 3), [1.0], events=half, rtol=1e-8, atol=1e-10
)
assert result.success and result.status == 1
assert math.isclose(result.t_events[0][0], math.log(2), abs_tol=1e-7)
```

### Clustering

Use `from piko.science.cluster import hierarchy, vq` for agglomerative
clustering and vector quantization. Supply finite observations, one per row.

```python
from piko.science.cluster import hierarchy, vq

points = [[0., 0.], [1., 0.], [10., 0.], [12., 0.]]
tree = hierarchy.ward(points)
groups = hierarchy.fcluster(tree, 2, criterion="maxclust")
assert hierarchy.is_isomorphic(groups, [0, 0, 1, 1])

centers, labels = vq.kmeans2(points, [[0., 0.], [10., 0.]])
assert centers.tolist() == [[0.5, 0.0], [11.0, 0.0]]
codes, distances = vq.vq([[11.5, 0.0]], centers)
assert codes.tolist() == [1] and distances.tolist() == [0.5]
```

The following functions belong to `hierarchy`. A linkage matrix has one
Float64 row per merge, containing the two child IDs, merge distance and
number of leaves. For `n` observations the merge at row `i` has ID `n + i`.
The original leaves have IDs from 0 to `n - 1`.

| Function | Supported behavior |
| --- | --- |
| `linkage` | Cluster a matrix of observations or a condensed vector from `spatial.distance.pdist`. A square matrix is treated as observations. Suspicious distance matrices emit `ClusterWarning`. |
| `single`, `complete`, `average`, `weighted`, `ward`, `median`, `centroid` | Direct calls for the seven linkage methods. Ward, median and centroid need Euclidean distances. |
| `to_tree`, `ClusterNode`, `leaves_list` | Traverse nodes or return observation IDs in tree order. Use `to_tree(Z, rd=True)` for the root and all nodes. |
| `cophenet`, `maxdists` | Pairwise merge heights with optional correlation to the input distances, or the largest height in each subtree. |
| `inconsistent`, `maxRstat`, `maxinconsts` | Inconsistency statistics to a chosen depth and subtree maxima. Singleton height samples have zero spread. |
| `is_valid_linkage`, `is_valid_im`, `is_monotonic`, `num_obs_linkage`, `correspond` | Validate linkage or inconsistency data, check height order, and count or compare observations. Linkage validation checks leaf counts as well as indices. |
| `to_mlab_linkage`, `from_mlab_linkage` | Convert between SciPy and three-column MATLAB linkage formats. |
| `fcluster`, `fclusterdata` | Flat labels from a tree or observations. Supports distance, inconsistent and maxclust. With a tree, also supports monotone criteria and maxclust_monocrit. |
| `cut_tree`, `leaders`, `is_isomorphic` | Return columns of labels for requested cluster counts or heights, find roots of flat clusters, or compare partitions independently of label numbers. Height cuts require monotonicity. |
| `optimal_leaf_ordering` | Orient branches to minimize total adjacent distance without changing cluster membership. Also available as `linkage(..., optimal_ordering=True)`. |
| `DisjointSet` | Incrementally merge sets of hashable elements, test connectivity and enumerate subsets. |

Single linkage on Euclidean observations uses linear auxiliary space.
The other methods use quadratic storage. Centroid, median and optimal
ordering can take cubic time. Ties can change leaf order and label
numbers. Compare flat assignments with `is_isomorphic`.

In `vq`, `whiten` divides by feature standard deviations and leaves
constant features unchanged. `vq.vq` returns the nearest code and
Euclidean distance for each observation. `kmeans` returns centers
and mean distance, dropping empty clusters. `kmeans2` returns centers
and labels after a fixed number of updates. Initialize it with a
matrix of centers, random observations (`points`), a Gaussian sample
(`random`) or k-means++ (`++`). Empty clusters retain their old
centers with a warning or raise `ClusterError` with `missing="raise"`.
A seed reproduces Piko’s random stream. Supply explicit centers to
compare against other implementations.

### Spatial distances

Import `from piko.science.spatial import distance`. Supply a vector to each
argument of a scalar metric, or matrices with one observation per row for
pairwise calculations. Use real inputs and nonnegative feature weights.

| Function | Supported behavior |
| --- | --- |
| `pdist(X)` | Compute distances for row pairs with the first index smaller than the second. The output has `n * (n - 1) // 2` elements. |
| `cdist(XA, XB)` | Compute a rectangular distance matrix between two sets of observations. |
| `directed_hausdorff(u, v)` | Maximum nearest-neighbor distance from rows of `u` to rows of `v`, with both indices. Accepts an integer seed or Piko generator. Tied indices can differ from SciPy. |
| `is_valid_dm`, `is_valid_y`, `num_obs_dm`, `num_obs_y` | Check the structure or recover the observation count of a distance matrix or condensed vector. |
| `squareform(X)` | Convert between the condensed and symmetric representations. The default checks require symmetry and a zero diagonal. |

Pass a callable or the name of a scalar metric to `pdist` or `cdist`. Both
accept an optional contiguous Float64 output array. Supported metrics are
`euclidean`, `sqeuclidean`, `minkowski`, `cityblock`, `chebyshev`, `cosine`,
`correlation`, `canberra`, `braycurtis`, `hamming` and `jaccard`, plus the following.

- `dice`, `rogerstanimoto`, `russellrao`, `sokalsneath` and `yule` take Boolean observations. Unweighted comparisons pack each row once.
- `seuclidean` uses positive feature variances `V` and `mahalanobis` uses a positive definite inverse covariance `VI`. Omit these parameters in pairwise calls to estimate them from the combined observations. Mahalanobis estimation requires full column rank after centering.
- `jensenshannon` normalizes nonnegative distributions with positive totals. Its standalone form also accepts `base`, `axis` and `keepdims`.

```python
from piko.science.spatial import distance

pairs = distance.pdist([[0, 0], [3, 0], [3, 4]])
assert pairs.tolist() == [3.0, 5.0, 4.0]
assert distance.squareform(pairs)[0, 2] == 5.0
```

### Rotations and rigid transforms

Use `piko.science.spatial.transform` for three-dimensional orientations and
poses. A single rotation and a length-one batch have different shapes.
Leading dimensions broadcast, with vector coordinates on the last axis.
Composition `a * b` applies `b` first. Use `apply` to move points and `inv`
to reverse a transformation. Constructors take a snapshot even with
`copy=False`.

| Class | Supported operations |
| --- | --- |
| `Rotation` | Convert between quaternions (scalar last by default), rotation vectors, matrices, modified Rodrigues parameters, Euler angles and Davenport angles. Use `magnitude`, `approx_equal`, powers, `mean`, `align_vectors`, `create_group` and `reduce`. |
| `RigidTransform` | Build from a rotation, translation, both components, homogeneous matrix, exponential coordinates or dual quaternion. Convert back with `as_components`, `as_matrix`, `as_exp_coords` or `as_dual_quat`. Supports powers and `mean`. |
| `Slerp` | Interpolate along shortest arcs at constant angular speed within each interval. Queries must lie between the first and last keyframes. |
| `RotationSpline` | Fit cubic rotation vectors with a block tridiagonal solve. Evaluate orientations, body angular rates (`order=1`) or accelerations (`order=2`). The first and last polynomials extrapolate. Large changes over uneven intervals can leave acceleration discontinuities after the ten iteration limit. |

Angles default to radians. Lowercase Euler sequences use fixed axes and
uppercase sequences use moving axes. At gimbal lock, the reported angles
are one of multiple equivalent representations. Quaternion signs and
ties in symmetry reduction can differ from SciPy. Both transform types
support `identity`, indexing and `concatenate`. `Rotation.random` uses Piko's
random number generator.

```python
from math import isclose, pi
from piko.science.spatial.transform import Rotation, RigidTransform, RotationSpline

turns = Rotation.from_euler("z", [[0], [45], [90]], degrees=True)
path = RotationSpline([0, 1, 2], turns)
assert isclose(path(0.5, order=1)[2], pi / 4)
pose = RigidTransform.from_components([1, 0, 0], path(2))
point = pose.apply([1, 0, 0])
assert isclose(point[0], 1) and isclose(point[1], 1)
```

### Nearest neighbors

Use `spatial.KDTree` to index finite real coordinates, one point per row.
The tree stores a snapshot even when `copy_data=False`. Build a new tree
after changing the coordinates. Choose `leafsize`, `compact_nodes` and
`balanced_tree` at construction. Queries accept a Minkowski order `p` from 1 through infinity.
Use `boxsize` to give a periodic length per dimension or a scalar for all
dimensions. Store points in [0, length) on periodic axes. A zero length
keeps an axis nonperiodic. Query points wrap automatically. Two-tree
operations require matching boxes. Only single-worker searches are supported.

| Method | Result |
| --- | --- |
| `query(x, k=1)` | Distances and row indices, ordered by distance then index. Pass a sequence of one-based ranks to select neighbors. Missing neighbors have distance infinity and index `tree.n`. |
| `query_ball_point(x, r)` | Indices within a nonnegative radius, or counts with `return_length=True`. A batch returns a Piko array. Radii broadcast across query points. |
| `query_ball_tree(other, r)` | One list of indices in the other tree for each point in this tree. |
| `query_pairs(r)` | Unordered pairs within the radius, each with its smaller index first. Use `output_type="ndarray"` to get an array instead of a set. |
| `count_neighbors(other, r)` | Ordered pair counts for a scalar radius or a vector of radii. Supply weights for each tree. Use `cumulative=False` for separate bins with nondecreasing right edges. |

The default `eps=0` requests exact searches. Positive `eps` permits approximate
neighbors or radius matches. Equal-distance ties can differ from SciPy.

```python
from piko.science import spatial

tree = spatial.KDTree([[0, 0], [3, 4], [3, 6]])
distance, index = tree.query([3, 5.5])
assert (distance, index) == (0.5, 2)
assert tree.query_pairs(2) == {(1, 2)}
```

### Multivariable minimization

`optimize.minimize(fun, x0)` passes a Piko vector to a scalar objective.
Supply positional arguments via `args`. Inspect `success`, `message`,
`x`, `fun` and `nfev` on the returned `OptimizeResult`.

| Method | When to use it | Selected options |
| --- | --- | --- |
| `"BFGS"` | Smooth unconstrained functions. The default without bounds. | `gtol`, `xrtol`, `hess_inv0`, `c1`, `c2` |
| `"CG"` | Nonlinear conjugate gradients without storing a dense inverse Hessian. | `gtol`, `norm`, `c1`, `c2` |
| `"L-BFGS-B"` | Smooth functions with optional box constraints. The default with bounds. | `gtol`, `ftol`, `maxcor`, `maxfun`, `maxls` |
| `"Powell"` | Derivative-free direction search with optional bounds. | `xtol`, `ftol`, `maxfev`, `direc` |
| `"Newton-CG"` | Truncated Newton iteration with a line search. | `xtol`, `eps`, `c1`, `c2` |
| `"trust-ncg"` | Trust region with conjugate gradient steps. Supports matrix-free products. | `gtol`, `eta`, `initial_trust_radius`, `max_trust_radius` |
| `"dogleg"` | Trust region with a positive-definite dense Hessian. | Same trust-region options |
| `"trust-exact"` | Dense trust-region solve by symmetric eigendecomposition, including negative curvature. | Same trust-region options |
| `"Nelder-Mead"` | Derivative-free simplex search with optional box constraints. | `xatol`, `fatol`, `maxfev`, `initial_simplex`, `adaptive` |

Pass one `(lower, upper)` pair per variable in `bounds`. Use `None`
for an open end. BFGS, CG and L-BFGS-B accept a callable `jac`, `jac=True`
for an objective returning `(value, gradient)`, or finite differences
with `"2-point"` and `"3-point"`. To apply an L-BFGS-B inverse Hessian
approximation, use `result.hess_inv @ vector`. The
`LbfgsInvHessProduct` operator stores recent corrections and provides
`matvec`, `matmat`, `dot` and `todense` methods.

Newton-CG and the three trust-region methods require a callable
`jac` or `jac=True`. Pass a symmetric real matrix via `hess(x, *args)`.
Newton-CG and trust-ncg also accept `hessp(x, p, *args)` to compute
a Hessian-vector product in place of forming a matrix. Newton-CG can
estimate products from the gradient if both are omitted. These four
methods support unconstrained problems only.

Powell clips an infeasible starting point to the bounds. After a search
along rotated directions stalls at a boundary, it rechecks the coordinate
directions before accepting convergence.

All methods accept `tol`, `options={"maxiter": ...}` and `callback(x)`.
A callback with a single parameter named `intermediate_result` receives
the current point and objective as a result object. Raise `StopIteration`
to stop. General constraints, parallel workers and
verbose output are unsupported. Iterates, function counts and termination
diagnostics can differ from SciPy, especially near floating-point limits.

```python
from piko.science import optimize

fit = optimize.minimize(
    optimize.rosen, [-1.2, 1.0], jac=optimize.rosen_der, method="BFGS"
)
assert fit.success and fit.fun < 1e-10
```

`rosen` and `rosen_der` evaluate the Rosenbrock function and its gradient
along the first axis. Use `rosen_hess` for the matrix or
`rosen_hess_prod` for a linear-time matrix-vector product. Use at least
two variables for derivatives. `approx_fprime` estimates a gradient or
Jacobian by forward differences. `check_grad` checks all coordinate
directions. `line_search` searches along a descent direction for a step
satisfying the strong Wolfe conditions.

### Constrained linear least squares

`optimize.nnls(A, b)` fits nonnegative coefficients and returns
`(coefficients, residual_norm)`. For general box constraints,
`optimize.lsq_linear(A, b, bounds=(lower, upper))` accepts scalar or
per-variable limits. Both functions require finite real data, a dense
matrix and a single target vector. `nnls` also accepts a target column.

`lsq_linear` supports the default reflective method and the active-set
method `"bvls"`. The result includes `x`, `fun` (the residuals), `cost`
(half the squared residual norm), `active_mask`, `unbounded_sol`,
`optimality`, `nit`, `status`, `message` and `success`. Only the dense
`"exact"` solver is available. Iteration counts, diagnostics and the
choice among equally good fits can differ from SciPy.

```python
from piko.science import optimize

x, error = optimize.nnls([[1, 0], [0, 1]], [3, -2])
assert x.tolist() == [3.0, 0.0] and error == 2.0
fit = optimize.lsq_linear([[1, 0], [0, 1]], [3, -2], (0, 2), method="bvls")
assert fit.success and fit.x.tolist() == [2.0, 0.0]
```

### Nonlinear least squares

`optimize.least_squares(fun, x0)` minimizes a sum of residual losses.
The callback receives a real Piko vector and returns a scalar or vector of
residuals. Supply a dense Jacobian callback or select `"2-point"` or
`"3-point"` finite differences. Bounds are a pair of lower and upper
limits, scalar or per parameter. Inspect `success`, `message`, `x`, `cost`,
`fun`, `jac`, `grad`, `optimality`, `active_mask`, `nfev` and `njev` on
the returned `OptimizeResult`.

- `method="trf"` supports bounds, variable scaling and the linear, soft L1,
  Huber, Cauchy and arctangent losses. Pass `callback(x)` to observe
  accepted steps. Raising `StopIteration` stops the fit.
  For extreme outliers, Piko limits the curvature used in the step to
  the robust weight so that a large residual can still move the fit.
- `method="lm"` uses damped least squares for unconstrained problems with
  linear loss and at least as many residuals as variables.
  A pivoted QR factorization gives the full step when possible.
  Damping uses a singular value decomposition of the smaller triangular
  factor.
- Iterates, stopping criteria,
  function counts and diagnostics can differ from SciPy's. Sparse solvers,
  complex-step differentiation, parallel workers and verbose logs are
  unsupported.

`optimize.curve_fit(f, xdata, ydata)` returns fitted parameters and a
covariance estimate for a real model `f(x, *parameters)`. Use a response
vector matching the last dimension of the predictors. Supply `p0` for
a model with a variable argument count. Provide a positive standard
deviation, a vector of standard deviations or a positive-definite
covariance matrix as `sigma`. A scalar standard deviation also works with
an analytic Jacobian. Use `absolute_sigma=True` to skip residual scaling.
Use `nan_policy="omit"` to drop incomplete observations. With
`full_output=True`, the result also contains diagnostics, a message and
a termination code. `OptimizeWarning` indicates an unavailable covariance
estimate.

```python
import math
from piko.science import optimize

def line(x, slope, intercept):
    return slope * x + intercept

params, covariance = optimize.curve_fit(line, [0, 1, 2, 3], [2, 5, 8, 11])
assert math.isclose(params[0], 3.0) and math.isclose(params[1], 2.0)
assert covariance.shape == (2, 2)
```

### Linear assignment

`optimize.linear_sum_assignment(cost_matrix, maximize=False)` returns
sorted row indices and corresponding column indices. Each index can
appear at most once. Rectangular inputs match the smaller side.
Use positive infinity to prohibit a pairing when minimizing or negative
infinity when maximizing. Infeasible problems raise `ValueError`.
Tied solutions may select different pairs with the same total cost.

```python
from piko.science import optimize

rows, cols = optimize.linear_sum_assignment([[4, 1, 3], [2, 0, 5]])
assert rows.tolist() == [0, 1]
assert cols.tolist() == [1, 0]
```

### Systems of equations

Use `optimize.root(fun, x0)` for a square system. The default `"hybr"`
method alternates scaled dogleg steps and rank-one updates to a QR
factorization. Provide `jac` as a callable, return both residual and
Jacobian with `jac=True`, or let the solver use forward differences.
For a banded Jacobian, supply `options={"band": (lower, upper)}` to
perturb disjoint columns together. Storage and factorization remain dense.
Set `diag` to positive variable scales or leave it out for automatic
scaling and a safeguard against large changes along flat directions.

`optimize.fsolve` exposes the hybrid method with a separate `fprime`
callback. It returns the solution vector. With `full_output=True`,
it also returns a diagnostics dictionary, termination code and message.
Code 1 indicates convergence.

Use `optimize.root(..., method="lm")` or `optimize.leastsq` for a
least-squares solution with at least as many equations as unknowns.
`leastsq` returns the fitted vector and termination code (1–4 indicate
success). With `full_output=True`, it returns the vector, unscaled
parameter covariance or `None`, diagnostics, message and code.
A successful least-squares fit can have a nonzero residual.

All three interfaces accept extra positional arguments in `args`.
The evaluation budget includes numerical Jacobian probes. Diagnostics
may lack QR data when the budget expires during differentiation.
These methods do not support iteration callbacks. Check the residuals
and termination status before using an estimate.

```python
from piko.science import optimize

def equations(x):
    return [x[0] + x[1] - 3, x[0] * x[1] - 2]

solution = optimize.root(equations, [0.5, 2.5])
assert solution.success
assert max(map(abs, solution.fun)) < 1e-8
```

### Scalar optimization

Import `from piko.science import optimize`. Solvers operate on real scalar
functions. Supply additional positional arguments in `args`.

- `bisect`, `brentq` and `ridder` require a sign-changing bracket or an endpoint root.
- `newton` uses secant iteration without derivatives, Newton iteration with a
  first derivative, and Halley iteration with both derivatives. Pass callable
  derivatives. Set `full_output=True` to return the root and a `RootResults`
  object from these four functions.
- `root_scalar` returns `RootResults` directly. Select `bisect`, `brentq`,
  `ridder`, `secant`, `newton` or `halley`. A single starting point defaults to
  Newton iteration with a numerical derivative. A callback can return
  derivatives alongside the value with `fprime=True` or `fprime2=True`.
  Solver-specific options are unsupported.
- `minimize_scalar` defaults to bounded search with finite `bounds` and
  Brent’s method otherwise. It also supports `method="golden"`. Options
  include `maxiter` and `xatol` for bounded search or `xtol` otherwise.
  Inspect `success`, `x` and `fun` on the returned `OptimizeResult`.
- `bracket` expands two initial points to find a downhill bracket.
  `brent`, `golden` and `fminbound` return the minimizer by default or
  include function values and solver diagnostics with `full_output=True`.

```python
from piko.science import optimize

result = optimize.root_scalar(lambda x: x * x - 2, bracket=(1, 2))
assert result.converged
assert abs(result.root**2 - 2) < 1e-10
```

## DataFrame

### `DataFrame(data=None, schema=None, *, schema_overrides=None, orient=None)`

Create a frame from a dictionary of non-empty string names to equal-length
Series or finite ordered iterables, including ranges and generators. You can also
pass one Series or a sequence of Series. Column order follows input order
unless a schema supplies it. With no data, `DataFrame()` creates an empty
frame and `DataFrame(schema={"id": pk.Int64})` creates a typed empty column.

`schema` accepts a mapping of names to dtypes, a sequence of names, or a
sequence of `(name, dtype)` pairs. Use `None` to infer a dtype.
`schema_overrides` declares types for individual columns and takes precedence
over `schema` without changing the order. Plain Python values must match the
declared dtype, with widening from Boolean to integers or from Boolean and integers
to floating-point types. An existing Series uses its regular cast when a different dtype
is requested. Inferred columns still require one non-null type.

Use `orient="row"` for positional rows, such as
`DataFrame([(1, "paid")], schema=["id", "status"], orient="row")`. Rows must
all have the same width. For a sequence of sequences, `orient="col"` treats
each inner sequence as a column. If omitted, Piko infers rows when only the
row layout fits the schema, including for rows supplied as generators or
other finite ordered iterables. Ambiguous layouts use columns. Unnamed positional
columns are named `column_0`, `column_1`, and so on.

Frame transformations run immediately and return a new frame.

### Indexing and column access

Use `df["amount"]`, `df.get_column("amount")`, or `df.to_series(0)` to
get a [Series](#series). `get_columns()` returns all columns in schema
order, and `iter_columns()` yields them in the same order. Use
`get_column_index(name)` to find a column's position.

| Syntax | Result |
| --- | --- |
| `df[["region", "amount"]]` | Columns in the requested order |
| `df[0]`, `df[1:4]`, `df[[3, 0]]` | Rows by index, slice, or index sequence |
| `df[0, "amount"]` | The Python value at a single cell |
| `df[1:4, "amount"]` | A Series containing the selected rows |
| `df[1:4, ["region", "amount"]]` | A frame of the selected rows and columns |

Negative indices count from the end. In two-axis indexing, column selectors
also accept positions, slices, and Boolean masks. Use an integer Series
as a row index sequence or a string Series as a column selector. An empty
String Series selects zero columns. An empty integer Series selects zero rows
and retains the frame schema. A Boolean Series selects columns, with null
entries treated as false. On CPython,
named column slices include the end column in either direction, as in
`df[:, "region":"amount"]` or `df[:, "amount":"region":-1]`.
Monty requires integer or omitted slice boundaries.

`gather(indices, *, null_on_oob=False)` gathers rows in request order and
preserves duplicates. Supply an integer, a sequence, an integer Series, or
an expression that produces integer positions. A null index produces a
row of nulls. Index Series must have an integer dtype even when empty or
entirely null. Set `null_on_oob=True` to do the same for out-of-bounds indices.
`gather_every(n, offset=0)` takes every nth row starting at a non-negative
offset.
`row(index, named=False)` returns one tuple or, with `named=True`, a
dictionary. `item(row, column)` returns one cell. Omitting both indices
requires a 1 by 1 frame. `height`, `width`, and `dtypes` expose frame
metadata. On CPython, `len(df)` also returns the row count.

`equals(other, null_equal=True)` checks the shape, column names and order,
and row values. Compatible numeric dtypes can compare equal. NaNs compare
equal. Set `null_equal=False` to make null cells unequal.

### Arithmetic

Use `+`, `-`, `*`, `/`, `//`, and `%` between frames or with scalars
and Series. A frame pairs cells by position and retains the left column
name. For example, `orders + orders` doubles numeric amounts and
concatenates each text value with itself. To append rows, use
`pk.concat([orders, orders])`.

A scalar broadcasts to every cell, and a Series aligns by row in every
column. A one-element Series broadcasts. A null operand produces a null
cell. Piko pads missing rows and columns with nulls up to the larger
height and width for two-frame operations. An unpaired column keeps its
original name and dtype. Duplicate output names raise an error. Polars
can reject some unequal frame shapes.

Boolean sums use UInt32, and integer overflow raises `OverflowError`.
Numeric list columns pair equal-length lists element by element. Temporal
columns follow Piko's expression arithmetic rules. Eager division by zero
follows floating-point rules. Integer floor division and remainder by
zero produce null. Float floor division rounds the floating-point quotient
down. Float remainder uses that quotient in `a - floor(a / b) * b`.

### `from_dicts(records, *, schema=None) → DataFrame`

Convert a list of row dictionaries to a frame. Without a schema, columns follow
the order in which their names first appear across records. Missing fields are
filled with null. An explicit schema maps column names to [type names](#column-types)
and fixes their order and types, even when the input is empty or all-null.
List and dictionary fields infer List and Struct types recursively, so a
list of dictionaries becomes `List(Struct(...))`. Struct fields follow
their first appearance. Missing fields are null. A null struct remains
distinct from a struct whose fields are all null.

Use `from_dicts(frame.to_dicts(), schema=frame.schema)` to retain nested types
when a batch is empty or sparse. Declare fields with
`pk.Struct({"sku": pk.String, "quantity": pk.Int64})` and lists with
`pk.List(inner_dtype)`. An explicit schema rejects unknown fields at every
level and values that do not match their declared type. Row and list exports
return independent copies of nested data.

### `concat(items, *, how="vertical") → DataFrame`

Stack or align a non-empty iterable of frames. Stacking modes preserve frame
and row order. Typed empty frames contribute their schema and zero rows.
`frames=` is also accepted as a keyword for the input iterable.

| `how` | Behavior |
| --- | --- |
| `"vertical"` (default) | Require identical ordered schemas. Leading schema-less empty frames let the first frame with a schema establish it. |
| `"vertical_relaxed"` | Require identical ordered column names and promote compatible types. |
| `"diagonal"` | Use the union of columns in first-seen order and fill missing values with nulls. Shared columns must have the same type. |
| `"diagonal_relaxed"` | Use the union of columns and promote the types of shared columns. |
| `"horizontal"` | Append columns from equal-height inputs in frame order. |
| `"horizontal_extend"` | Append columns and pad shorter inputs with nulls up to the largest height. |
| `"align"`, `"align_full"`, `"align_inner"`, `"align_left"`, `"align_right"` | Join horizontally on the column names common to all inputs. Sort rows by those keys and keep columns in first-seen order. `align` uses a full join. |

Horizontal modes require distinct column names. A frame with no rows or
columns can be included in either horizontal mode. Alignment requires at
least one common column and distinct output names outside the keys. Null key
values stay unmatched. An empty iterable or incompatible schemas raise
`ValueError`.

In the relaxed modes, Null takes the other type, and Boolean, integers, and
floats promote in that order. Piko resolves the final dtype across all
batches before converting values. Combining UInt128 with a signed integer
can produce Int128. In that case, values above `2**127 - 1` become null.
Inside a list or struct, only the overflowing element or field becomes null.

Text can absorb numbers, Booleans, dates, and datetimes. Float16 and Float32
values use the shortest decimal that round-trips through Float32. For
example, `0.1` stored as Float16 becomes `"0.099975586"`, while Float32
produces `"0.1"`. Dates combined with Datetime are converted to timezone-naive
midnight. These rules also apply within lists and structs. Struct fields can
be added, with nulls in earlier batches. Piko keeps temporal values typed
when mixed with numbers and rejects incompatible schemas.

Pass Series to the default `"vertical"` mode to concatenate equal-typed
columns, using the name of the first Series.

### `hstack(columns) → DataFrame`

Append columns from another DataFrame or a list or tuple of Series. Each added
column must match the input height and have a distinct name.

### `vstack(other) → DataFrame`

Return a frame with the rows of `other` appended. Both frames must have the
same ordered schema.

### `sum_horizontal(*, ignore_nulls=True)` and `mean_horizontal(*, ignore_nulls=True)`

Compute one sum or mean per row, returning a Series named `sum` or `mean`.
The corresponding expression functions accept column names, literals,
expressions, and selectors as positional arguments or as a list or tuple.

```python
totals = orders.with_columns(
    total=pk.sum_horizontal("subtotal", "tax"),
    average=pk.mean_horizontal(pk.col("subtotal", "tax")),
)
```

With `ignore_nulls=True`, numeric sums are zero for an all-null row and means
are null. A sum of only Null-typed inputs keeps the Null dtype. With
`ignore_nulls=False`, any null operand produces a null result. Numeric and
Boolean values can be combined. Boolean sums use UInt32. Means preserve floating-point
widths and yield Float64 for integer and Boolean inputs. `sum_horizontal()`
also concatenates strings and can sum Duration values. Supply at least one selected column or expression.

### `min_horizontal()` and `max_horizontal()`

Return the smallest or largest non-null value per row as a Series named
`min` or `max`. The top-level expression functions accept names,
expressions, and selectors. Compatible scalar columns share a common dtype.
An all-null row returns null. A float row returns NaN only when all its
non-null values are NaN.

Use `pk.all_horizontal(*exprs)` and `pk.any_horizontal(*exprs)` for row-wise
Boolean tests. They accept Boolean columns and numeric columns, where zero is
false. A false input resolves `all_horizontal` to false, and a true input
resolves `any_horizontal` to true. A remaining null makes the result null.

Use `pk.concat_str(*exprs, separator="", ignore_nulls=False)` to combine
scalar values as text. It accepts strings, numbers, Booleans, dates, and
datetimes. Nulls propagate by default. With `ignore_nulls=True`, null
values are skipped and an all-null row becomes the empty string.

### `select(*columns, **named_columns) → DataFrame`

Return the requested columns in the given order. Supply exact column names or
expressions individually or as a single list or tuple. Use `alias(name)` to
name a computed output, or pass it by keyword, as in
`frame.select(total=pk.col("x").sum())`. An empty selection returns a frame with shape `(0, 0)`.

A selection containing only literals, literal-only expressions, or reductions
returns one row even for an empty frame. When selected alongside a row-level
column, literals and whole-frame reductions broadcast to that column's height.
A reduction over a literal or a literal-only expression has one input value per frame or group. For example,
`pk.lit(2).sum()` returns `2` and `pk.lit(2).count()` returns `1`.

### `min() → DataFrame` and `max() → DataFrame`

Return one row with the smallest or largest value for each column. The
result keeps the column names and types and follows the rules for
`Expr.min()` and `Expr.max()`.

### `median() → DataFrame` and `quantile(quantile, interpolation="nearest") → DataFrame`

Return one summary row in the original column order. `median()` reduces numeric
and Boolean columns, and `quantile()` reduces numeric columns. Other columns
retain their types and return null. Pass a list or tuple of fractions to
`quantile()` for a list of results per numeric column.

### `std(ddof=1) → DataFrame` and `var(ddof=1) → DataFrame`

Return one summary row with the standard deviation or variance of each numeric
or Boolean column. Other columns retain their types and return null.

### `with_columns(*columns, **named_columns) → DataFrame`

Add or replace columns using exact names or expressions. Matching output names
replace existing columns in place in the output order, and new names append in
argument order. Keyword arguments name their results. String arguments refer to
columns, and other supported scalar keyword values are broadcast across rows.
Use `pk.lit(value)` for a literal string. Expressions in the same call all read
from the input frame. Use two calls when an expression depends on a column
computed by another expression. Supply at least one column and give each
argument a distinct output name.

### `filter(*predicates, **constraints) → DataFrame`

Keep rows where every predicate is true, in input order. Pass column names,
expressions, Boolean scalars, Boolean Series, or list and tuple masks.
Use a list or tuple of expressions to supply predicates together. All predicates evaluate against
the original frame. False and null results drop the row.

A single mask entry broadcasts. Otherwise, a mask must match the frame height.
Keyword constraints compare a column to a scalar for equality. For example,
`orders.filter(pk.col("amount").gt(0), region="DE")` applies both tests.

### Filling and dropping missing rows

`fill_null(value=..., strategy=None, limit=None, matches_supertype=True)`
fills compatible columns when given a scalar. Integers and floats promote
together by default. With `matches_supertype=False`, typed columns must
match the scalar's dtype. Untyped Null columns can take the scalar's dtype
in either mode. A strategy or expression is applied column by column using
the original frame.

`fill_null()` and `fill_nan()` preserve the frame's rows and schema when
no columns match the fill operation.

`fill_nan(value)` replaces NaNs in floating-point columns and preserves
nulls. `drop_nulls(subset=None)` drops rows containing a null in the selected
columns. `drop_nans(subset=None)` drops rows containing a NaN in the selected
floating-point columns. An explicit subset can include numeric and Null
columns. Omit the subset to check every floating-point column.

### `sort(by, *more_by, descending=False, nulls_last=False, maintain_order=False) → DataFrame`

Sort stably by column names or expressions, passed individually or as a single list or
tuple. The first name is the primary key. Both `descending` and `nulls_last`
accept a Boolean applied to every key or a list or tuple with one Boolean per
key. Nulls are first by default in either direction. Equal sort keys retain
their input order with either value of `maintain_order`.
NaNs sort after numbers in ascending order and before them in descending order.
List keys compare element by element, with null elements first in ascending
order. The `nulls_last` flag controls the placement of whole null cells.

### `top_k(k, *, by, reverse=False)` and `bottom_k(k, *, by, reverse=False)`

Select up to `k` rows by the largest or smallest keys. Pass column names,
expressions, or selectors as sort keys. `reverse` flips a key's direction
and accepts a Boolean or one Boolean per key. Non-null keys take precedence
over nulls for either method. Piko returns rows in key order and preserves
input order for equal keys.

### `head(n=5) → DataFrame`

Return up to the first `n` rows, where `n` is a non-negative integer.
`head(0)` returns an empty frame with the same schema.

### `reverse() → DataFrame`

Reverse the row order while retaining the column order and types.

### `unique(subset=None, *, keep="first", maintain_order=False) → DataFrame`

Compare all columns by default, or pass a column name or a list or tuple of
names as the key. Use `keep="first"` or `keep="last"` to choose which
occurrence survives. Piko uses the first occurrence for `keep="any"`.
`keep="none"` keeps only rows whose key appears once. Nulls compare equal
to other nulls, float NaNs compare equal to other NaNs, and list cells compare
element by element.

The retained rows stay in input order with either value of `maintain_order`.
The [ticket triage example](https://github.com/jaheba/piko/blob/main/examples/ticket_triage.py) sorts chronologically
before keeping the last row per ticket.

### Partitioning and distinct rows

`is_duplicated()` and `is_unique()` return Boolean Series for use as row
masks. A duplicate mask marks every occurrence of a repeated row.
`n_unique(subset=None)` counts distinct rows, optionally after projecting
column names or expressions.

`partition_by(by, *more_by, include_key=True, as_dict=False,
maintain_order=True)` splits the frame into groups in first-seen order.
Set `include_key=False` to remove grouping columns from each frame.
With `as_dict=True`, keys are tuples of the original scalar values.
For datetimes with a named time zone, dictionary keys use the UTC offset
observed at each timestamp so both occurrences of a repeated hour can
serve as distinct keys. The partitions retain the original timestamps.

### `join(other, on=None, how="inner", **options) → DataFrame`

Use `on` for shared keys, or provide both `left_on` and `right_on` for keys
named separately. Each accepts column names, expressions, or sequences of
either. Integer keys may differ in width and signedness if one integer
dtype can represent both ranges. This excludes UInt128 paired with a signed
integer, even when both columns are empty. Piko compares integer keys
exactly, including values above `2**53`.

Float keys may differ in width. Matching uses the stored values, so
Float16 and Float64 representations of `0.1` are distinct. NaN keys match
other NaNs. Integer and float keys cannot be mixed. Other key types must
match, including nested Struct or List types. Set `nulls_equal=True` to
match null key columns.
Joins and grouping compare timezone-aware Datetime keys by instant.
The two occurrences of a local time when clocks move back are distinct.

| `how` | Output |
| --- | --- |
| `"inner"` (default) | Every matching pair. |
| `"left"` | Every left row, with nulls on the right for unmatched rows. |
| `"right"` | Every right row, retaining right keys and filling unmatched left columns with null. |
| `"cross"` | Every pair of rows. Omit join keys. |
| `"full"` | All matching pairs and unmatched rows from either side. Both sets of key columns appear by default. |
| `"semi"` | Left rows with a match, once per left row. |
| `"anti"` | Left rows without a match. |

For named join keys, `coalesce=None` merges keys by default except in
full joins. Use `coalesce=True` to merge the full join keys and fill the left
key from the right on unmatched right rows. A coalesced full join uses the
smallest dtype that covers both key types, so Int8 and UInt64 produce
Int128, and Float16 and Float32 produce Float32. Other joins keep each
visible key's original dtype. Use `coalesce=False` to retain both sets of
keys. Joins with computed keys retain the original columns on both sides.
Overlapping right column names receive `suffix="_right"` by default. Any
remaining output-name collision raises `ValueError`.

Right joins use right-first order by default. Other joins use left-first order by default. `maintain_order="left"` and
`"left_right"` also use left-first order, with matches expanded in right row
order. `"right"` and `"right_left"` use right-first order, with matches expanded
in left row order. In each case, unmatched rows from the other side come last.
Semi and anti joins retain the original left row order.

| `validate` | Required uniqueness |
| --- | --- |
| `"m:m"` | No uniqueness check |
| `"1:1"` | Both frames |
| `"1:m"` | Left frame |
| `"m:1"` | Right frame |

Uniqueness checks apply to matchable keys, including null keys when
`nulls_equal=True`. Semi and anti joins use the default `validate="m:m"`.
Piko supports validation on right joins, which Polars 2.2.0 rejects.
With `nulls_equal=False`, repeated null keys are ignored during validation
even in full joins, where Polars 2.2.0 can report a uniqueness violation.
See the [invoice reconciliation example](https://github.com/jaheba/piko/blob/main/examples/invoice_reconciliation.py)
for a one-to-one left join.

### `group_by(*columns, maintain_order=False, **named_keys) → GroupBy`

Group by column names or key expressions individually or as a list or tuple.
Keyword arguments name computed keys, as in `group_by(year=pk.col("day").dt.year())`.
Groups appear in first-seen order with either value of `maintain_order`.
A saved grouping reuses its row indices across calls to `agg()`.

### `schema → dict[str, str]`

A snapshot that maps column names to [type names](#column-types) in column
order. Editing the snapshot leaves the underlying column types intact.

### `columns → list[str]`

Column names in frame order. Use `frame[name].to_list()` to export the values
of a single column. The Series also exposes its `name` and `dtype`.

### `shape → tuple[int, int]`

A pair containing the row count followed by the column count.

### `rows(*, named=False) → list`

Return all rows as tuples in column order. Pass `named=True` to get dictionaries
keyed by column name. Nulls are represented by `None`.

### `to_dict(*, as_series=True) → dict`

Return an ordered dictionary of Series. Pass `as_series=False` to return
independent Python lists.

### `to_dicts() → list[dict]`

Return all rows as dictionaries, equivalent to `rows(named=True)`. Use
`head(n).to_dicts()` to export a preview.

### Editing and inspecting rows and columns

`rename(mapping, *, strict=True)` renames columns simultaneously. A mapping or a
function accepts the old names. `drop(*columns, strict=True)` removes columns.
With `strict=False`, both methods ignore missing names in a mapping or list.
Dropping the last column preserves the row count.

`slice(offset, length=None)` accepts a negative offset from the end.
`tail(n=5)` returns the last rows, and a negative `n` skips the first
`abs(n)` rows. `with_row_index(name="index", offset=0)` prepends a UInt32
row number. `iter_rows(named=False)` exports one row at a time as a tuple, or
as a dictionary with `named=True`. Exported list cells are copied.

`cast(dtype, strict=True)` converts every column. Pass a name-to-dtype mapping
to convert specific columns. `is_empty()` checks for zero rows. `count()` and
`null_count()` report non-null and null counts per column. `sum()` and
`mean()` summarize numeric and Boolean columns in the original order.

### Reshaping

| Method | Behavior |
| --- | --- |
| `explode(columns, *more_columns, empty_as_null=False, keep_nulls=True)` | Emit a row per list element. Multiple list columns must expand to the same length in each row. Empty lists emit zero rows by default. |
| `unpivot(on=None, *, index=None, variable_name="variable", value_name="value")` | Keep identifier columns and stack the measured columns into name/value pairs in column order. Numeric value types promote as in relaxed concatenation. |
| `pivot(on, *, index=None, values=None, aggregate_function=None, sort_columns=False, separator="_")` | Build columns from distinct keys in first-seen order. Duplicate cells require an aggregation. Supported names are `min`, `max`, `sum`, `mean`, `median`, `first`, `last`, and `len`. |

### Struct columns

`pk.struct(*exprs, **named_exprs)` packs expressions or selected columns
into one Struct. Field names follow the output names of those expressions.
Use `expr.struct.field(name)` or `series.struct.field(name)` to extract a
typed field. A null parent struct yields a null field value.

`unnest(columns=None, *more_columns, separator=None)` replaces Struct
columns with their fields in schema order. Omit the selection to unnest
all Struct columns. Set a separator to prefix each new name with its
parent column name. Duplicate output names raise an error.

```python
orders = pk.from_dicts(
    [
        {
            "customer": {"country": "DE"},
            "items": [{"sku": "A", "quantity": 2}],
        },
        {
            "customer": {"country": "DE"},
            "items": [{"sku": "A", "quantity": 3}],
        },
    ]
)
totals = (
    orders.unnest("customer")
    .explode("items")
    .unnest("items")
    .group_by("country", "sku")
    .agg(pk.col("quantity").sum())
)
assert totals.rows() == [("DE", "A", 5)]
```

### Time-based windows

`group_by_dynamic(index_column, *, every, period=None, offset=None,
include_boundaries=False, closed="left", label="left", group_by=None,
start_by="window")` creates buckets for grouped aggregation. Set `every`
for the spacing between windows and `period` for their length. Windows
can overlap when the period exceeds the spacing. Empty windows are omitted.
`label` selects the left boundary, right boundary, or first data point.
With `include_boundaries=True`, Piko includes lower and upper boundary
columns. Date boundaries are returned as Datetimes at midnight.
`start_by="datapoint"` starts at the first observation and ignores the offset.
For monthly intervals, Polars and Piko calculate each start from the original
anchor and each end from that window's start. A January 31 anchor can leave
a gap between the February 28–March 28 window and the March 31 start.
Use the default `start_by="window"` with `every="1mo"` and no offset to
include every date in its calendar month.
For weekly intervals, a weekday such as `start_by="sunday"` sets the weekly
anchor.

`rolling(index_column, *, period, offset=None, closed="right", group_by=None)`
creates a window for each observation. The default window extends from
`index - period` to `index`, excluding its lower boundary. An explicit offset
moves the lower boundary relative to the observation. Duplicate index
values share the same window and each observation gets its own output row.
Empty windows still produce an aggregation result.

```python
daily = balances.group_by_dynamic("timestamp", every="1d", group_by="account").agg(
    total=pk.col("balance").sum(),
)
trailing = balances.rolling("timestamp", period="7d", group_by="account").agg(
    total=pk.col("balance").sum(),
)
```

Both methods require ascending, non-null indices within each group. They
accept Date and Datetime values or integer indices. Use `"2i"` for two integer
index units. Durations may be strings such as `"3h"`, `"1d"`, `"2w"`, and
`"1mo"`, or Python timedeltas. Date windows require whole-day intervals.
Month intervals use calendar arithmetic. Datetime groups require naive
timestamps or a common fixed UTC offset. Set `closed` to `"left"`,
`"right"`, `"both"`, or `"none"` to control endpoint inclusion. Piko emits
groups in first-seen order and windows in index order within each group.
When the index is a computed expression, aggregations can reference its
computed values by the expression's output name.

`upsample(time_column, *, every, group_by=None, maintain_order=False)`
builds a regular grid from the first to the last observed index in each
group. Existing rows on the grid are kept, including ties. Added rows
carry the group keys and contain nulls in the other columns. Observations
off the grid are omitted. Use `interpolate()` to linearly fill gaps between
values. Leading and trailing nulls remain null.

On expressions and Series, `interpolate(method="nearest")` instead selects
the closest observation, preferring the later one on a tie.
`interpolate_by(by)` uses numeric or Date/Datetime coordinates and restores
input order after interpolation. It requires equal lengths and non-null,
finite coordinates. Linear interpolation promotes integer values to
Float64 and preserves temporal types for positional interpolation.
Piko interpolates between finite numeric endpoints even if their difference
overflows Float64. Polars can produce infinity for the same gap.

### As-of and predicate joins

`join_asof(other, *, on=..., by=None, strategy="backward", tolerance=None)`
matches each left row to a right key in the same partition. Both inputs must
be sorted by the as-of key within each partition. Use `strategy="backward"`
for the latest preceding record, `"forward"` for the next, or `"nearest"` for
the closest. Use a numeric distance, `timedelta`, or a fixed-duration string
such as `"36h"` for temporal tolerances. Date tolerances expressed as numbers
are in days. Datetime and Duration tolerances are in microseconds. The
absolute tolerance applies in either direction. String keys support
backward and forward matching without a distance limit.

`allow_exact_matches=False` skips equal keys. `left_on` and `right_on`
accept distinct column names or expressions. Partition names can differ
with `by_left` and `by_right`. By default, matching named as-of keys with
the same name appear once. Set `coalesce=False` to retain both columns.
NaN is invalid as an as-of key.

`join_where(other, *predicates, suffix="_right")` keeps pairs that satisfy all
predicates. Equality predicates between compatible columns on opposite sides
use a key index, including joins on multiple column pairs. Integer widths
and float widths can differ under the same lossless promotion rules as
`join()`. When an equality join
also has simple cross-frame ordering predicates, Piko applies those predicates
to rows with matching keys. Simple ranges use a sorted index when a point column
and one or two bound columns from the other frame have compatible types.
Other row-wise predicates
can scan one left row at a time and retain only matches. Predicates that depend
on the full input, such as reductions and shifts, evaluate over the cross
product. Ordinary equality joins use a key index.

### Lazy queries

Use `frame.lazy()` to defer operations on an existing dataframe.
`pk.LazyFrame(data=None, schema=None, *, schema_overrides=None, orient=None)`
constructs an in-memory dataframe immediately and defers the query. If
`data` is already a Piko dataframe, pass it without constructor options.

`pk.scan_parquet(source, *, n_rows=None, int96_as_ns=False, zstd_dict=None, external_files=None)` defers [Parquet input](#parquet-input-and-output)
and reads types from the file footer at collection.

`pk.scan_csv(source, *, has_header=True, separator=",", schema=None,
schema_overrides=None, null_values=None, n_rows=None)` defers a CSV read
from a path, UTF-8 bytes or a nonempty list of paths or byte strings.
The source must be reusable. Each `collect()` runs the query again,
reopening paths and returning a dataframe. Piko caches
the optimized plan and starts each execution with fresh accumulators.
Use `explain()` for the optimized plan or `explain(optimized=False)` for the
original operations. Both work without opening files. The text format is
specific to Piko.

```python
orders = b"country,status,cents\nDE,paid,900\nGB,void,200\nDE,paid,300\n"
query = (
    pk.scan_csv(orders, schema_overrides={
        "country": pk.String, "status": pk.String, "cents": pk.Int64,
    })
    .filter(pk.col("status") == "paid")
    .group_by("country")
    .agg(revenue=pk.col("cents").sum())
    .sort("revenue", descending=True)
    .head(10)
)
assert query.collect_schema() == {"country": pk.String, "revenue": pk.Int64}
assert query.collect().rows() == [("DE", 1200)]
```

`collect_schema()` returns an ordered dictionary of column names and Piko
dtypes. Polars returns a `Schema` object. Piko resolves expressions on empty
inputs and reads the CSV header to check column names. It reads data records
when it needs to infer a required type. Conversions, mask lengths and join
key uniqueness can still fail during `collect()`.

Chain `filter`, `select`, `with_columns`, `group_by(...).agg(...)`, `sort`
and `head` with their eager arguments. `limit(n=5)` is an alias for `head`.
Piko accepts non-negative limits. Groups keep first-seen order.
`join(other, ...)` takes another `LazyFrame` and supports the same keys,
join types, validation and ordering options as `DataFrame.join`. Each
branch is optimized independently. Both branches materialize at the join.
Polars execution options such as `allow_parallel` are unsupported.

```python
regions = pk.LazyFrame({"country": ["DE", "GB"], "region": ["EU", "UK"]})
report = query.join(regions, on="country", how="left", maintain_order="left")
assert report.collect().rows() == [("DE", 1200, "EU")]
```

#### Projection and predicate pushdown

For joins on column names, an explicit `select` can narrow both inputs
before the join. Piko keeps the join keys and any columns used in intervening
row-wise filters. The original schemas determine suffixes and key coalescing.
For example, the right value keeps its suffix even when the query discards
the corresponding left value.

```python
a = pk.LazyFrame({"id": [1], "value": [10]})
b = pk.LazyFrame({"id": [1], "value": [20], "extra": [0]})
q = a.join(b, on="id").select("value_right")
assert q.collect().rows() == [(20,)]
```

With `schema=`, Piko knows each CSV column name when planning. For
headered CSV scans with partial or inferred types, `explain()` can show
`PROJECT AT COLLECTION USING CSV HEADERS`. Each `collect()` or
`collect_schema()` reads the current headers before reopening the inputs
to read the required fields. Only filters may precede the join on a branch
that needs this header check. Headerless inputs need a complete schema
for this optimization.

Computed join keys, cross joins and nested right branches use the original
join inputs. Semi and anti joins can discard the right payload even without
a final selection. Piko checks for name collisions before pruning. Unused
CSV fields can skip inference and conversion, so errors in those values may
go unreported. Piko checks the actual key types after inference and validates
key uniqueness against the data when requested.

A selection with explicit window expressions can also narrow a scan to its
value, partition and ordering columns. Windows still see all input rows.
For example, `select(pk.col("v").sum().over("g")).head(1)` must include
later rows in the first group's total.

A final `select` can prune unused expressions from earlier row-wise
`with_columns` and `select` calls, including across simple filters.
For example, the following query returns both the new price and the price
that existed before the update.

```python
items = pk.DataFrame({"price": [4, 7], "qty": [2, 1]})
result = (
    items.lazy()
    .with_columns(price=pk.col("price") + 1, old=pk.col("price"),
                  total=pk.col("price") * pk.col("qty"))
    .select("old", "price")
    .collect()
)
assert result.rows() == [(4, 5), (7, 8)]
```

Sibling expressions read the same input schema. Piko skips the unused
`total` calculation but still rejects missing input names and duplicate
outputs. Piko reports both cases with `ValueError`. Polars uses
`ColumnNotFoundError` and `ComputeError` for these cases. Pruning requires
known input types and explicit column dependencies.

Piko can move a row-wise filter ahead of a `select` or `with_columns`
when its inputs pass through unchanged or have simple aliases. For example,
`items.lazy().with_columns(total=pk.col("price") * pk.col("qty")).filter(qty=2)`
computes the total only for rows with quantity two. Arithmetic errors in
discarded rows can go unreported. A replacement used in a predicate,
a materialized mask, a shift, a window or an aggregate can prevent this
rewrite. Filters stay on their original side of limits, sorts and joins.

#### CSV execution

For multiple files, pass an explicit list in the desired order. Piko opens
one file at a time. Each nonempty file must have the same ordered header
when `has_header=True`. A quoted field must end in the file where it began.
The optional `n_rows` limit, type inference, filtering, grouping and ranking
apply across the combined records. An early preview can finish without
opening later files. Header checks apply only to files the query opens.

```python
parts = [b"team,n\nA,2\nB,4\n", b"team,n\nA,3\n"]
totals = (
    pk.scan_csv(parts, schema={"team": pk.String, "n": pk.Int64})
    .group_by("team", maintain_order=True)
    .agg(total=pk.col("n").sum())
)
assert totals.collect().rows() == [("A", 5), ("B", 4)]
```

On Monty 1.7.0 the first read of a mounted file can allocate the entire
file, even for a short preview. Split large inputs into smaller files and
pass their paths to `scan_csv` to limit that cost. Passing byte strings
keeps the input bytes in memory throughout the query.

A simple selection or aggregation can identify the inputs to read.
Piko skips storing and converting unused columns. CSV syntax and row width
are still checked on parsed records.

For a typed CSV scan, `head(n)` can stop parsing after the first `n` rows
(`ROW LIMIT`) or the first `n` matches after simple row-wise filters
(`MATCH LIMIT`). Simple selections can precede the limit. The source
`n_rows` cap still counts input rows, including rejected rows. Records
beyond the stopping point are never parsed, so errors there go unreported.
Use a full read to validate the entire file.

Declare all required columns using `schema` or `schema_overrides`.
`IF FULLY TYPED` means the reader checks coverage against the header at
collection time. Headerless previews require a full schema for early stopping.
A required type that needs inference forces a full read up to `n_rows`.
A sort, aggregation or window before a preview can require every input row.

A typed scan can stream one `select` or `with_columns` that shifts columns
in input order, including multiple offsets in the same projection. Use
integer offsets and literal fills, as in `pk.col("v").shift(-2, fill_value=0)`.
The reader keeps enough earlier and later rows to evaluate each batch.
For an unfiltered `head(10)`, this example needs at most 12 input rows.
The source `n_rows` cap still applies. A filter combined with a shift
prevents preview pushdown.

For a previous value within each group, use
`pk.col("v").shift(2).over("account")`. A typed scan retains the last two
values per account, including nulls, across batches and input files. Rows
stay in input order. Each shifted output keeps its own history, so memory
grows with the number of groups and the offset. Use nonnegative offsets,
named partition columns and the default `group_to_rows` mapping. Multiple
partition columns are supported.

Grouped shifts with negative offsets, explicit `order_by`, computed keys
or other mapping strategies use materialized evaluation. The same applies
to nested shifts and projections mixing grouped and ungrouped shifts.

A shift can feed a streaming aggregation or top-k directly. Collecting
the entire shifted column still takes space for every output value.

`STREAM THROUGH AGG` means the reader normally processes 2,048 rows at a time
and retains state for each group. Larger shift offsets can increase the batch
size. The streaming path accepts simple row-wise
filters and selections followed by grouping on column names with direct
column `sum()`, `mean()`, `count()`, `min()`, `max()`, `first()`, `last()` or
`pk.len()`. Both endpoints support `ignore_nulls=True`. Operations after
grouping run on the result. Row-wise `with_columns` can also stream when
a full schema or preceding selection establishes the input columns.
Unsupported operations materialize the input and use eager evaluation.

When `head(k)` immediately follows `sort(...)`, the lazy plan shows
`TOP_K k`. Piko ranks row indices in batches and gathers only the requested
rows. It preserves stable ties, computed keys, per-key directions and
`sort`'s null placement. For example, `frame.lazy().sort("score",
descending=True).head(10).collect()` keeps nulls first by default.
Use `nulls_last=True` to match eager `top_k(10, by="score")`.

Lazy `top_k(k, *, by, reverse=False)` and `bottom_k(k, *, by, reverse=False)`
use the eager methods' non-null preference and stable tie ordering. Polars
does not guarantee the output order of those methods. Add an explicit
`sort` for portable ordering.

`STREAM THROUGH TOP_K` and `STREAM THROUGH BOTTOM_K` use typed CSV batches of up to
`max(2048, 2 * k)` records with row-wise sort keys. Each batch competes
with up to `k` earlier winners. Earlier rows win ties. This reads the full
input because a later row can outrank the current winners. Large limits
can fit the whole input in one batch. Sort keys that depend on other rows,
such as shifts, require materialization.

### Text input and output

In the [browser notebook](browser.md#download-data-on-demand), use
`response = await js.fetch(url)` after `import js`. Check `response.ok`
and pass `await response.bytes()` to the CSV, JSON, or NDJSON reader.

`pk.read_csv(source, *, has_header=True, separator=",", schema=None,
schema_overrides=None, columns=None, null_values=None, n_rows=None)`
accepts a path, UTF-8 bytes, or a readable stream. CSV infers Boolean, Int64, Float64,
String and Null columns. Integer fields outside the Int64 range stay text
unless you declare a numeric dtype, for example `schema_overrides={"id": pk.UInt64}`.
A mixed numeric column stays text if promoting an integer to Float64 would
lose precision. Numeric-looking fields with surrounding whitespace,
underscores, or a leading plus on an integer also stay text. Use
`schema_overrides={"id": pk.String}` to preserve an identifier column
verbatim. Schema overrides preserve header order.

`columns` selects columns by name or position and returns them in the
requested order. Negative positions count from the end. Use `null_values`
with a string, a sequence of strings, or a mapping of column names to
strings. Matching fields are null before type inference. `n_rows` limits
the number of data records parsed and used for inference, including for
headerless files. Supply a schema to declare types when reading zero rows.
Piko requests bounded blocks from paths and streams with sized reads.
The underlying runtime may buffer more data. For binary input,
UTF-8 decoding stops at the last requested record. Fields may exceed 128 KiB.

The readers accept a leading UTF-8 byte order mark. CSV rejects unclosed
quoted fields and unexpected characters after a closing quote. CSV records
end at CR, LF, or CRLF. Other Unicode line breaks are field content. An unquoted
empty field is null and a quoted empty field is an empty string unless it
matches a null marker. Short non-blank records are padded with nulls. Piko preserves
the row count when a zero-column frame is written to CSV and read back.
For headerless CSV, leading blank records are null rows if a later record
establishes a single column. If every record is blank, supply a one-column
schema to read them as nulls. Without a schema they remain zero-column rows.
`pk.read_json(source, *, schema=None)` reads an array of records.
`pk.read_ndjson(source, *, schema=None)` reads one JSON object per line and
skips blank lines. NDJSON parses records incrementally and accumulates the selected
columns as it reads. Both accept the same source types as CSV, including nested
objects and arrays within records. An explicit schema selects the declared
columns and struct fields. Missing fields are null. A String field can
preserve the decimal digits of integer identifiers outside Int64. Declaring
Date or Datetime parses ISO text, including inside lists and structs.
Declaring Duration reads the elapsed-time text written by Piko's JSON,
NDJSON, and CSV writers.
JSON output encodes non-finite floats as null. The three text writers use UTC
for datetimes with fractional-second offsets so their readers can recover
the instant.
Use Python or mounted filesystem paths as appropriate for
the host runtime.

`write_ndjson(file=None)` writes one JSON record per line. Like `write_json()`,
it returns text when no destination is supplied.

`write_csv(file=None, *, include_header=True, separator=",")` accepts scalar
columns. `write_json(file=None)` writes row records. Both return text if
`file` is omitted, or write to a path or text stream. Paths receive UTF-8
bytes and can refer to a writable Monty mount.

### Parquet input and output

The optional `piko-parquet` distribution provides the pure-Python
`piko.parquet` subpackage. Use `import piko.parquet as pq` to call
`pq.read_parquet(source)`, `pq.scan_parquet(source)` or
`pq.write_parquet(frame, file=None)` directly. The Piko functions and
frame method below use the same implementation.

In a source checkout, `uv sync --locked` installs the workspace. On Monty,
mount `piko-parquet/src/piko/parquet` at `/data/piko/parquet` alongside
`piko/src` at `/data`.

```python
orders = pk.DataFrame({
    "id": [1, 2, 3],
    "items": [[{"sku": "A", "qty": 2}], [], None],
})
data = orders.write_parquet(compression="zstd", row_group_size=2)
preview = pk.read_parquet(data, columns=["id"], n_rows=2)
assert preview.rows() == [(1,), (2,)]

query = pk.scan_parquet(data).filter(pk.col("id").ge(2)).select("items")
assert query.collect_schema() == {"items": orders.schema["items"]}
assert query.collect().rows() == [([],), (None,)]
```

`pk.read_parquet(source, *, columns=None, n_rows=None, int96_as_ns=False, zstd_dict=None, external_files=None)` accepts bytes, a path
or a binary stream. Pass a nonempty sequence of distinct top-level names or
nonnegative indices to select and order output columns. Set `n_rows=0` to
read only the schema. Seekable inputs allow the reader to fetch the footer
and selected chunks. Non-seekable streams, including Monty 1.7 mounts,
are buffered in memory. Selecting a nested column reads all its children.

`pk.scan_parquet(source, *, n_rows=None, int96_as_ns=False, zstd_dict=None, external_files=None)` accepts paths, bytes, seekable binary streams
or an ordered list of these sources. Each collection reopens paths and
seeks within streams. Keep streams open while using the query. In the
[browser notebook](browser.md#scan-remote-parquet), pass `js.open_url(url)`
to read remote chunks using HTTP byte ranges.
The first footer determines the schema and further files must agree on the
selected columns and types. The source row limit applies across files
before filtering. Use `filter(...).head(n)` to limit matching rows instead.

Lazy scans can project columns, skip row groups using min/max and null-count
statistics, and stop early for previews. Simple comparisons against integer,
Boolean, date and string literals can rule out groups. Piko still checks
the full predicate on candidate rows. Without usable statistics, a single
simple comparison or `is_null()` can read its column first and skip the
other columns in groups with no matches. Eligible reductions, shifts and
top-k plans process one row group at a time. Other plans can materialize
all selected rows.

Both readers accept `external_files`, a dictionary from paths listed in the
footer to file bytes. Paths inside metadata are never opened automatically.
For Zstandard files that need an external dictionary, pass the same bytes
to the writer and readers with `zstd_dict=`. Keep these bytes with the file.

`frame.write_parquet(file=None, *, compression="uncompressed", row_group_size=None, page_entries=65536, use_deprecated_int96_timestamps=False, use_legacy_lists=False, zstd_dict=None)`
returns bytes when called without a destination. Otherwise it writes to a
path or binary stream and returns `None`. Frames need at least one column.
A row group defaults to 65,536 rows. Each leaf splits into pages of
`page_entries` entries, counting list elements and null markers separately.
The decoder and writer bound a single data page to 2²⁴ entries.

Parquet preserves numeric widths, Boolean, String, Binary, Decimal, Date,
Datetime, time and nanosecond timestamps, Null, lists, maps and nonempty
structs. A fixed-length binary column reads as `Binary` and writes as
variable-length bytes. Piko stores 128-bit integers as 16 little-endian bytes
and durations as signed microseconds, with `piko:types` footer metadata.
Other readers see the physical binary and integer fields. Polars 2.2 can
expose an untyped Null column as Int32.

The default three-level list layout distinguishes null lists, empty lists
and null elements. The reader also accepts unannotated repeated fields and
older list layouts. Use `use_legacy_lists=True` to write two-level lists.
Their elements must be non-null.

Python datetimes write at microsecond precision. Aware values preserve the
instant in UTC and lose the original zone name or offset. A field cannot
mix naive and aware timestamps. Nanosecond timestamps read as `DatetimeNs`
or `DatetimeNsUTC`. To exchange legacy INT96 timestamps, write naive
datetimes or `DatetimeNs` with `use_deprecated_int96_timestamps=True`.
Read INT96 as naive datetimes by default, or pass `int96_as_ns=True`
for exact nanosecond counts. A conversion that would lose precision raises.

Compression options are `"uncompressed"`, `"snappy"`, `"gzip"`, `"lz4"`
(raw blocks) and `"zstd"`. The reader handles V1 and V2 pages, including
plain, dictionary, delta and byte-stream-split values, and verifies page
checksums when present. The writer emits V1 pages and can dictionary-encode
repeated strings or bytes. With compression enabled, it uses delta encoding
for integer and time columns when a page has at least 128 non-null values
and the differences pack compactly. Other pages use plain encoding.
Brotli, LZO, deprecated framed LZ4 and encrypted files are unsupported.

## Expressions

### Column selection and row context

`pk.all()` selects every column, `pk.exclude(*names)` omits names, and
`pk.selectors.by_dtype(*dtypes)`, `numeric()`, `string()`, and `boolean()`
select columns by type. Expressions such as `frame.select(pk.selectors.numeric() + 1)`
expand in schema order. Exact column names remain available through `col()`.
Both `sort()` and `group_by()` accept computed keys.

Two selectors combine as sets with `-`, `&`, `|`, or `^`. Use `~` for
the complement and `.as_expr()` to apply ordinary expression operators to
the selected values. For example, `cs.numeric() - cs.by_dtype(pk.Float64)`
selects the non-float numeric columns. `exclude()` also accepts patterns
anchored with `^` and `$`. Piko's dtype names are strings, so use selector
difference with `by_dtype()` to exclude by type.

Whole-frame reductions can be combined with row expressions in `select()`,
`with_columns()`, and `filter()`. For example, `frame.filter(x.gt(x.mean()))`
keeps rows above the frame mean. Scalar arithmetic works in either operand
order, including `10 - x` and `100 / x`.

### Cleaning and conditional expressions

| Operation | Behavior |
| --- | --- |
| `expr.fill_null(value)`, `pk.coalesce(*exprs)` | Use a fallback, or take the first non-null value across compatible columns. Selectors inside `coalesce` expand in frame order. |
| `expr.fill_nan(value)`, `is_nan()`, `is_not_null()` | Replace NaNs, test for NaN, or test whether a cell has a value. |
| `pk.when(*predicates, **constraints).then(value).otherwise(fallback)` | Choose a value per row. Predicates and equality constraints are combined with AND. Repeat `when(...).then(...)` to use the first matching branch. The fallback defaults to null. Bare strings in branches and in `coalesce` refer to columns. Use `lit` for text. |
| `expr.cast(dtype, strict=True)` | Convert values, preserving nulls. With `strict=False` failed conversions yield null at the affected list element or struct field. Struct casts in this mode keep the target fields. |
| `expr.is_in(values, nulls_equal=False)` | Check membership in a compatible collection or Series. A column name or expression can supply a list per row. |
| `expr.is_between(lower, upper, closed="both")` | Check a range. String bounds refer to columns. Wrap literal text bounds with `lit()`. Other boundary modes are `left`, `right`, and `none`. |
| `expr.abs()`, `round(decimals=0)`, `clip(lower_bound=None, upper_bound=None)` | Compute absolute values, round, or bound numeric values. Negative decimal places round to tens, hundreds, and so on. An integer result outside its dtype range raises `OverflowError`. |

Piko also accepts `when(predicate=expr)` as a single predicate for
compatibility with earlier releases. Use a positional equality expression
when matching a column named `predicate`.

### Filling and replacing values

`fill_null(value=...)` takes a literal or expression. Use
`fill_null(strategy="forward", limit=None)` or `forward_fill(limit=None)`
to propagate the last non-null value. Use `strategy="backward"` or
`backward_fill()` to propagate the next value. The optional limit applies to
each consecutive run of nulls. Use `over(..., order_by=...)` to fill within
each group in a specified order.

Other strategies are `min`, `max`, `mean`, `zero`, and `one`. Piko supports
`mean` for integer and floating-point values, truncating integer means toward
zero. Zero and one support numeric, Boolean, and temporal columns. Zero also
fills strings with the empty string.

For timezone-aware Datetimes, zero and one represent the Unix epoch and
one microsecond after it in the first observed timestamp's timezone.

`replace(old, new)` accepts a mapping, scalar pair, or parallel sequences of
scalar values. A single replacement broadcasts to all keys. Matched values
cast to the source dtype and unmatched values keep their original values.
`replace_strict(old, new, default=..., return_dtype=...)` can change the dtype
and raises for unmatched non-null values unless a default is supplied. Include
a `None` key to replace nulls explicitly. Both methods expect distinct keys.

The same methods are available on Series. Expressions and Series also
support `drop_nulls()`, `drop_nans()`, and `fill_nan(value)`. Dropping
NaNs keeps nulls. The expression methods can be combined in aggregations
to collect the remaining values per group.

`Expr.filter(*predicates, **constraints)` filters the values of one
expression, including inside an aggregation. String predicates name Boolean
columns. Multiple predicates and keyword equality constraints combine with AND.

### Windows and ordered expressions

`expr.over(partition_by, *more, order_by=None, descending=False,
nulls_last=False, mapping_strategy="group_to_rows")` evaluates the expression
per partition. Set `order_by` to establish calculation order within each
partition. Selectors used as keys expand in frame order.

| Mapping | Result |
| --- | --- |
| `"group_to_rows"` | Return results in original row order. Scalars broadcast and row expressions must return the partition length. |
| `"join"` | Attach each partition's result to every original row in that partition. Scalars broadcast directly and row expressions become list values. |
| `"explode"` | Append results in first-seen partition order. An empty result contributes one null in `select()` and no values inside a grouped aggregation. |

With `"join"`, Piko preserves the scalar result dtype when the input is empty.

```python
x = pk.col("amount")
result = frame.with_columns(
    share=x / x.sum().over("account"),
    previous=x.shift().over("account", order_by="date"),
)
```

`diff(n=1, null_behavior="ignore")` subtracts the value `n` rows earlier.
UInt8, UInt16, UInt32 and UInt64 inputs produce Int16, Int32, Int64 and
Int64 differences respectively. UInt128 retains its width and a negative
result raises `OverflowError`. Negative offsets look ahead. With `null_behavior="drop"`, the result drops
the leading or trailing rows that have no partner. A null at either paired
position gives a null difference. In Piko, an offset that trims every row
returns an empty result.

`pct_change(n=1)` computes `(current - previous) / previous` at the same
positional offset. It preserves float widths and otherwise returns Float64.
Nulls at either position produce nulls. Division by zero yields infinity or NaN. Use a fill strategy before
computing changes when missing observations should carry the last value.
Both operations are also available on Series.

`shift(n=1, fill_value=None)` supports positive and negative offsets.
Compatible input and fill types promote to a shared type, so an integer
column can retain a fractional fill value. Piko applies this rule to
compatible list element types as well.
`cum_sum(reverse=False)` skips nulls while preserving their positions.
For Float16 and Float32, Piko keeps a Float64 running total and rounds
each output to the column's width.
`rank(method="average", descending=False)` supports average, dense, min,
max, and ordinal ranks. `sort_by(by, *more, descending=False, nulls_last=False)`
reorders expression values by keys. `expr.filter(predicate)` filters the
input of a reduction, including within grouped aggregation.

`rolling_mean()`, `rolling_sum()`, `rolling_min()`, `rolling_max()`, and
`rolling_std()` use a fixed, unweighted row window. Each method accepts
`window_size`, `min_samples=None`, and `center=False`. Nulls do not count
toward the minimum, which defaults to the full window size. A centered
even-sized window includes one extra preceding row.

Floating-point rolling sums and means use compensated summation within each
window. As in Polars, rounding can differ from ordinary sums and means.
Rolling means and standard deviations return Float32 for Float32 inputs
and Float64 otherwise, including for Float16. Piko uses this result type
in lazy schemas and partitioned windows too. Polars 2.2.0 can report
Float16 during planning even though the rolling calculation returns Float64.

The rolling methods accept numeric and Boolean values. Rolling min and max
also accept temporal values and propagate NaN. Rolling standard deviation
uses `ddof=1` by default and returns null when the number of observations is
at most `ddof`. A numeric window sum is zero for an empty window when
`min_samples=0`. An untyped Null input yields nulls. Integer sums use the same widening rules as
`sum()` and raise on overflow. These methods are also available on Series.

### String, temporal, and list expressions

| Namespace | Supported operations |
| --- | --- |
| `expr.str` | `to_lowercase`, `to_uppercase`, `strip_chars`, `len_chars`, `starts_with`, `ends_with`, `contains`, `replace_all`, `split`, `to_date`, `to_datetime`. Matching and replacement use Python regular expressions or literal text with `literal=True`. |
| `expr.dt` | `year`, `month`, `day`, `weekday` (Monday is 1), `hour`, `minute`, `second`, `date`, and `truncate(every)`. Time components require a Datetime. |
| `expr.list` | `len`, `contains`, `get`, `first`, `last`, `slice`, `head`, `tail`, `concat`, `sum`, `min`, `max`, `eval`, and `filter`. |

String character counts and list lengths use UInt32. The year uses Int32,
and month, day, weekday, hour, minute, and second use Int8.

Date parsing accepts ISO input or an explicit Python format string.
The ISO parser accepts calendar and week dates, including `2024-W09-4`,
and basic or extended timestamps such as `20240229T120000` and
`2024-02-29T12:00:00`. Times support fractional seconds to microsecond
precision, `Z`, and signed UTC offsets in whole seconds. Offset hours range
from 0 to 23, and minutes and seconds from 0 to 59.
Plain numeric strings are not Unix timestamps. An eight-digit
`YYYYMMDD` string is accepted as an ISO date. To convert an epoch number,
cast a numeric column to the temporal dtype. Date uses days since
1970-01-01. Datetime uses microseconds since the Unix epoch, and Duration
uses elapsed microseconds. Cast those types to Int64 to get the corresponding
integer units. A timezone-aware Datetime is measured from the UTC epoch.
List min and max skip nulls and prefer observed numbers over NaNs. Nested
list and struct elements use the same ordering as dataframe sorting.
`strict=False` returns null for invalid text. Subtracting two dates or
datetimes produces a Duration. For aware datetimes, subtraction measures elapsed
time and extrema compare instants, including during a repeated local hour.
Adding or subtracting a Duration advances or rewinds the instant by that
duration and preserves the datetime's time zone across daylight-saving changes.
Applying a Duration to a Date floors the signed
offset to whole days. Piko uses Python's temporal precision.

`dt.truncate(every)` rounds down to the beginning of a bucket and preserves
the Date or Datetime dtype. For example, `"1d"` starts at midnight, `"1w"`
starts on Monday, and `"1mo"` starts on the first day of the month.
Intervals accept duration strings or `timedelta`. Datetimes can be naive
or use a fixed UTC offset.

Inside `expr.list.eval(expression)` and `expr.list.filter(predicate)`,
`pk.element()` references the current list element, and a named column
reference reads one scalar value from the containing row. For example,
`pk.col("items").list.filter(
pk.element().struct.field("quantity").ge(pk.col("minimum")))`
uses the corresponding minimum for each row. Filtering retains only
elements whose predicate is true. A null list stays null.

Expressions that operate on each element preserve empty lists. A scalar
result derived from an outer column or a reduction such as `sum()`
can produce one item even for an empty list. Nested list expressions can
also read the containing frame's columns.
Inside `list.eval()`, `element().get(i)` produces one item per list.
With `null_on_oob=True`, a missing position produces a one-item list
containing null.

`list.get(index, null_on_oob=False)` takes an integer or integer expression.
Negative positions count from the end. A null index produces null. Use
`null_on_oob=True` to return null for indices outside the list. Offsets and
lengths in `slice()`, `head()`, and `tail()` can read per-row values. For
`contains()`, strings are literal search values. Supply an expression to
search for values from a column.

`pk.concat_list(*exprs)` combines columns, selectors, and literals as lists.
Selectors expand in frame order. The result promotes compatible element
types, treats each scalar as one element, and propagates null lists. Use
`expr.list.concat(other)` to append values to an existing list column.

### Positional expressions

`expr.gather(indices, *, null_on_oob=False)` takes positions as a column,
preserving order and duplicates. Indices may be integers, integer
sequences, an integer Series, or an integer expression. Negative indices
count from the end. Null indices produce null values. Out-of-bounds
positions raise an error unless `null_on_oob=True`.

`expr.get(index, *, null_on_oob=False)` takes one position as a scalar.
Use a single integer or a scalar expression such as `pk.col("index").first()`.
`expr.gather_every(n, offset=0)` returns every nth value starting at
`offset`. In a grouped aggregation, positions are relative to each group.
Piko retains the source dtype inside the lists produced by an empty
grouped gather, where Polars can infer `List(Null)`.

`expr.sort(descending=False, nulls_last=False)` sorts values.
`expr.arg_sort(descending=False, nulls_last=False)` returns the positions
that would sort them as UInt32. To rank a subset, use `expr.top_k(k=5)` or
`expr.bottom_k(k=5)`. `top_k_by(by, k=5, reverse=False)` and
`bottom_k_by(by, k=5, reverse=False)` select the expression's values by
separate sort keys. In expressions, `k` can be a non-negative integer
or a scalar integer expression evaluated per group. Piko sorts the result
and keeps ties in input order. Polars need not return Series or expression
results in sorted order. Piko treats a selector as a list of sort keys and
accepts one direction flag per expanded key.

### Value frequencies

`is_duplicated()`, `is_unique()`, `is_first_distinct()`, and
`is_last_distinct()` give Boolean masks on expressions and Series.
`value_counts(sort=False, name=None, normalize=False)` returns one Struct
per distinct value in an expression, or a two-column frame on Series.
Null is a distinct value. Piko counts with UInt32, preserves first-seen
order by default, and uses that order for ties in descending count order.
With `normalize=True`, the result shows shares instead of counts.

### Additional reductions

`Expr.len()` counts values including nulls. `null_count()`, `has_nulls()`,
and `is_empty()` inspect the reduction input. `arg_min()` and `arg_max()`
return a position within that input, so positions are group-relative in
`agg()`. `min_by(key)` and `max_by(key)` return the value at the chosen key.
`nan_min()` and `nan_max()` propagate NaNs. `product()`, `bitwise_and()`,
`bitwise_or()`, and `bitwise_xor()` reduce compatible values.
`implode()` collects values into a list, including Struct and List values. Piko implements
`approx_n_unique()` with an exact distinct count for small tables. Counts,
indices, and integer ranks use UInt32.


### `col(name, *more_names) → Expr`

Refer to one or more columns by name, also accepting a list or tuple of names.
Multiple names select in the requested order. `col("*")` selects all columns
in frame order. Use `frame.select("*")` or `frame["*"]` to access a column
literally named `*`. Other name patterns are literal.

### `lit(value, dtype=None) → Expr`

Create an expression from a scalar, list, struct, or Series. A Series supplies
a vector of values. Supply `dtype`
to cast the value or to type a null or empty list. In `with_columns()`, the
value broadcasts to every row. The default column name is `literal`.
An integer literal uses Int32 when it fits, then Int64, UInt64, Int128,
or UInt128. In arithmetic with a column, an untyped scalar can adopt the
column width. Pass an explicit dtype to control promotion.

### Arithmetic and comparisons

These operations build expressions from an `Expr` and another expression or a
compatible scalar.

| Operation | Operand types and result |
| --- | --- |
| `+`, `-`, `*` | Accept numeric or Null operands. Two Null operands produce Null. Numeric columns use their common dtype. Adding two strings concatenates them. |
| `/` | Divides using the common floating-point width or Float64 for integer inputs. Division by zero follows IEEE floating-point rules. |
| `//`, `%` | Floor the quotient or return the corresponding remainder. Integer divisors of zero produce null. Float operands use the IEEE quotient. |
| `eq(other)`, `ne(other)` | Compare for equality or inequality and propagate nulls. |
| `eq_missing(other)`, `ne_missing(other)` | Compare for equality or inequality with two nulls treated as equal. Both return Boolean for every pair of values. |
| `lt(other)`, `le(other)`, `gt(other)`, `ge(other)` | Compare order and produce Boolean. |

Mixing signed and unsigned integer columns selects a signed type wide
enough for both, up to Int128. UInt128 values above the Int128 limit
become null when an arithmetic or comparison expression converts them to
Int128. In arithmetic expressions, a UInt64 column and an untyped negative
integer that fits Int64 use Int64, so values above its limit become null.
Use `pk.lit(-1, dtype=pk.Int64)` to promote the pair to Int128 instead.
A shift with a negative fill also allows nulls on conversion, while
`fill_null` raises if the original values do not fit.

Mixing floats and integers uses
at least Float16 for 8-bit integers, Float32 for 16-bit integers and
Float64 for larger integers. Mixed numeric comparisons use the common
float precision, so large integers can compare equal after rounding.
Float `//` and `%` round the quotient before flooring it. Remainder also
rounds the product before subtraction. For a scalar divisor, Piko multiplies
by its rounded reciprocal even on a single row, where Polars can divide
directly. The two methods can yield different floors near an integer.

Adding two Booleans yields UInt32. Numeric list
columns pair equal-length lists element by element. An entire null list produces null.

Scalar comparisons accept matching operand types, mixed numeric
operands, or a Null operand. NaNs compare equal to each other and greater
than every other number. Equality and inequality also accept matching list
types, comparing elements in order with equal null elements and equal NaNs.
Arithmetic propagates nulls. On CPython, the operators `==`, `!=`, `<`, `<=`, `>`, and
`>=` also build expressions. Use a named method such as `pk.col("score").ge(80)`
for queries that run in Monty. Integer results outside the output dtype range raise
`OverflowError`.

### Boolean operations

Use Boolean or Null expressions with these operators. Binary operators also
accept `True`, `False`, and `None` on the right. Parenthesize each predicate when
combining it with other operators.

- `left & right` returns false if either operand is false, and null if either is
  null and neither is false.
- `left | right` returns true if either operand is true, and null if either is
  null and neither is true.
- `~expr` negates a Boolean result and preserves nulls.

### `Expr.alias(name) → Expr`

Set the output name used by `select()` or `with_columns()`. Without an alias,
expressions inherit their output name from the leftmost operand. For example,
`pk.lit(2) - pk.col("score")` has the default name `literal`.
`GroupBy.agg()` uses its keyword names for output names.

### `Expr.is_null() → Expr`

Return a Boolean expression that evaluates to true for null values and false
for all other values.

### `Expr.all(*, ignore_nulls=True) → Expr` and `Expr.any(*, ignore_nulls=True) → Expr`

Return a Boolean indicating whether all values are true or whether at least
one value is true, in a group or the entire frame. Numeric operands treat zero
as false and other numbers as true.

By default, nulls are ignored. When no values remain, `all()` returns true
and `any()` returns false. With `ignore_nulls=False`, a false value still
decides `all()` and a true value still decides `any()`. If nulls are present
and there is no decisive value, the result is null.

### `Expr.sum() → Expr`, `Expr.mean() → Expr`, and `Expr.count() → Expr`

Build a reduction for `group_by(...).agg(...)` or `select()`. Reductions skip
null values. `sum()` returns zero for empty and all-null inputs. It widens
8- and 16-bit integers to Int64, sums Boolean values into UInt32, uses Int64
for Null, and otherwise retains the input width. `mean()` preserves floating-point
widths, uses Float64 for integers and Booleans, and yields null when there
are no non-null values. `count()` counts non-null values and returns UInt32.
Piko sums integer values exactly before dividing for the mean. Large integers
that nearly cancel can therefore give a different result from Polars.

### `Expr.min() → Expr` and `Expr.max() → Expr`

Return the smallest or largest value in a group or the entire frame,
preserving the expression's type. Nulls are skipped. Empty and all-null
inputs return null. Float NaNs are skipped when other numbers are present,
and NaN is returned when every non-null value is NaN.

Lists compare element by element, with null elements before other values
and NaN elements after numbers.

### `Expr.median() → Expr` and `Expr.quantile(quantile, interpolation="nearest") → Expr`

Compute the median or quantile of numeric or Boolean values. Floating-point
inputs retain their width. Integer and Boolean inputs produce Float64. Nulls are skipped and empty or all-null inputs return null.
An expression with type Null retains that type. NaNs sort after numeric
values and can be part of the result. The median uses linear interpolation
at 0.5.
Integer midpoints are calculated before conversion to Float64. For example,
the median of the minimum and maximum Int64 values is `-0.5`.
Piko interpolates between finite endpoints even when their sum or difference
exceeds the Float64 range. In those cases Polars can return infinity.

Quantile fractions range from 0 to 1. Accepts a number, `None` for a null
result, or an expression that produces one number or null per group or frame.
In `select()`, a list or tuple of fractions produces a list of results in
fraction order. Grouped aggregations and non-empty `over()` partitions
require a scalar fraction. Supported interpolation methods are `nearest`, `higher`,
`lower`, `midpoint`, `linear`, and `equiprobable`.

### `Expr.std(ddof=1) → Expr` and `Expr.var(ddof=1) → Expr`

Compute the standard deviation or variance of numeric or Boolean values in a
group or the entire frame. Both use a divisor of `N - ddof`, where `N` counts
non-null values. Use `ddof=1` for the sample calculation or `ddof=0` for the
population calculation. The accepted integer range is 0 through 255.

Floating-point and Null inputs retain their type. Other inputs produce Float64.
If `N <= ddof`, the result is null. Otherwise, a NaN or infinite input
produces NaN.
Piko subtracts the first integer observation before converting differences to
Float64. This preserves small spreads that Polars can round to zero for
large integer inputs.

### `Expr.first(*, ignore_nulls=False) → Expr` and `Expr.last(*, ignore_nulls=False) → Expr`

Return the first or last value in input order within a group or the entire
frame, preserving the expression's type. By default a null at the selected
end is returned. Set `ignore_nulls=True` to choose the first or last non-null
value. An empty column or a column with no eligible value returns null.

### `Expr.n_unique() → Expr`

Count distinct values in a group or the entire frame. Null counts as one
distinct value, NaNs compare equal to one another, and positive and negative
zero compare equal. Lists are compared element by element using the same
rules. An empty column returns zero. The result has type UInt32.

### `len() → Expr`

Count all rows in a group or the entire frame, including rows with nulls. The
result has type UInt32.

## Series

`Series(name=None, values=None, dtype=None, *, strict=True)` creates a
typed column. Use `Series([1, 2])` when you only need values. Piko uses
the same type inference as `DataFrame`. An explicit dtype casts values,
and `strict=False` with an explicit dtype replaces failed casts with null.

Use an integer index or `item(index)` for a single Python value. A slice
or index sequence returns a Series. `gather(indices, null_on_oob=False)`
keeps the supplied positions in order and supports null indices and
integer expressions. `gather_every(n, offset=0)` takes positions at a
regular step. `to_list()` returns independent Python values,
including copies of list cells. Use `series.len()` on CPython or Monty.
CPython also supports `len(series)`. Direct iteration is available on
CPython and on Monty builds with support for user-defined iterators.

Series also supports `sort()`, `arg_sort()`, `top_k()`, and `bottom_k()`
with the same value and null ordering as the corresponding expressions.

`equals(other, check_dtypes=False, check_names=False, null_equal=True)`
compares Series values in order. Enable either check to require the same
dtype or name. Struct fields compare by name, and nested nulls compare
equal. Piko compares numeric values exactly across dtypes. A temporal value
requires a compatible temporal value on the other side.

A Series can be cast, renamed with `alias()` or `rename()`, or converted
with `to_frame()`. Use a named Series in `select()` or `with_columns()`.
Its length must match the output height. Give an unnamed Series a name
before including it in a projection. `to_frame()` defaults to
`column_0` for an unnamed Series.

`sum()`, `mean()`, `min()`, `max()`, `median()`, `count()`, and
`null_count()` return scalar results. Arithmetic accepts either a scalar
or another Series. Two Series align by position and must have equal
lengths unless one has a single value to broadcast.

Comparison methods `eq()`, `ne()`, `lt()`, `le()`, `gt()`, and `ge()`
return a Boolean Series, preserving nulls. Use `eq_missing()` and `ne_missing()`
to treat two nulls as equal. CPython also supports comparison
operators such as `orders["amount"] > 0`. Use the named methods for ordered
comparisons in Monty. Use `is_null()` or `is_not_null()`
to test for null directly. Combine Boolean masks with `&`, `|`, and `~`.
`Series.filter(mask)` keeps the true positions and follows the same mask
rules as `DataFrame.filter()`.

## GroupBy

### `agg(*columns, **named_columns) → DataFrame`

Evaluate positional expressions, a list or tuple of expressions, or keyword
expressions. Column names can stand in for column expressions. A row
expression collects its values in input order, including nulls. A reduction
produces a scalar per group. Output names must be distinct from the grouping
keys.

The result contains the grouping keys followed by the aggregates. Groups
appear in first-seen order, with equal key tuples in the same group, including
tuples containing nulls. Grouping an empty frame returns an empty result with
the grouping and aggregation schema.

```python
import piko as pk

frame = pk.DataFrame({'team': ['b', 'a', 'b'], 'score': [2, None, 4]})
result = frame.group_by('team').agg(
    total=pk.col('score').sum(),
    average=pk.col('score').mean(),
)
assert result.to_dicts() == [
    {'team': 'b', 'total': 6, 'average': 3.0},
    {'team': 'a', 'total': 0, 'average': None},
]
```

### `mean() → DataFrame`

Return the mean of each non-key column per group using the same rules as
`Expr.mean()`.

### `median() → DataFrame` and `quantile(quantile, interpolation="nearest") → DataFrame`

Reduce each non-key column per group using the same rules as the corresponding
expression. Grouped quantiles take one fraction per group.

### `min() → DataFrame` and `max() → DataFrame`

Return each group's smallest or largest value for every non-key column.

### `first(*, ignore_nulls=False) → DataFrame` and `last(*, ignore_nulls=False) → DataFrame`

Return the first or last value of each non-key column in every group. With
`ignore_nulls=True`, each column skips its own nulls, so values can come
from different rows of the group.

### `n_unique() → DataFrame`

Count the distinct values of each non-key column independently within
each group, using the same rules as `Expr.n_unique()`.

### `len(name=None) → DataFrame`

Return the group keys and row counts. The count column is named `len` unless
you supply a name.

### `sum()`, `head(n=5)`, and `tail(n=5)`

Grouped `sum()` requires numeric, Boolean, or Null non-key columns. Grouped `head()`
and `tail()` keep up to `n` rows from each group in group order, with the grouping keys first.

---

NumPy is a trademark of NumFOCUS. SciPy is a trademark of Enthought, Inc.
Piko is an independent project.
