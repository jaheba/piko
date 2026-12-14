from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

from piko.np import _Like, ndarray
from piko.np.random import Generator
from piko.science.stats import contingency
from piko.science.stats.contingency import chi2_contingency

from piko import _DType

__all__ = [
    "DegenerateDataWarning",
    "bartlett",
    "beta",
    "binom",
    "binomtest",
    "bootstrap",
    "cauchy",
    "chi2",
    "chi2_contingency",
    "chisquare",
    "contingency",
    "describe",
    "ecdf",
    "energy_distance",
    "entropy",
    "expon",
    "f",
    "f_oneway",
    "false_discovery_control",
    "fisher_exact",
    "gamma",
    "gaussian_kde",
    "gmean",
    "gumbel_l",
    "gumbel_r",
    "gzscore",
    "halfnorm",
    "hmean",
    "iqr",
    "jarque_bera",
    "kendalltau",
    "kruskal",
    "ks_1samp",
    "ks_2samp",
    "kstat",
    "kstatvar",
    "kstest",
    "kurtosis",
    "kurtosistest",
    "laplace",
    "levene",
    "linregress",
    "logistic",
    "lognorm",
    "mannwhitneyu",
    "median_abs_deviation",
    "mode",
    "moment",
    "multivariate_normal",
    "norm",
    "normaltest",
    "pearsonr",
    "percentileofscore",
    "permutation_test",
    "pmean",
    "poisson",
    "power_divergence",
    "rankdata",
    "ranksums",
    "rayleigh",
    "sem",
    "skew",
    "skewtest",
    "spearmanr",
    "t",
    "tiecorrect",
    "tmax",
    "tmean",
    "tmin",
    "trim1",
    "trim_mean",
    "trimboth",
    "truncnorm",
    "tsem",
    "tstd",
    "ttest_1samp",
    "ttest_ind",
    "ttest_ind_from_stats",
    "ttest_rel",
    "tvar",
    "uniform",
    "variation",
    "wasserstein_distance",
    "wilcoxon",
    "zmap",
    "zscore",
]

type _Result = float | ndarray
type _Policy = Literal["propagate", "raise", "omit"]
type _Alternative = Literal["two-sided", "less", "greater"]

class _Interval(NamedTuple):
    low: _Result
    high: _Result

class _Pearson(NamedTuple):
    statistic: _Result
    pvalue: _Result
    def confidence_interval(
        self, confidence_level: float = ..., method: None = ...
    ) -> _Interval: ...

class _RegressionFields(NamedTuple):
    slope: _Result
    intercept: _Result
    rvalue: _Result
    pvalue: _Result
    stderr: _Result

class _Regression(_RegressionFields):
    intercept_stderr: _Result

class _Significance(NamedTuple):
    statistic: _Result
    pvalue: _Result
    @property
    def correlation(self) -> _Result: ...

def linregress(
    x: _Like,
    y: _Like,
    alternative: _Alternative = ...,
    *,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _Regression: ...
def median_abs_deviation(
    x: _Like,
    axis: int | None = ...,
    center: None = ...,
    scale: float | Literal["normal"] = ...,
    nan_policy: _Policy = ...,
    *,
    keepdims: bool = ...,
) -> _Result: ...
def pearsonr(
    x: _Like,
    y: _Like,
    *,
    alternative: _Alternative = ...,
    method: None = ...,
    axis: int | None = ...,
) -> _Pearson: ...
def rankdata(
    a: _Like,
    method: Literal["average", "dense", "min", "max", "ordinal"] = ...,
    *,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
) -> ndarray: ...
def sem(
    a: _Like,
    axis: int | None = ...,
    ddof: int = ...,
    nan_policy: _Policy = ...,
    *,
    keepdims: bool = ...,
) -> _Result: ...
def spearmanr(
    a: _Like,
    b: _Like | None = ...,
    axis: Literal[0, 1] | None = ...,
    nan_policy: _Policy = ...,
    alternative: _Alternative = ...,
) -> _Significance: ...
def zscore(
    a: _Like,
    axis: int | None = ...,
    ddof: int = ...,
    nan_policy: _Policy = ...,
) -> ndarray: ...
def iqr(
    x: _Like,
    axis: int | None = ...,
    rng: tuple[float, float] = ...,
    scale: float | Literal["normal"] = ...,
    nan_policy: _Policy = ...,
    interpolation: str = ...,
    keepdims: bool = ...,
) -> _Result: ...
def kurtosis(
    a: _Like,
    axis: int | None = ...,
    fisher: bool = ...,
    bias: bool = ...,
    nan_policy: _Policy = ...,
    *,
    keepdims: bool = ...,
) -> _Result: ...
def moment(
    a: _Like,
    order: int = ...,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    *,
    center: float | None = ...,
    keepdims: bool = ...,
) -> _Result: ...
def percentileofscore(
    a: _Like,
    score: _Like,
    kind: Literal["rank", "strict", "weak", "mean"] = ...,
    nan_policy: _Policy = ...,
) -> _Result: ...
def skew(
    a: _Like,
    axis: int | None = ...,
    bias: bool = ...,
    nan_policy: _Policy = ...,
    *,
    keepdims: bool = ...,
) -> _Result: ...
def trim_mean(
    a: _Like,
    proportiontocut: float,
    axis: int | None = ...,
    *,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _Result: ...
def variation(
    a: _Like,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    ddof: int = ...,
    *,
    keepdims: bool = ...,
) -> _Result: ...

class _TestFields(NamedTuple):
    statistic: _Result
    pvalue: _Result

class _Ttest(_TestFields):
    df: _Result
    def confidence_interval(
        self, confidence_level: float = ...
    ) -> _Interval: ...

def ttest_1samp(
    a: _Like,
    popmean: float,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    alternative: _Alternative = ...,
    *,
    keepdims: bool = ...,
) -> _Ttest: ...
def ttest_rel(
    a: _Like,
    b: _Like,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    alternative: _Alternative = ...,
    *,
    keepdims: bool = ...,
) -> _Ttest: ...
def ttest_ind(
    a: _Like,
    b: _Like,
    *,
    axis: int | None = ...,
    equal_var: bool = ...,
    nan_policy: _Policy = ...,
    alternative: _Alternative = ...,
    trim: float = ...,
    method: None = ...,
    keepdims: bool = ...,
) -> _Ttest: ...
def ttest_ind_from_stats(
    mean1: float,
    std1: float,
    nobs1: int,
    mean2: float,
    std2: float,
    nobs2: int,
    equal_var: bool = ...,
    alternative: _Alternative = ...,
) -> _TestFields: ...

class _Distribution:
    def cdf(self, x: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def sf(self, x: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def logcdf(self, x: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def logsf(self, x: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def ppf(self, q: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def isf(self, q: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def interval(
        self, confidence: float, *args: _Like, **kwds: _Like
    ) -> tuple[_Result, _Result]: ...
    def support(
        self, *args: _Like, **kwds: _Like
    ) -> tuple[_Result, _Result]: ...
    def mean(self, *args: _Like, **kwds: _Like) -> _Result: ...
    def median(self, *args: _Like, **kwds: _Like) -> _Result: ...
    def var(self, *args: _Like, **kwds: _Like) -> _Result: ...
    def std(self, *args: _Like, **kwds: _Like) -> _Result: ...
    def stats(
        self, *args: _Like, moments: str = ..., **kwds: _Like
    ) -> _Result | tuple[_Result, ...]: ...

class _Continuous(_Distribution):
    def rvs(
        self,
        *args: _Like,
        size: _Size = ...,
        random_state: _Seed = ...,
        **kwds: _Like,
    ) -> _Result: ...
    def entropy(self, *args: _Like, **kwds: _Like) -> _Result: ...
    def pdf(self, x: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def logpdf(self, x: _Like, *args: _Like, **kwds: _Like) -> _Result: ...

class _Discrete(_Distribution):
    def rvs(
        self,
        *args: _Like,
        size: _Size = ...,
        random_state: _Seed = ...,
        **kwds: _Like,
    ) -> int | ndarray: ...
    def pmf(self, k: _Like, *args: _Like, **kwds: _Like) -> _Result: ...
    def logpmf(self, k: _Like, *args: _Like, **kwds: _Like) -> _Result: ...

class _Binom(_Discrete):
    def __call__(self, n: _Like, p: _Like, loc: _Like = ...) -> _Discrete: ...

class _Poisson(_Discrete):
    def __call__(self, mu: _Like, loc: _Like = ...) -> _Discrete: ...

binom: _Binom
poisson: _Poisson

class _Normal(_Continuous):
    def __call__(
        self, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

class _Student(_Continuous):
    def __call__(
        self, df: _Like, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

class _Gamma(_Continuous):
    def __call__(
        self, a: _Like, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

class _ChiSquare(_Continuous):
    def __call__(
        self, df: _Like, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

class _Exponential(_Continuous):
    def __call__(
        self, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

gamma: _Gamma
chi2: _ChiSquare
expon: _Exponential

class _Beta(_Continuous):
    def __call__(
        self, a: _Like, b: _Like, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

class _F(_Continuous):
    def __call__(
        self, dfn: _Like, dfd: _Like, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

beta: _Beta
f: _F
norm: _Normal
t: _Student

class _Binomial:
    k: int
    n: int
    alternative: str
    statistic: float
    pvalue: float
    def proportion_ci(
        self,
        confidence_level: float = ...,
        method: Literal["exact", "wilson", "wilsoncc"] = ...,
    ) -> _Interval: ...

def binomtest(
    k: int, n: int, p: float = ..., alternative: _Alternative = ...
) -> _Binomial: ...
def chisquare(
    f_obs: _Like,
    f_exp: _Like | None = ...,
    ddof: int = ...,
    axis: int | None = ...,
    *,
    sum_check: bool = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _TestFields: ...
def power_divergence(
    f_obs: _Like,
    f_exp: _Like | None = ...,
    ddof: int = ...,
    axis: int | None = ...,
    lambda_: float | str | None = ...,
    *,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _TestFields: ...
def gzscore(
    a: _Like,
    *,
    axis: int | None = ...,
    ddof: int = ...,
    nan_policy: _Policy = ...,
) -> ndarray: ...
def zmap(
    scores: _Like,
    compare: _Like,
    axis: int | None = ...,
    ddof: int = ...,
    nan_policy: _Policy = ...,
) -> ndarray: ...
def gmean(
    a: _Like,
    axis: int | None = ...,
    dtype: _DType | None = ...,
    weights: _Like = ...,
    *,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _Result: ...
def hmean(
    a: _Like,
    axis: int | None = ...,
    dtype: _DType | None = ...,
    *,
    weights: _Like = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _Result: ...
def pmean(
    a: _Like,
    p: float,
    *,
    axis: int | None = ...,
    dtype: _DType | None = ...,
    weights: _Like = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _Result: ...
def entropy(
    pk: _Like,
    qk: _Like = ...,
    base: float | None = ...,
    axis: int | None = ...,
    *,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _Result: ...
def tiecorrect(rankvals: _Like) -> float: ...
def ranksums(
    x: _Like,
    y: _Like,
    alternative: _Alternative = ...,
    *,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _TestFields: ...
def mannwhitneyu(
    x: _Like,
    y: _Like,
    use_continuity: bool = ...,
    alternative: _Alternative = ...,
    axis: int | None = ...,
    method: Literal["auto", "exact", "asymptotic"] = ...,
    *,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _TestFields: ...
def kruskal(
    *samples: _Like,
    nan_policy: _Policy = ...,
    axis: int | None = ...,
    keepdims: bool = ...,
) -> _TestFields: ...
def f_oneway(
    *samples: _Like,
    axis: int | None = ...,
    equal_var: bool = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _TestFields: ...
def bartlett(
    *samples: _Like,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _TestFields: ...
def levene(
    *samples: _Like,
    center: Literal["median", "mean", "trimmed"] = ...,
    proportiontocut: float = ...,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _TestFields: ...

class _Describe(NamedTuple):
    nobs: int | ndarray
    minmax: tuple[_Result, _Result]
    mean: _Result
    variance: _Result
    skewness: _Result
    kurtosis: _Result

class _Mode(NamedTuple):
    mode: _Result
    count: _Result  # type: ignore[assignment]  # The field shadows tuple.count.

type _Limits = tuple[float | None, float | None] | None
type _Axes = int | tuple[int, ...] | None

def describe(
    a: _Like,
    axis: int | None = 0,
    ddof: int = 1,
    bias: bool = True,
    nan_policy: _Policy = "propagate",
) -> _Describe: ...
def mode(
    a: _Like,
    axis: _Axes = 0,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Mode: ...
def kstat(
    data: _Like,
    n: int = 2,
    *,
    axis: _Axes = None,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Result: ...
def kstatvar(
    data: _Like,
    n: int = 2,
    *,
    axis: _Axes = None,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Result: ...
def trim1(
    a: _Like, proportiontocut: float, tail: str = "right", axis: int | None = 0
) -> ndarray: ...
def trimboth(
    a: _Like, proportiontocut: float, axis: int | None = 0
) -> ndarray: ...
def tmin(
    a: _Like,
    lowerlimit: float | None = None,
    axis: _Axes = 0,
    inclusive: bool = True,
    nan_policy: _Policy = "propagate",
    *,
    keepdims: bool = False,
) -> _Result: ...
def tmax(
    a: _Like,
    upperlimit: float | None = None,
    axis: _Axes = 0,
    inclusive: bool = True,
    nan_policy: _Policy = "propagate",
    *,
    keepdims: bool = False,
) -> _Result: ...
def tmean(
    a: _Like,
    limits: _Limits = None,
    inclusive: tuple[bool, bool] = ...,
    axis: _Axes = None,
    *,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Result: ...
def tsem(
    a: _Like,
    limits: _Limits = None,
    inclusive: tuple[bool, bool] = ...,
    axis: _Axes = 0,
    ddof: int = 1,
    *,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Result: ...
def tstd(
    a: _Like,
    limits: _Limits = None,
    inclusive: tuple[bool, bool] = ...,
    axis: _Axes = 0,
    ddof: int = 1,
    *,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Result: ...
def tvar(
    a: _Like,
    limits: _Limits = None,
    inclusive: tuple[bool, bool] = ...,
    axis: _Axes = 0,
    ddof: int = 1,
    *,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Result: ...

class _Normality(NamedTuple):
    statistic: _Result
    pvalue: _Result

def skewtest(
    a: _Like,
    axis: _Axes = 0,
    nan_policy: _Policy = "propagate",
    alternative: _Alternative = "two-sided",
    *,
    keepdims: bool = False,
) -> _Normality: ...
def kurtosistest(
    a: _Like,
    axis: _Axes = 0,
    nan_policy: _Policy = "propagate",
    alternative: _Alternative = "two-sided",
    *,
    keepdims: bool = False,
) -> _Normality: ...
def normaltest(
    a: _Like,
    axis: _Axes = 0,
    nan_policy: _Policy = "propagate",
    *,
    keepdims: bool = False,
) -> _Normality: ...
def jarque_bera(
    x: _Like,
    *,
    axis: _Axes = None,
    nan_policy: _Policy = "propagate",
    keepdims: bool = False,
) -> _Normality: ...

class _Wilcoxon(_TestFields):
    zstatistic: _Result

def kendalltau(
    x: _Like,
    y: _Like,
    *,
    nan_policy: _Policy = ...,
    method: Literal["auto", "exact", "asymptotic"] = ...,
    variant: Literal["b", "c"] = ...,
    alternative: _Alternative = ...,
    axis: int | None = ...,
    keepdims: bool = ...,
) -> _Significance: ...
def wilcoxon(
    x: _Like,
    y: _Like | None = ...,
    zero_method: Literal["wilcox", "pratt", "zsplit"] = ...,
    correction: bool = ...,
    alternative: _Alternative = ...,
    method: Literal["auto", "exact", "asymptotic", "approx"] = ...,
    *,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _Wilcoxon: ...
def fisher_exact(
    table: _Like, alternative: _Alternative | None = ..., *, method: None = ...
) -> _TestFields: ...

class _EmpiricalBounds(NamedTuple):
    low: _EDF
    high: _EDF

class _EDF:
    quantiles: ndarray
    probabilities: ndarray
    def evaluate(self, x: _Like) -> ndarray: ...
    def confidence_interval(
        self,
        confidence_level: float = ...,
        *,
        method: Literal["linear", "log-log"] = ...,
    ) -> _EmpiricalBounds: ...

class _ECDFResult(NamedTuple):
    cdf: _EDF
    sf: _EDF

def ecdf(sample: _Like) -> _ECDFResult: ...
def wasserstein_distance(
    u_values: _Like,
    v_values: _Like,
    u_weights: _Like | None = ...,
    v_weights: _Like | None = ...,
) -> float: ...
def energy_distance(
    u_values: _Like,
    v_values: _Like,
    u_weights: _Like | None = ...,
    v_weights: _Like | None = ...,
) -> float: ...
def false_discovery_control(
    ps: _Like, *, axis: int | None = ..., method: Literal["bh", "by"] = ...
) -> ndarray: ...

class _KS(_TestFields):
    statistic_location: _Result
    statistic_sign: _Result

type _KSMethod = Literal["auto", "exact", "asymp", "approx"]

def ks_1samp(
    x: _Like,
    cdf: Callable[..., _Like],
    args: tuple = ...,
    alternative: _Alternative = ...,
    method: _KSMethod = ...,
    *,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _KS: ...
def ks_2samp(
    data1: _Like,
    data2: _Like,
    alternative: _Alternative = ...,
    method: Literal["auto", "exact", "asymp"] = ...,
    *,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _KS: ...
def kstest(
    rvs: _Like,
    cdf: _Like | str | Callable[..., _Like],
    args: tuple = ...,
    N: int = ...,
    alternative: _Alternative = ...,
    method: _KSMethod = ...,
    *,
    axis: int | None = ...,
    nan_policy: _Policy = ...,
    keepdims: bool = ...,
) -> _KS: ...

type _Seed = int | Generator | None
type _Size = int | tuple[int, ...] | None

class _FrozenNormal:
    mean: ndarray
    cov: ndarray
    dim: int
    allow_singular: bool
    maxpts: int
    abseps: float
    releps: float
    def cdf(
        self, x: _Like, *, lower_limit: _Like = ..., rng: _Seed = ...
    ) -> _Result: ...
    def logcdf(
        self, x: _Like, *, lower_limit: _Like = ..., rng: _Seed = ...
    ) -> complex | ndarray: ...
    def pdf(self, x: _Like) -> _Result: ...
    def logpdf(self, x: _Like) -> _Result: ...
    def entropy(self) -> float: ...
    def marginal(self, dimensions: _Like) -> _FrozenNormal: ...
    def rvs(self, size: _Size = ..., random_state: _Seed = ...) -> _Result: ...

class _MultivariateNormal:
    def __call__(
        self,
        mean: _Like = ...,
        cov: _Like = ...,
        allow_singular: bool = ...,
        seed: _Seed = ...,
        *,
        maxpts: int | None = ...,
        abseps: float = ...,
        releps: float = ...,
    ) -> _FrozenNormal: ...
    def cdf(
        self,
        x: _Like,
        mean: _Like = ...,
        cov: _Like = ...,
        allow_singular: bool = ...,
        maxpts: int | None = ...,
        abseps: float = ...,
        releps: float = ...,
        *,
        lower_limit: _Like = ...,
        rng: _Seed = ...,
    ) -> _Result: ...
    def logcdf(
        self,
        x: _Like,
        mean: _Like = ...,
        cov: _Like = ...,
        allow_singular: bool = ...,
        maxpts: int | None = ...,
        abseps: float = ...,
        releps: float = ...,
        *,
        lower_limit: _Like = ...,
        rng: _Seed = ...,
    ) -> complex | ndarray: ...
    def pdf(
        self,
        x: _Like,
        mean: _Like = ...,
        cov: _Like = ...,
        allow_singular: bool = ...,
    ) -> _Result: ...
    def logpdf(
        self,
        x: _Like,
        mean: _Like = ...,
        cov: _Like = ...,
        allow_singular: bool = ...,
    ) -> _Result: ...
    def entropy(self, mean: _Like = ..., cov: _Like = ...) -> float: ...
    def marginal(
        self,
        dimensions: _Like,
        mean: _Like = ...,
        cov: _Like = ...,
        allow_singular: bool = ...,
    ) -> _FrozenNormal: ...
    def rvs(
        self,
        mean: _Like = ...,
        cov: _Like = ...,
        size: _Size = ...,
        random_state: _Seed = ...,
    ) -> _Result: ...
    def fit(
        self, x: _Like, fix_mean: _Like = ..., fix_cov: _Like = ...
    ) -> tuple[ndarray, ndarray]: ...

multivariate_normal: _MultivariateNormal
type _Bandwidth = (
    float
    | Literal["scott", "silverman"]
    | Callable[[gaussian_kde], float]
    | None
)

class gaussian_kde:
    d: int
    n: int
    neff: float
    factor: float
    log_det: float
    weights: ndarray
    dataset: ndarray
    covariance: ndarray
    cho_cov: ndarray
    def __init__(
        self, dataset: _Like, bw_method: _Bandwidth = ..., weights: _Like = ...
    ) -> None: ...
    def scotts_factor(self) -> float: ...
    def silverman_factor(self) -> float: ...
    def covariance_factor(self) -> float: ...
    def set_bandwidth(self, bw_method: _Bandwidth = ...) -> None: ...
    @property
    def inv_cov(self) -> ndarray: ...
    def evaluate(self, points: _Like) -> ndarray: ...
    def __call__(self, points: _Like) -> ndarray: ...
    def pdf(self, x: _Like) -> ndarray: ...
    def logpdf(self, x: _Like) -> ndarray: ...
    def marginal(self, dimensions: _Like) -> gaussian_kde: ...
    def integrate_box(
        self,
        low_bounds: _Like,
        high_bounds: _Like,
        maxpts: int | None = ...,
        *,
        rng: _Seed = ...,
    ) -> float: ...
    def integrate_box_1d(self, low: float, high: float) -> float: ...
    def integrate_gaussian(self, mean: _Like, cov: _Like) -> float: ...
    def integrate_kde(self, other: gaussian_kde) -> float: ...
    def resample(
        self, size: int | None = ..., seed: _Seed = ...
    ) -> ndarray: ...

class _Location(_Continuous):
    def __call__(
        self, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

uniform: _Location
cauchy: _Location
laplace: _Location
logistic: _Location
gumbel_r: _Location
gumbel_l: _Location
rayleigh: _Location
halfnorm: _Location

class _LogNormal(_Continuous):
    def __call__(
        self, s: _Like, loc: _Like = ..., scale: _Like = ...
    ) -> _Continuous: ...

lognorm: _LogNormal
truncnorm: _Beta

class DegenerateDataWarning(RuntimeWarning): ...

class _BootstrapResult:
    confidence_interval: _Interval
    bootstrap_distribution: ndarray
    standard_error: _Result

class _PermutationResult:
    statistic: _Result
    pvalue: _Result
    null_distribution: ndarray

def bootstrap(
    data: Sequence[_Like],
    statistic: Callable[..., _Like],
    *,
    n_resamples: int = ...,
    batch: int | None = ...,
    vectorized: bool | None = ...,
    paired: bool = ...,
    axis: int = ...,
    confidence_level: float = ...,
    alternative: _Alternative = ...,
    method: str = ...,
    bootstrap_result: _BootstrapResult | None = ...,
    rng: _Seed = ...,
    random_state: _Seed = ...,
) -> _BootstrapResult: ...
def permutation_test(
    data: Sequence[_Like],
    statistic: Callable[..., _Like],
    *,
    permutation_type: str = ...,
    vectorized: bool | None = ...,
    n_resamples: float = ...,
    batch: int | None = ...,
    alternative: _Alternative = ...,
    axis: int = ...,
    rng: _Seed = ...,
    random_state: _Seed = ...,
) -> _PermutationResult: ...
