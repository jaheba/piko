"""Sample statistics, tests and probability distributions."""

from piko.science.stats import contingency
from piko.science.stats._bootstrap import (
    DegenerateDataWarning,
    bootstrap,
)
from piko.science.stats._correlation import linregress, pearsonr
from piko.science.stats._counts import binomtest, chisquare, power_divergence
from piko.science.stats._descriptive import (
    gzscore,
    iqr,
    kurtosis,
    median_abs_deviation,
    moment,
    percentileofscore,
    sem,
    skew,
    trim_mean,
    variation,
    zmap,
    zscore,
)
from piko.science.stats._distributions import (
    beta,
    binom,
    chi2,
    expon,
    f,
    gamma,
    norm,
    poisson,
    t,
)
from piko.science.stats._empirical import (
    ecdf,
    energy_distance,
    wasserstein_distance,
)
from piko.science.stats._fisher import (
    fisher_exact,
)
from piko.science.stats._kde import (
    gaussian_kde,
)
from piko.science.stats._kendall import (
    kendalltau,
)
from piko.science.stats._ks import (
    ks_1samp,
    ks_2samp,
    kstest,
)
from piko.science.stats._location import (
    cauchy,
    gumbel_l,
    gumbel_r,
    halfnorm,
    laplace,
    logistic,
    rayleigh,
    uniform,
)
from piko.science.stats._lognormal import (
    lognorm,
)
from piko.science.stats._multiple import (
    false_discovery_control,
)
from piko.science.stats._multivariate import (
    multivariate_normal,
)
from piko.science.stats._normality import (
    jarque_bera,
    kurtosistest,
    normaltest,
    skewtest,
)
from piko.science.stats._permutation import (
    permutation_test,
)
from piko.science.stats._rank import rankdata, spearmanr
from piko.science.stats._rank_tests import (
    kruskal,
    mannwhitneyu,
    ranksums,
    tiecorrect,
)
from piko.science.stats._summary import (
    describe,
    kstat,
    kstatvar,
    mode,
)
from piko.science.stats._trim import (
    tmax,
    tmean,
    tmin,
    trim1,
    trimboth,
    tsem,
    tstd,
    tvar,
)
from piko.science.stats._truncated import (
    truncnorm,
)
from piko.science.stats._ttests import (
    ttest_1samp,
    ttest_ind,
    ttest_ind_from_stats,
    ttest_rel,
)
from piko.science.stats._variance import bartlett, f_oneway, levene
from piko.science.stats._weighted import entropy, gmean, hmean, pmean
from piko.science.stats._wilcoxon import (
    wilcoxon,
)
from piko.science.stats.contingency import (
    chi2_contingency,
)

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
