"""Agglomerative clustering and analysis of linkage trees."""

from piko.science.cluster._diagnostics import (
    cophenet,
    inconsistent,
    is_valid_im,
    maxdists,
    maxinconsts,
    maxRstat,
)
from piko.science.cluster._disjoint import (
    DisjointSet,
)
from piko.science.cluster._flat import (
    cut_tree,
    fcluster,
    fclusterdata,
    is_isomorphic,
    leaders,
)
from piko.science.cluster._linkage import (
    ClusterWarning,
    average,
    centroid,
    complete,
    linkage,
    median,
    single,
    ward,
    weighted,
)
from piko.science.cluster._ordering import (
    optimal_leaf_ordering,
)
from piko.science.cluster._tree import (
    ClusterNode,
    correspond,
    from_mlab_linkage,
    is_monotonic,
    is_valid_linkage,
    leaves_list,
    num_obs_linkage,
    to_mlab_linkage,
    to_tree,
)

__all__ = [
    "ClusterNode",
    "ClusterWarning",
    "DisjointSet",
    "average",
    "centroid",
    "complete",
    "cophenet",
    "correspond",
    "cut_tree",
    "fcluster",
    "fclusterdata",
    "from_mlab_linkage",
    "inconsistent",
    "is_isomorphic",
    "is_monotonic",
    "is_valid_im",
    "is_valid_linkage",
    "leaders",
    "leaves_list",
    "linkage",
    "maxRstat",
    "maxdists",
    "maxinconsts",
    "median",
    "num_obs_linkage",
    "optimal_leaf_ordering",
    "single",
    "to_mlab_linkage",
    "to_tree",
    "ward",
    "weighted",
]
