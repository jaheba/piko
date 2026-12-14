"""Sparse arrays for Piko."""

from piko.science.sparse import csgraph, linalg
from piko.science.sparse._arrays import (
    coo_array,
    csc_array,
    csr_array,
    find,
    issparse,
    sparray,
)
from piko.science.sparse._blocks import (
    block_array,
    block_diag,
    hstack,
    kron,
    vstack,
)
from piko.science.sparse._diagonal import (
    dia_array,
    diags_array,
    eye_array,
)

__all__ = [
    "block_array",
    "block_diag",
    "coo_array",
    "csc_array",
    "csgraph",
    "csr_array",
    "dia_array",
    "diags_array",
    "eye_array",
    "find",
    "hstack",
    "issparse",
    "kron",
    "linalg",
    "sparray",
    "vstack",
]
