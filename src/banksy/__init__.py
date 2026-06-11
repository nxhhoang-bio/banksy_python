"""BANKSY: spatial clustering that unifies cell typing and tissue domain segmentation.

Reference: Singhal et al., Nature Genetics 56, 431-441 (2024).
https://doi.org/10.1038/s41588-024-01664-3
"""

from __future__ import annotations

from banksy.augment import create_banksy_adata
from banksy.spatial_graph import SpatialKNNGraph
from banksy.kernel import (
    gaussian_kernel_weights,
    compute_azimuths,
    build_adjacency_matrix,
)
from banksy.transform import compute_lambda_weights, standardize_and_scale
from banksy.reduction import pca_reduce, embed_2d
from banksy.community import leiden_partition
from banksy.helpers import make_combined_var, to_dense_array
from banksy.data import visium_breast_cancer
from banksy.preprocess import (
    filter_cells,
    normalize_counts,
    select_features,
    preprocess_adata,
)

__all__ = [
    "create_banksy_adata",
    "SpatialKNNGraph",
    "gaussian_kernel_weights",
    "compute_azimuths",
    "build_adjacency_matrix",
    "compute_lambda_weights",
    "standardize_and_scale",
    "pca_reduce",
    "embed_2d",
    "leiden_partition",
    "make_combined_var",
    "to_dense_array",
    "visium_breast_cancer",
    "filter_cells",
    "normalize_counts",
    "select_features",
    "preprocess_adata",
]
