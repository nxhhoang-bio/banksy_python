"""BANKSY neighbour-augmented matrix construction.

Builds the augmented expression matrix ``[C | M | G_1 | ... | G_m]``
where:

* **C** is the cell's own (z-scored, scaled) expression,
* **M** is the neighbour-weighted mean expression,
* **G_k** is the k-th order azimuthal Gabor filter (AGF) magnitude.

The output is an :class:`anndata.AnnData` of shape
``(n_obs, (max_m + 2) * n_genes)``.
"""

from __future__ import annotations

import anndata
import numpy as np

from banksy.spatial_graph import SpatialKNNGraph
from banksy.kernel import (
    build_adjacency_matrix,
    compute_azimuths,
    gaussian_kernel_weights,
)
from banksy.transform import compute_lambda_weights, standardize_and_scale
from banksy.helpers import make_combined_var, to_dense_array

_DEFAULT_COORD_KEY = "spatial"


def create_banksy_adata(
    adata: anndata.AnnData,
    coord_key: str = _DEFAULT_COORD_KEY,
    *,
    k_geom: int = 15,
    max_m: int = 1,
    lambda_param: float = 0.2,
    nbr_weight_decay: str = "scaled_gaussian",
    preprocess: bool = False,
    qc: bool = True,
    qc_nmads: int = 5,
    qc_mt_prefix: str = "MT-",
    qc_mt_percent: float = 8.0,
    qc_min_cells_per_gene: int = 20,
    normalization: str = "log1p",
    normalization_target_sum: float | None = 1e4,
    feature_selection: str = "hvg",
    n_top_genes: int = 2000,
    hvg_flavor: str = "seurat",
) -> anndata.AnnData:
    """Build the BANKSY neighbour-augmented matrix and return as AnnData.

    If *preprocess* is ``True``, the input AnnData is first run through
    the QC → Normalization → Feature Selection pipeline (see
    :func:`banksy.preprocess.preprocess_adata`).

    Parameters
    ----------
    adata : anndata.AnnData
        Cell-by-gene AnnData.  ``adata.X`` and ``adata.obsm[coord_key]``
        are read but never mutated.
    coord_key : str
        Key in ``adata.obsm`` holding spatial coordinates.
    k_geom : int
        Base number of spatial neighbours.
    max_m : int
        Maximum azimuthal Gabor order (``0`` = neighbour mean only).
    lambda_param : float
        Neighbourhood contribution in ``[0, 1]``.
    nbr_weight_decay : str
        Only ``"scaled_gaussian"`` is supported.
    preprocess : bool
        If ``True``, run the preprocessing pipeline on *adata* before
        building the BANKSY matrix.  When ``False`` the caller must
        supply an already-normalised AnnData.
    qc : bool
        Apply quality-control filtering (only when *preprocess* is True).
    qc_nmads, qc_mt_prefix, qc_mt_percent, qc_min_cells_per_gene
        QC parameters forwarded to :func:`filter_cells`.
    normalization : str
        Normalization method: ``"log1p"``, ``"pearson_residuals"``, or
        ``"scran"``.
    normalization_target_sum : float | None
        Target sum for shifted-log normalization.
    feature_selection : str
        Feature selection method: ``"hvg"``, ``"deviance"``, or
        ``"none"``.
    n_top_genes : int
        Number of top genes to keep during feature selection.
    hvg_flavor : str
        Flavor for HVG selection.

    Returns
    -------
    anndata.AnnData
        Dense ``X`` of shape ``(n_obs, (max_m + 2) * n_genes)``.
    """
    _check_params(nbr_weight_decay, lambda_param, max_m)
    if coord_key not in adata.obsm:
        raise KeyError(f"coord key {coord_key!r} not found in adata.obsm")

    if preprocess:
        from banksy.preprocess import preprocess_adata

        adata = preprocess_adata(
            adata,
            qc=qc,
            qc_nmads=qc_nmads,
            qc_mt_prefix=qc_mt_prefix,
            qc_mt_percent=qc_mt_percent,
            qc_min_cells_per_gene=qc_min_cells_per_gene,
            normalization=normalization,
            normalization_target_sum=normalization_target_sum,
            feature_selection=feature_selection,
            n_top_genes=n_top_genes,
            hvg_flavor=hvg_flavor,
        )

    coords = np.asarray(adata.obsm[coord_key], dtype=np.float64)
    X = to_dense_array(adata.X)
    n_obs = adata.n_obs
    n_genes = X.shape[1]

    graph = SpatialKNNGraph(coords)
    n_nbr_blocks = max_m + 1
    weights = compute_lambda_weights(
        num_neighbour_blocks=n_nbr_blocks, lambda_param=lambda_param
    )

    result = np.empty((n_obs, (n_nbr_blocks + 1) * n_genes), dtype=np.float64)

    def _block(idx: int) -> np.ndarray:
        return result[:, idx * n_genes : (idx + 1) * n_genes]

    # --- Block 0: self expression ---
    standardize_and_scale(X, weights[0], _block(0))

    # --- Block 1: neighbour mean ---
    idx0, dist0, _ = graph.query(k_geom)
    W0 = build_adjacency_matrix(idx0, gaussian_kernel_weights(dist0), n_obs)
    nbr_mean = np.asarray(W0 @ X)
    del W0
    standardize_and_scale(nbr_mean, weights[1], _block(1))
    del nbr_mean

    # --- Blocks 2..(n_nbr_blocks): AGF of order m ---
    for m in range(1, max_m + 1):
        idx, dist, deltas = graph.query(k_geom * (m + 1))
        agf = _agf_magnitude(idx, dist, deltas, m, X, n_obs)
        standardize_and_scale(agf, weights[m + 1], _block(m + 1))
        del agf

    n_nbr = n_nbr_blocks
    return anndata.AnnData(result, obs=adata.obs, var=make_combined_var(adata, n_nbr))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _agf_magnitude(
    idx: np.ndarray,
    dist: np.ndarray,
    deltas: np.ndarray,
    m: int,
    X_dense: np.ndarray,
    n_obs: int,
) -> np.ndarray:
    """Vectorised (un-centred) azimuthal Gabor filter magnitude for order *m*."""
    g = gaussian_kernel_weights(dist)
    m_theta = m * compute_azimuths(deltas)

    A_re = build_adjacency_matrix(idx, g * np.cos(m_theta), n_obs)
    re = np.asarray(A_re @ X_dense)
    del A_re

    A_im = build_adjacency_matrix(idx, g * np.sin(m_theta), n_obs)
    im = np.asarray(A_im @ X_dense)
    del A_im

    np.square(re, out=re)
    np.square(im, out=im)
    re += im
    np.sqrt(re, out=re)
    return re


def _check_params(decay: str, lam: float, max_m: int) -> None:
    if decay != "scaled_gaussian":
        raise NotImplementedError(
            f"Only 'scaled_gaussian' is supported, got {decay!r}"
        )
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lambda_param must be in [0, 1]")
    if max_m < 0:
        raise ValueError("max_m must be non-negative")
