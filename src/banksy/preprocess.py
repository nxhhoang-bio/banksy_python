"""Preprocessing pipeline for BANKSY: QC, normalization, feature selection.

Implements the 4 standard scRNA-seq preprocessing steps as **configurable
options** so users can control the pipeline before the BANKSY algorithm
runs.  Each step is a standalone function and can also be called through
the convenience wrapper :func:`preprocess_adata`.

Pipeline order
--------------
1. **Quality Control** – filter low-quality cells/genes via MAD thresholds.
2. **Normalization** – scale counts (shifted log1p, Pearson residuals, or
   scran pooling).
3. **Feature Selection** – keep the most informative genes (HVG or deviance).
4. **Dimensionality Reduction** – PCA (already in ``reduction.py``; optional
   t-SNE / UMAP for visualization).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import scanpy as sc
from scipy.stats import median_abs_deviation


# ---------------------------------------------------------------------------
# 1. Quality Control
# ---------------------------------------------------------------------------


def filter_cells(
    adata: sc.AnnData,
    *,
    nmads: int = 5,
    mt_prefix: str = "MT-",
    mt_percent: float = 8.0,
    mt_nmads: int = 3,
    min_genes_per_cell: int | None = None,
    min_cells_per_gene: int = 20,
    inplace: bool = False,
) -> sc.AnnData:
    """Filter low-quality cells and genes using MAD-based thresholds.

    Follows the best-practice recommendation of permissive MAD-based
    filtering on three covariates: log-total counts, log-num genes, and
    the percentage of counts in the top 20 genes.  Mitochondrial
    percentage is filtered separately with tighter bounds.

    Parameters
    ----------
    adata : AnnData
        Raw (or minimally processed) count matrix.
    nmads : int
        Number of MADs for the general outlier filter.
    mt_prefix : str
        Prefix for mitochondrial genes (``"MT-"`` for human, ``"mt-"``
        for mouse).
    mt_percent : float
        Hard upper bound on the mitochondrial percentage.
    mt_nmads : int
        Number of MADs for the mitochondrial outlier filter.
    min_genes_per_cell : int | None
        If given, cells with fewer detected genes are removed.
    min_cells_per_gene : int
        Genes detected in fewer than this many cells are removed.
    inplace : bool
        If ``True``, modify *adata* in place and return it.

    Returns
    -------
    AnnData
        Filtered copy (or the same object if *inplace*).
    """
    out = adata if inplace else adata.copy()

    out.var["mt"] = out.var_names.str.startswith(mt_prefix)
    sc.pp.calculate_qc_metrics(
        out, qc_vars=["mt"], percent_top=[20], log1p=True, inplace=True
    )

    outlier = _is_outlier(out, "log1p_total_counts", nmads)
    outlier |= _is_outlier(out, "log1p_n_genes_by_counts", nmads)
    outlier |= _is_outlier(out, "pct_counts_in_top_20_genes", nmads)

    mt_outlier = _is_outlier(out, "pct_counts_mt", mt_nmads)
    mt_outlier |= out.obs["pct_counts_mt"] > mt_percent

    keep = ~outlier & ~mt_outlier
    if min_genes_per_cell is not None:
        keep &= out.obs["n_genes_by_counts"] >= min_genes_per_cell

    out = out[keep].copy()
    sc.pp.filter_genes(out, min_cells=min_cells_per_gene)
    return out


def _is_outlier(adata: sc.AnnData, metric: str, nmads: int) -> np.ndarray:
    M = adata.obs[metric].values
    med = np.median(M)
    mad = median_abs_deviation(M)
    return (M < med - nmads * mad) | (med + nmads * mad < M)


# ---------------------------------------------------------------------------
# 2. Normalization
# ---------------------------------------------------------------------------


def normalize_counts(
    adata: sc.AnnData,
    *,
    method: Literal["log1p", "pearson_residuals", "scran"] = "log1p",
    target_sum: float | None = 1e4,
    inplace: bool = False,
) -> sc.AnnData:
    """Normalize the count matrix.

    Parameters
    ----------
    adata : AnnData
        Count matrix.  ``adata.X`` is overwritten with the normalized
        values unless *inplace* is ``False``.
    method : str
        - ``"log1p"`` – shifted logarithm (``normalize_total`` + ``log1p``).
        - ``"pearson_residuals"`` – analytic Pearson residuals.
        - ``"scran"`` – scran pooling-based size factors (requires R
          package *scran*; falls back to ``log1p`` if unavailable).
    target_sum : float | None
        Target sum for ``normalize_total`` (only used by ``"log1p"``).
        ``None`` uses the median count depth.
    inplace : bool

    Returns
    -------
    AnnData
    """
    out = adata if inplace else adata.copy()

    if method == "log1p":
        sc.pp.normalize_total(out, target_sum=target_sum)
        sc.pp.log1p(out)

    elif method == "pearson_residuals":
        result = sc.experimental.pp.normalize_pearson_residuals(out, inplace=False)
        out.X = result["X"]

    elif method == "scran":
        try:
            import rpy2.robjects as ro
            from rpy2.robjects import pandas2ri
            from rpy2.robjects.conversion import localconverter
            from scipy.sparse import issparse as _issparse

            adata_pp = out.copy()
            sc.pp.normalize_total(adata_pp)
            sc.pp.log1p(adata_pp)
            sc.pp.pca(adata_pp, n_comps=15)
            sc.pp.neighbors(adata_pp)
            sc.tl.leiden(
                adata_pp,
                key_added="groups",
                flavor="igraph",
                n_iterations=2,
                directed=False,
            )

            data_mat = adata_pp.X.T
            if _issparse(data_mat):
                data_mat = data_mat.tocsc().toarray()

            with localconverter(ro.default_converter + pandas2ri.converter):
                ro.globalenv["data_mat"] = data_mat
                ro.globalenv["input_groups"] = adata_pp.obs["groups"]

            ro.r("library(scran); library(BiocParallel)")
            ro.r(
                'size_factors <- sizeFactors('
                'computeSumFactors('
                'SingleCellExperiment(list(counts=data_mat)), '
                'clusters=input_groups, min.mean=0.1))'
            )
            size_factors = np.asarray(ro.r("size_factors"))

            out.obs["size_factors"] = size_factors
            out.X = out.X / out.obs["size_factors"].values[:, None]
            sc.pp.log1p(out)
            del adata_pp

        except Exception:
            import warnings

            warnings.warn(
                "scran normalization failed (is R/scran installed?). "
                "Falling back to log1p.",
                RuntimeWarning,
                stacklevel=2,
            )
            sc.pp.normalize_total(out, target_sum=target_sum)
            sc.pp.log1p(out)
    else:
        raise ValueError(
            f"Unknown normalization method {method!r}. "
            f"Choose from 'log1p', 'pearson_residuals', 'scran'."
        )

    return out


# ---------------------------------------------------------------------------
# 3. Feature Selection
# ---------------------------------------------------------------------------


def select_features(
    adata: sc.AnnData,
    *,
    method: Literal["hvg", "deviance", "none"] = "hvg",
    n_top_genes: int = 2000,
    flavor: str = "seurat",
    inplace: bool = False,
) -> sc.AnnData:
    """Select the most informative genes.

    Parameters
    ----------
    adata : AnnData
        Normalized AnnData.
    method : str
        - ``"hvg"`` – highly variable genes (scanpy).
        - ``"deviance"`` – binomial deviance feature selection (scry R
          package; falls back to ``hvg`` if unavailable).
        - ``"none"`` – skip feature selection.
    n_top_genes : int
        Number of genes to retain.
    flavor : str
        HVG flavor (only used by ``"hvg"`` method).
    inplace : bool

    Returns
    -------
    AnnData
        Subsetted to the selected genes.
    """
    out = adata if inplace else adata.copy()

    if method == "none":
        return out

    if method == "hvg":
        sc.pp.highly_variable_genes(
            out, n_top_genes=n_top_genes, flavor=flavor
        )
        out = out[:, out.var["highly_variable"]].copy()

    elif method == "deviance":
        try:
            import rpy2.robjects as ro
            import rpy2.robjects.packages as rpackages
            from rpy2.robjects import numpy2ri, pandas2ri
            from rpy2.robjects.conversion import localconverter
            from scipy.sparse import issparse as _issparse

            X_sparse = out.X.T
            if _issparse(X_sparse):
                X_sparse = X_sparse.tocoo()

            i_r = (X_sparse.row + 1).tolist()
            j_r = (X_sparse.col + 1).tolist()
            x_r = X_sparse.data.tolist()

            with localconverter(ro.default_converter + numpy2ri.converter):
                ro.globalenv["i"] = ro.IntVector(i_r)
                ro.globalenv["j"] = ro.IntVector(j_r)
                ro.globalenv["x"] = ro.FloatVector(x_r)
                ro.globalenv["dims"] = ro.IntVector(list(X_sparse.shape))

            ro.r("library(scry); library(SingleCellExperiment)")
            ro.r(
                'X <- sparseMatrix(i=i, j=j, x=x, dims=dims); '
                'sce <- SingleCellExperiment(assays=list(X=X)); '
                'sce <- devianceFeatureSelection(sce, assay="X"); '
                'devs <- rowData(sce)$binomial_deviance'
            )
            deviance = np.asarray(ro.r("devs"))

            idx = np.argsort(deviance)[-n_top_genes:]
            mask = np.zeros(out.n_vars, dtype=bool)
            mask[idx] = True
            out.var["highly_deviant"] = mask
            out = out[:, mask].copy()

        except Exception:
            import warnings

            warnings.warn(
                "Deviance feature selection failed (is R/scry installed?). "
                "Falling back to HVG.",
                RuntimeWarning,
                stacklevel=2,
            )
            sc.pp.highly_variable_genes(
                out, n_top_genes=n_top_genes, flavor=flavor
            )
            out = out[:, out.var["highly_variable"]].copy()
    else:
        raise ValueError(
            f"Unknown feature selection method {method!r}. "
            f"Choose from 'hvg', 'deviance', 'none'."
        )

    return out


# ---------------------------------------------------------------------------
# Convenience pipeline
# ---------------------------------------------------------------------------


def preprocess_adata(
    adata: sc.AnnData,
    *,
    qc: bool = True,
    qc_nmads: int = 5,
    qc_mt_prefix: str = "MT-",
    qc_mt_percent: float = 8.0,
    qc_min_cells_per_gene: int = 20,
    normalization: Literal["log1p", "pearson_residuals", "scran"] = "log1p",
    normalization_target_sum: float | None = 1e4,
    feature_selection: Literal["hvg", "deviance", "none"] = "hvg",
    n_top_genes: int = 2000,
    hvg_flavor: str = "seurat",
) -> sc.AnnData:
    """Run the standard preprocessing pipeline before BANKSY.

    Applies **QC → Normalization → Feature Selection** in order.  Each
    step can be toggled or configured independently.

    Parameters
    ----------
    adata : AnnData
        Raw count matrix.
    qc : bool
        Whether to apply quality-control filtering.
    qc_nmads, qc_mt_prefix, qc_mt_percent, qc_min_cells_per_gene
        Parameters forwarded to :func:`filter_cells`.
    normalization : str
        Normalization method (``"log1p"``, ``"pearson_residuals"``, or
        ``"scran"``).
    normalization_target_sum : float | None
        Target sum for shifted-log normalization.
    feature_selection : str
        Feature selection method (``"hvg"``, ``"deviance"``, or
        ``"none"``).
    n_top_genes : int
        Number of top genes to retain.
    hvg_flavor : str
        Flavor for HVG selection.

    Returns
    -------
    AnnData
        Preprocessed AnnData ready for :func:`create_banksy_adata`.
    """
    if qc:
        adata = filter_cells(
            adata,
            nmads=qc_nmads,
            mt_prefix=qc_mt_prefix,
            mt_percent=qc_mt_percent,
            min_cells_per_gene=qc_min_cells_per_gene,
        )

    adata = normalize_counts(
        adata,
        method=normalization,
        target_sum=normalization_target_sum,
    )

    adata = select_features(
        adata,
        method=feature_selection,
        n_top_genes=n_top_genes,
        flavor=hvg_flavor,
    )

    return adata
