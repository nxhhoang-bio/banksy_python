"""Built-in dataset loaders for BANKSY examples and testing."""

from __future__ import annotations

import anndata as ad
import scanpy as sc


def visium_breast_cancer(
    *,
    normalization: str = "log1p",
    target_sum: float = 1e4,
) -> ad.AnnData:
    """Load the 10x Visium breast cancer sample (Block A Section 1).

    Parameters
    ----------
    normalization : str
        Normalization method: ``"log1p"`` or ``"pearson_residuals"``.
    target_sum : float
        Target sum for shifted-log normalization.

    Returns
    -------
    AnnData
        Normalised AnnData.
    """
    adata = sc.datasets.visium_sge(sample_id="V1_Breast_Cancer_Block_A_Section_1")
    adata.var_names_make_unique()

    from banksy.preprocess import normalize_counts

    adata = normalize_counts(adata, method=normalization, target_sum=target_sum)
    return adata
