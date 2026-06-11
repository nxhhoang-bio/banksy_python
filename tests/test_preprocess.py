"""Test preprocessing pipeline: QC, normalization, feature selection."""

from __future__ import annotations

import numpy as np
import anndata as ad
from scipy import sparse

from banksy.preprocess import (
    filter_cells,
    normalize_counts,
    select_features,
    preprocess_adata,
)


def _make_adata(n_obs: int = 300, n_genes: int = 200, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    counts = rng.poisson(2.0, size=(n_obs, n_genes)).astype(np.float64)
    adata = ad.AnnData(sparse.csr_matrix(counts))
    adata.var_names = [f"gene_{i}" for i in range(n_genes)]
    adata.obs_names = [f"cell_{i}" for i in range(n_obs)]
    adata.obsm["spatial"] = rng.uniform(0.0, 1000.0, size=(n_obs, 2))
    return adata


def test_normalize_log1p():
    adata = _make_adata()
    normed = normalize_counts(adata, method="log1p")
    assert normed.X.min() >= 0
    assert normed.shape == adata.shape


def test_normalize_pearson_residuals():
    adata = _make_adata()
    normed = normalize_counts(adata, method="pearson_residuals")
    assert normed.shape == adata.shape


def test_normalize_invalid_method():
    adata = _make_adata()
    try:
        normalize_counts(adata, method="invalid")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_select_features_hvg():
    adata = _make_adata(n_genes=200)
    adata = normalize_counts(adata, method="log1p")
    selected = select_features(adata, method="hvg", n_top_genes=50)
    assert selected.n_vars == 50


def test_select_features_none():
    adata = _make_adata()
    adata = normalize_counts(adata, method="log1p")
    selected = select_features(adata, method="none")
    assert selected.n_vars == adata.n_vars


def test_filter_cells():
    adata = _make_adata()
    filtered = filter_cells(adata, min_cells_per_gene=1)
    assert filtered.n_obs <= adata.n_obs


def test_filter_cells_not_mutating():
    adata = _make_adata()
    orig_n = adata.n_obs
    _ = filter_cells(adata, inplace=False, min_cells_per_gene=1)
    assert adata.n_obs == orig_n


def test_preprocess_adata_full():
    adata = _make_adata(n_genes=200)
    result = preprocess_adata(
        adata,
        qc=True,
        normalization="log1p",
        feature_selection="hvg",
        n_top_genes=50,
    )
    assert result.n_vars == 50


def test_preprocess_adata_skip_qc():
    adata = _make_adata(n_genes=200)
    result = preprocess_adata(
        adata,
        qc=False,
        normalization="log1p",
        feature_selection="hvg",
        n_top_genes=50,
    )
    assert result.n_vars == 50


def test_preprocess_adata_skip_feature_selection():
    adata = _make_adata(n_genes=200)
    result = preprocess_adata(
        adata,
        qc=False,
        normalization="log1p",
        feature_selection="none",
    )
    assert result.n_vars == 200
