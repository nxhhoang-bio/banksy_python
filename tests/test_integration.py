"""End-to-end integration test: build -> PCA -> cluster on a small synthetic dataset."""

from __future__ import annotations

import numpy as np
import anndata as ad
from scipy import sparse

from banksy import create_banksy_adata, pca_reduce, leiden_partition


def _make_adata(n_obs: int = 200, n_genes: int = 40, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.0, size=(n_obs, n_genes)).astype(np.float64)
    coords = rng.uniform(0.0, 1000.0, size=(n_obs, 2)).astype(np.float64)
    adata = ad.AnnData(sparse.csr_matrix(counts))
    adata.var_names = [f"gene_{i}" for i in range(n_genes)]
    adata.obs_names = [f"cell_{i}" for i in range(n_obs)]
    adata.obsm["spatial"] = coords
    return adata


def test_build_shape():
    adata = _make_adata()
    bm = create_banksy_adata(adata, k_geom=6, max_m=1, lambda_param=0.2)
    assert bm.shape == (200, 120)


def test_does_not_mutate_input():
    adata = _make_adata()
    x_before = adata.X.toarray().copy()
    coords_before = adata.obsm["spatial"].copy()
    create_banksy_adata(adata, k_geom=6, max_m=1, lambda_param=0.2)
    np.testing.assert_array_equal(adata.X.toarray(), x_before)
    np.testing.assert_array_equal(adata.obsm["spatial"], coords_before)


def test_pca_then_cluster():
    adata = _make_adata()
    bm = create_banksy_adata(adata, k_geom=6, max_m=1, lambda_param=0.2)
    emb = pca_reduce(bm.X, n_components=10)
    labels = leiden_partition(emb, n_neighbors=10, resolution=0.5)
    assert labels.shape == (200,)
    assert len(set(labels)) >= 1


def test_rejects_unsupported_decay():
    adata = _make_adata()
    try:
        create_banksy_adata(adata, nbr_weight_decay="reciprocal")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("Expected NotImplementedError")
