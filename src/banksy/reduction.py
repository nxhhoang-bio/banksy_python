"""Dimensionality reduction for BANKSY.

Provides PCA (used by the BANKSY pipeline) and optional t-SNE / UMAP
embeddings for visualisation.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import scanpy as sc
from sklearn.decomposition import PCA


def pca_reduce(
    matrix: np.ndarray,
    n_components: int = 20,
    *,
    seed: int | None = 1234,
) -> np.ndarray:
    """Reduce *matrix* to ``(n_obs, n_components)`` via PCA.

    Parameters
    ----------
    matrix : np.ndarray, shape ``(n_obs, n_features)``
        Input matrix, typically the BANKSY augmented matrix.
    n_components : int
        Number of principal components.
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray, shape ``(n_obs, n_components)``
    """
    model = PCA(n_components=n_components, random_state=seed)
    return model.fit_transform(matrix)


def embed_2d(
    pca_embedding: np.ndarray,
    *,
    method: Literal["umap", "tsne"] = "umap",
    n_neighbors: int = 15,
    seed: int = 1234,
) -> np.ndarray:
    """Compute a 2-D embedding for visualisation (t-SNE or UMAP).

    Parameters
    ----------
    pca_embedding : np.ndarray, shape ``(n_obs, n_components)``
        PCA-reduced representation (used as input to build the
        neighbourhood graph).
    method : str
        ``"umap"`` or ``"tsne"``.
    n_neighbors : int
        Number of neighbours for the KNN graph.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray, shape ``(n_obs, 2)``
    """
    import anndata

    tmp = anndata.AnnData(pca_embedding)
    sc.pp.neighbors(tmp, n_neighbors=n_neighbors, use_rep="X", random_state=seed)

    if method == "umap":
        sc.tl.umap(tmp, random_state=seed)
        return tmp.obsm["X_umap"]
    elif method == "tsne":
        sc.tl.tsne(tmp, use_rep="X_pca", random_state=seed)
        return tmp.obsm["X_tsne"]
    else:
        raise ValueError(
            f"Unknown embedding method {method!r}. Choose 'umap' or 'tsne'."
        )
