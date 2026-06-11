"""Graph-based community detection (Leiden) for BANKSY.

Wraps Leiden clustering on a KNN graph built in PCA space using
scanpy's implementation.
"""

from __future__ import annotations

import numpy as np
import anndata
import scanpy as sc


def leiden_partition(
    pca_embedding: np.ndarray,
    *,
    n_neighbors: int = 50,
    resolution: float = 1.0,
    seed: int = 1234,
    flavor: str = "igraph",
    n_iterations: int = 2,
    directed: bool = False,
) -> np.ndarray:
    """Run Leiden community detection on PCA embeddings.

    Parameters
    ----------
    pca_embedding : np.ndarray, shape ``(n_obs, n_components)``
        PCA embedding of the BANKSY augmented matrix.
    n_neighbors : int
        Number of neighbours in the expression-space KNN graph.
    resolution : float
        Leiden resolution parameter.  Higher = more clusters.
    seed : int
        Random seed.
    flavor : str
        Leiden flavour (``"igraph"`` or ``"leidenalg"``).
    n_iterations : int
        Number of Leiden iterations.
    directed : bool
        Whether the KNN graph is directed.

    Returns
    -------
    np.ndarray
        Cluster labels (string-coded).
    """
    tmp = anndata.AnnData(pca_embedding)
    sc.pp.neighbors(
        tmp,
        n_neighbors=n_neighbors,
        use_rep="X",
        random_state=seed,
    )
    sc.tl.leiden(
        tmp,
        resolution=resolution,
        flavor=flavor,
        n_iterations=n_iterations,
        directed=directed,
        random_state=seed,
        key_added="banksy_cluster",
    )
    return tmp.obs["banksy_cluster"].astype(str).values
