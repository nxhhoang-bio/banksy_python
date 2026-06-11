"""Neighbour-weight kernels and azimuthal-angle utilities for BANKSY.

Provides row-normalised Gaussian envelope weights, azimuthal angle
computation from coordinate deltas, and a helper to build a sparse
adjacency matrix from a dense ``(n_obs, k)`` edge block.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def gaussian_kernel_weights(distances: np.ndarray) -> np.ndarray:
    """Row-normalised scaled-Gaussian weights for an ``(n_obs, k)`` block.

    For each row the scale parameter is the **median** of the row's
    distances, matching the original BANKSY formulation::

        sigma_i = median(row_distances_i)
        w_ij    = exp(-(d_ij / sigma_i)^2)
        w_ij   /= sum_j w_ij

    Parameters
    ----------
    distances : np.ndarray, shape ``(n_obs, k)``

    Returns
    -------
    np.ndarray, shape ``(n_obs, k)``
        Row-normalised weights that sum to 1 per row.
    """
    distances = np.asarray(distances, dtype=float)
    if distances.ndim != 2 or distances.shape[1] == 0:
        raise ValueError("distances must have shape (n_obs, k>=1)")

    sigma = np.median(distances, axis=1, keepdims=True)
    w = np.exp(-((distances / sigma) ** 2))

    row_sums = w.sum(axis=1, keepdims=True)
    np.divide(w, row_sums, out=w, where=row_sums != 0)
    return w


def compute_azimuths(deltas: np.ndarray) -> np.ndarray:
    """Azimuthal angles ``arctan2(dy, dx)`` from coordinate deltas.

    Parameters
    ----------
    deltas : np.ndarray, shape ``(n_obs, k, >=2)``
        Vector differences ``coord[nbr] - coord[self]``.

    Returns
    -------
    np.ndarray, shape ``(n_obs, k)``
    """
    deltas = np.asarray(deltas, dtype=float)
    if deltas.ndim != 3 or deltas.shape[2] < 2:
        raise ValueError("deltas must have shape (n_obs, k, >=2)")
    return np.arctan2(deltas[:, :, 1], deltas[:, :, 0])


def build_adjacency_matrix(
    indices: np.ndarray, edge_weights: np.ndarray, n_obs: int
) -> sparse.csr_matrix:
    """Build an ``(n_obs, n_obs)`` CSR adjacency from a dense edge block.

    Parameters
    ----------
    indices : np.ndarray, shape ``(n_obs, k)``
        Neighbour indices.
    edge_weights : np.ndarray, shape ``(n_obs, k)``
        Weight (or weighted-complex value) for each edge.
    n_obs : int
        Total number of observations.

    Returns
    -------
    scipy.sparse.csr_matrix, shape ``(n_obs, n_obs)``
    """
    k = indices.shape[1]
    rows = np.repeat(np.arange(n_obs), k)
    cols = indices.reshape(-1)
    vals = edge_weights.reshape(-1)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_obs, n_obs))
