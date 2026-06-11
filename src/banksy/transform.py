"""Z-score normalisation and BANKSY lambda scale-factor computation.

The scale factors distribute the total variance budget across the
self-expression block and the neighbour blocks, following the
``concatenate_all`` convention from the original BANKSY reference
implementation.

* Self block: ``sqrt(1 - lambda)``
* Neighbour blocks share ``lambda`` with each higher order receiving
  half the previous order's share, normalised by ``mu``.
"""

from __future__ import annotations

import numpy as np


def compute_lambda_weights(
    *, num_neighbour_blocks: int, lambda_param: float
) -> np.ndarray:
    """Per-block scale factors matching the original ``concatenate_all``.

    The self block receives ``sqrt(1 - lambda)``.  The neighbour blocks
    split ``lambda`` so that the k-th block (0-indexed) receives a
    share proportional to ``1 / 2^(k+1)``, then all shares are
    normalised so they sum to ``lambda``.

    Parameters
    ----------
    num_neighbour_blocks : int
        Number of neighbour matrices (mean + AGF orders).
    lambda_param : float
        Neighbourhood contribution in ``[0, 1]``.

    Returns
    -------
    np.ndarray, shape ``(num_neighbour_blocks + 1,)``
        Scale factors to be applied **after** z-scoring.
    """
    n_nbr = num_neighbour_blocks
    squared = np.zeros(n_nbr + 1)
    squared[0] = 1.0 - lambda_param

    denom = sum(1.0 / (2 ** (k + 1)) for k in range(n_nbr))
    for k in range(n_nbr):
        squared[k + 1] = (1.0 / (2 ** (k + 1))) / denom * lambda_param

    return np.sqrt(squared)


def standardize_and_scale(
    matrix: np.ndarray, scale: float, out: np.ndarray
) -> None:
    """Feature-wise z-score then scale, written directly into *out*.

    Uses the population standard deviation (``ddof=0``).  Zero-variance
    columns are handled by substituting ``std = 1`` before dividing;
    since those columns already have zero mean, the result is zero.

    Parameters
    ----------
    matrix : np.ndarray
        Input matrix of shape ``(n_obs, n_features)``.
    scale : float
        Multiplicative scale factor applied after z-scoring.
    out : np.ndarray
        Pre-allocated destination array of the same shape as *matrix*.
    """
    mat = np.asarray(matrix, dtype=np.float64)
    n_rows = mat.shape[0]

    mean = mat.mean(axis=0)
    mean_sq = np.einsum("ij,ij->j", mat, mat) / n_rows
    std = np.sqrt(np.maximum(mean_sq - np.square(mean), 0.0))
    std[std == 0.0] = 1.0

    np.subtract(mat, mean, out=out)
    np.divide(out, std, out=out)
    out *= scale
