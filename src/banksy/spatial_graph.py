"""Spatial k-nearest-neighbour graph construction for BANKSY.

Wraps ``scipy.spatial.cKDTree`` for efficient 2-D spatial queries.
Returns distance-sorted, self-excluded neighbour indices along with
pairwise deltas for downstream azimuthal-angle computation.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

_LEAF_SIZE = 16


class SpatialKNNGraph:
    """Fitted spatial k-NN model built on top of ``cKDTree``.

    Parameters
    ----------
    coords : np.ndarray
        Spatial coordinates of shape ``(n_obs, n_dims)`` with at least
        two spatial dimensions.
    """

    def __init__(self, coords: np.ndarray) -> None:
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] < 2:
            raise ValueError("coords must have shape (n_obs, n_dims>=2)")
        self._coords = coords
        self._n_obs = int(coords.shape[0])
        self._tree = cKDTree(coords, leafsize=_LEAF_SIZE)

    @property
    def n_observations(self) -> int:
        return self._n_obs

    def query(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Query the ``k`` nearest spatial neighbours (self-excluded).

        Returns
        -------
        indices : np.ndarray, shape ``(n_obs, k)``
            Integer indices of neighbours.
        distances : np.ndarray, shape ``(n_obs, k)``
            Euclidean distances to each neighbour.
        deltas : np.ndarray, shape ``(n_obs, k, 2)``
            Vector differences ``coord[nbr] - coord[self]`` over the
            first two spatial dimensions (used for azimuthal angles).
        """
        if k < 1:
            raise ValueError("k must be positive")
        if k > self._n_obs - 1:
            raise ValueError(
                f"k={k} exceeds available neighbours (n_obs - 1 = {self._n_obs - 1})"
            )
        distances, indices = self._tree.query(self._coords, k=k + 1, workers=-1)
        distances = distances[:, 1:]
        indices = indices[:, 1:]
        deltas = self._coords[indices, :2] - self._coords[:, None, :2]
        return indices, distances, deltas
