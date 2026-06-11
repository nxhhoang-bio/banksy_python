"""Test spatial graph construction and weight kernels."""

from __future__ import annotations

import numpy as np
import pytest

from banksy.spatial_graph import SpatialKNNGraph
from banksy.kernel import gaussian_kernel_weights, compute_azimuths


def test_spatial_knn_graph_basic():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    graph = SpatialKNNGraph(coords)
    idx, dist, deltas = graph.query(k=2)
    assert idx.shape == (4, 2)
    assert dist.shape == (4, 2)
    assert deltas.shape == (4, 2, 2)


def test_gaussian_weights_row_normalize():
    dist = np.array([[1.0, 2.0, 3.0], [0.5, 1.0, 1.5]])
    w = gaussian_kernel_weights(dist)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-12)


def test_azimuths_range():
    deltas = np.array([[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]]])
    angles = compute_azimuths(deltas)
    assert angles.shape == (3, 1)
    assert angles[0, 0] == pytest.approx(0.0, abs=1e-10)
    assert angles[1, 0] == pytest.approx(np.pi / 2, abs=1e-10)
    assert angles[2, 0] == pytest.approx(np.pi, abs=1e-10)
