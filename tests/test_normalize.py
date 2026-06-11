"""Test compute_lambda_weights and standardize_and_scale."""

from __future__ import annotations

import numpy as np
import pytest

from banksy.transform import compute_lambda_weights, standardize_and_scale


def test_lambda_weights_zero():
    sf = compute_lambda_weights(num_neighbour_blocks=1, lambda_param=0.0)
    assert sf[0] == pytest.approx(1.0)
    assert sf[1] == pytest.approx(0.0)


def test_lambda_weights_one():
    sf = compute_lambda_weights(num_neighbour_blocks=1, lambda_param=1.0)
    assert sf[0] == pytest.approx(0.0)
    assert sf[1] > 0.0


def test_lambda_weights_sum_squares():
    for lam in [0.0, 0.2, 0.5, 0.8, 1.0]:
        sf = compute_lambda_weights(num_neighbour_blocks=2, lambda_param=lam)
        total_sq = float(np.sum(sf ** 2))
        assert total_sq == pytest.approx(1.0, abs=1e-12)


def test_standardize_zero_variance():
    mat = np.ones((5, 3))
    dst = np.empty_like(mat)
    standardize_and_scale(mat, 1.0, dst)
    np.testing.assert_allclose(dst, 0.0)
