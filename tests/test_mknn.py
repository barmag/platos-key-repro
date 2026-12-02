"""CPU unit tests for mutual nearest-neighbor (mKNN) similarity."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key.mknn import compute_mknn, compute_mknn_matrix


def test_mknn_identical_and_rotated_scaled_invariance() -> None:
    rng = np.random.default_rng(42)
    z_a = rng.standard_normal((120, 48))

    assert np.isclose(compute_mknn(z_a, z_a, k=10), 1.0)

    # Arbitrary orthogonal rotation + global scale + translation should keep mKNN = 1.0
    q, _ = np.linalg.qr(rng.standard_normal((64, 48)), mode="reduced")
    z_b = 3.2 * (z_a @ q.T) + rng.standard_normal(64) * 2.0
    assert np.isclose(compute_mknn(z_a, z_b, k=10, center=True), 1.0)


def test_mknn_independent_gaussian_near_chance() -> None:
    rng = np.random.default_rng(7)
    n, k = 150, 10
    z_a = rng.standard_normal((n, 64))
    z_b = rng.standard_normal((n, 64))
    score = compute_mknn(z_a, z_b, k=k)
    expected_chance = k / (n - 1)
    assert abs(score - expected_chance) < 0.03


def test_mknn_matrix_shape_and_peak() -> None:
    rng = np.random.default_rng(13)
    n = 80
    shared = rng.standard_normal((n, 24))
    q, _ = np.linalg.qr(rng.standard_normal((24, 24)), mode="reduced")

    keys_a = {
        0: rng.standard_normal((n, 24)),
        2: shared,
    }
    keys_b = {
        0: rng.standard_normal((n, 24)),
        4: shared @ q.T,
        6: rng.standard_normal((n, 24)),
    }
    mat = compute_mknn_matrix(keys_a, keys_b, layers_a=[0, 2], layers_b=[0, 4, 6], k=8)
    assert mat.shape == (2, 3)
    peak_i, peak_j = np.unravel_index(int(np.argmax(mat)), mat.shape)
    assert (peak_i, peak_j) == (1, 1)
    assert np.isclose(mat[1, 1], 1.0)


def test_mknn_invalid_k_raises() -> None:
    z = np.eye(5)
    with pytest.raises(ValueError):
        compute_mknn(z, z, k=5)
    with pytest.raises(ValueError):
        compute_mknn(z, z, k=0)
