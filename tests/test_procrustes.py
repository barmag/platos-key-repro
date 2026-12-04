"""CPU unit tests for Procrustes rotation and global scaling."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key.procrustes import (
    apply_procrustes,
    fit_procrustes,
    fit_shuffled_procrustes,
    random_orthogonal_map,
)


def _random_orthonormal(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Return a matrix with orthonormal columns (if rows >= cols) or rows (if rows < cols)."""
    big, small = max(rows, cols), min(rows, cols)
    q, _ = np.linalg.qr(rng.standard_normal((big, small)), mode="reduced")
    return q if rows >= cols else q.T


@pytest.mark.parametrize(("d_a", "d_b", "n_samples"), [(64, 64, 200), (48, 96, 250)])
def test_exact_recovery_orthogonal_and_up_projection(d_a: int, d_b: int, n_samples: int) -> None:
    rng = np.random.default_rng(123)
    z_a = rng.standard_normal((n_samples, d_a))
    true_r = _random_orthonormal(d_b, d_a, rng)
    true_scale = 2.75
    shift_a = rng.standard_normal(d_a) * 1.5
    shift_b = rng.standard_normal(d_b) * -0.8

    z_a_shifted = z_a + shift_a
    z_b = shift_b + true_scale * (z_a @ true_r.T)

    pmap = fit_procrustes(z_a_shifted, z_b)
    reconstructed = apply_procrustes(pmap, z_a_shifted)

    assert np.allclose(reconstructed, z_b, atol=1e-6)
    assert np.isclose(pmap.scale, true_scale, rtol=1e-6)
    # Orthonormal columns when d_b >= d_a
    assert np.allclose(pmap.R.T @ pmap.R, np.eye(d_a), atol=1e-6)


def test_down_projection_recovers_subspace_and_semi_orthogonality() -> None:
    rng = np.random.default_rng(7)
    n_samples, d_a, d_b = 300, 96, 48
    # Construct donor keys living in a d_b-dimensional subspace rotated into d_a
    latent = rng.standard_normal((n_samples, d_b))
    embed_a = _random_orthonormal(d_a, d_b, rng)
    embed_b = _random_orthonormal(d_b, d_b, rng)
    true_scale = 1.9

    z_a = 0.5 + latent @ embed_a.T
    z_b = -0.3 + true_scale * (latent @ embed_b.T)

    pmap = fit_procrustes(z_a, z_b)
    reconstructed = apply_procrustes(pmap, z_a)

    assert np.allclose(reconstructed, z_b, atol=1e-6)
    assert np.allclose(pmap.R @ pmap.R.T, np.eye(d_b), atol=1e-6)
    assert np.isclose(pmap.scale, true_scale, rtol=1e-6)


def test_apply_procrustes_supports_1d_and_2d() -> None:
    rng = np.random.default_rng(11)
    z_a = rng.standard_normal((120, 32))
    z_b = 1.5 * (z_a @ _random_orthonormal(32, 32, rng).T)
    pmap = fit_procrustes(z_a, z_b)

    single = apply_procrustes(pmap, z_a[0])
    batch = apply_procrustes(pmap, z_a[:5])
    assert single.shape == (32,)
    assert batch.shape == (5, 32)
    assert np.allclose(single, batch[0], atol=1e-10)


def test_rank_deficiency_warns() -> None:
    rng = np.random.default_rng(19)
    z_a = rng.standard_normal((10, 64))
    z_b = rng.standard_normal((10, 64))
    with pytest.warns(RuntimeWarning, match="Rank-deficient"):
        fit_procrustes(z_a, z_b)


def test_controls_break_alignment_while_preserving_orthogonality() -> None:
    rng = np.random.default_rng(99)
    z_a = rng.standard_normal((200, 32))
    z_b = 2.0 * (z_a @ _random_orthonormal(32, 32, rng).T) + 0.4

    pmap = fit_procrustes(z_a, z_b)
    rand_map = random_orthogonal_map(pmap, seed=5)
    shuf_map = fit_shuffled_procrustes(z_a, z_b, seed=5)

    assert np.allclose(rand_map.R @ rand_map.R.T, np.eye(32), atol=1e-6)
    assert np.isclose(rand_map.scale, pmap.scale)

    err_true = np.mean((apply_procrustes(pmap, z_a) - z_b) ** 2)
    err_rand = np.mean((apply_procrustes(rand_map, z_a) - z_b) ** 2)
    err_shuf = np.mean((apply_procrustes(shuf_map, z_a) - z_b) ** 2)

    assert err_true < 1e-12
    assert err_rand > 1.0
    assert err_shuf > 1.0


@pytest.mark.parametrize(("d_a", "d_b", "n_samples"), [(48, 48, 200), (48, 80, 250), (80, 48, 250)])
def test_fast_svd_matches_exact_procrustes(d_a: int, d_b: int, n_samples: int) -> None:
    rng = np.random.default_rng(77)
    z_a = rng.standard_normal((n_samples, d_a))
    true_r = _random_orthonormal(d_b, d_a, rng)
    z_b = -0.2 + 1.7 * (z_a @ true_r.T)

    exact = fit_procrustes(z_a, z_b, fast_svd=False)
    fast = fit_procrustes(z_a, z_b, fast_svd=True)

    assert np.isclose(fast.scale, exact.scale, rtol=1e-5)
    assert np.allclose(fast.R, exact.R, atol=1e-4)
    assert np.allclose(apply_procrustes(fast, z_a), apply_procrustes(exact, z_a), atol=1e-4)


def test_fit_procrustes_falls_back_when_numpy_svd_does_not_converge(monkeypatch):
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(30, 6)), rng.normal(size=(30, 5))
    expected = fit_procrustes(a, b)

    def _fail(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", _fail)
    got = fit_procrustes(a, b)
    np.testing.assert_allclose(got.R, expected.R, atol=1e-10)
    assert got.scale == pytest.approx(expected.scale)
