"""Closed-form orthogonal Procrustes alignment with global Frobenius scaling."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass
class ProcrustesMap:
    """Affine-orthogonal map ``z_hat_B = mu_b + scale * R @ (z_a - mu_a)``."""

    mu_a: np.ndarray
    mu_b: np.ndarray
    R: np.ndarray
    scale: float
    n_train: int


def _validate_pair_matrices(z_a: np.ndarray, z_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr_a = np.asarray(z_a, dtype=np.float64)
    arr_b = np.asarray(z_b, dtype=np.float64)
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got shapes {arr_a.shape} and {arr_b.shape}.")
    if arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError(f"Sample count mismatch: {arr_a.shape[0]} vs {arr_b.shape[0]}.")
    if arr_a.shape[0] < 2:
        raise ValueError(f"Need at least 2 training samples, got {arr_a.shape[0]}.")
    return arr_a, arr_b


def fit_procrustes(z_a: np.ndarray, z_b: np.ndarray, *, fast_svd: bool = False) -> ProcrustesMap:
    """Fit centered orthogonal Procrustes rotation and global Frobenius scale.

    Parameters
    ----------
    z_a:
        Donor key matrix of shape ``(N, d_a)``.
    z_b:
        Recipient key matrix of shape ``(N, d_b)``.
    fast_svd:
        Use CPU ``torch.linalg.svd`` in float32 for faster validation sweeps.
    """
    arr_a, arr_b = _validate_pair_matrices(z_a, z_b)
    n_samples, d_a = arr_a.shape
    d_b = arr_b.shape[1]

    if n_samples < min(d_a, d_b):
        warnings.warn(
            f"Rank-deficient Procrustes fit: n_samples={n_samples} < min(d_a={d_a}, d_b={d_b}).",
            RuntimeWarning,
            stacklevel=2,
        )

    mu_a = arr_a.mean(axis=0)
    mu_b = arr_b.mean(axis=0)
    za_c = arr_a - mu_a
    zb_c = arr_b - mu_b

    norm_a = float(np.linalg.norm(za_c, ord="fro"))
    if norm_a == 0.0:
        raise ValueError("Donor centered key matrix has zero Frobenius norm.")
    norm_b = float(np.linalg.norm(zb_c, ord="fro"))

    # Paper convention uses column-oriented matrices Z_B_tilde @ Z_A_tilde.T.
    # For row-oriented (N, d) arrays this equals zb_c.T @ za_c with shape (d_b, d_a).
    if fast_svd:
        import torch

        cross_cov_t = torch.from_numpy(zb_c.astype(np.float32)).T @ torch.from_numpy(
            za_c.astype(np.float32)
        )
        u_t, _, vt_t = torch.linalg.svd(cross_cov_t, full_matrices=False)
        rotation = (u_t @ vt_t).numpy().astype(np.float64)
    else:
        cross_cov = zb_c.T @ za_c
        try:
            u, _, vt = np.linalg.svd(cross_cov, full_matrices=False)
        except np.linalg.LinAlgError:
            # LAPACK gesdd can fail on badly scaled keys (e.g. Gemma-3 outlier dimensions);
            # the slower QR-based gesvd driver converges on them.
            import scipy.linalg

            u, _, vt = scipy.linalg.svd(cross_cov, full_matrices=False, lapack_driver="gesvd")
        rotation = u @ vt
    scale = norm_b / norm_a

    return ProcrustesMap(
        mu_a=mu_a,
        mu_b=mu_b,
        R=rotation,
        scale=scale,
        n_train=n_samples,
    )


def apply_procrustes(pmap: ProcrustesMap, z_a: np.ndarray) -> np.ndarray:
    """Map donor vector(s) ``(d_a,)`` or ``(N, d_a)`` into recipient space."""
    arr = np.asarray(z_a, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D input, got shape {arr.shape}.")
    if arr.shape[-1] != pmap.mu_a.shape[0]:
        raise ValueError(
            f"Feature dimension mismatch: expected {pmap.mu_a.shape[0]}, got {arr.shape[-1]}."
        )
    return pmap.mu_b + pmap.scale * ((arr - pmap.mu_a) @ pmap.R.T)


def random_orthogonal_map(pmap: ProcrustesMap, seed: int = 0) -> ProcrustesMap:
    """Return a control map sharing means and scale but with a Haar-random semi-orthogonal R."""
    d_b, d_a = pmap.R.shape
    rng = np.random.default_rng(seed)
    rows, cols = max(d_a, d_b), min(d_a, d_b)
    gaussian = rng.standard_normal((rows, cols))
    q, r = np.linalg.qr(gaussian, mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    rand_r = q if d_b >= d_a else q.T

    return ProcrustesMap(
        mu_a=pmap.mu_a.copy(),
        mu_b=pmap.mu_b.copy(),
        R=rand_r,
        scale=pmap.scale,
        n_train=pmap.n_train,
    )


def fit_shuffled_procrustes(z_a: np.ndarray, z_b: np.ndarray, seed: int = 0) -> ProcrustesMap:
    """Fit a negative-control Procrustes map after permuting recipient training rows."""
    arr_a, arr_b = _validate_pair_matrices(z_a, z_b)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(arr_b.shape[0])
    return fit_procrustes(arr_a, arr_b[perm])
