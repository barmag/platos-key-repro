"""Mutual nearest-neighbor (mKNN) geometric similarity metric."""

from __future__ import annotations

import numpy as np


def _top_k_neighbors(z: np.ndarray, k: int, center: bool) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}.")
    n_samples = arr.shape[0]
    if k < 1 or k >= n_samples:
        raise ValueError(f"Require 1 <= k < n_samples ({n_samples}), got k={k}.")

    if center:
        arr = arr - arr.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-12)

    sim = arr @ arr.T
    np.fill_diagonal(sim, -np.inf)
    return np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]


def _overlap_fraction(nn_a: np.ndarray, nn_b: np.ndarray) -> float:
    matches = (nn_a[:, :, None] == nn_b[:, None, :]).any(axis=-1)
    return float(matches.sum() / (nn_a.shape[0] * nn_a.shape[1]))


def compute_mknn(z_a: np.ndarray, z_b: np.ndarray, k: int = 10, center: bool = True) -> float:
    """Compute mutual k-nearest-neighbor overlap in ``[0, 1]`` between two representations."""
    arr_a = np.asarray(z_a)
    arr_b = np.asarray(z_b)
    if arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError(f"Sample count mismatch: {arr_a.shape[0]} vs {arr_b.shape[0]}.")
    nn_a = _top_k_neighbors(arr_a, k=k, center=center)
    nn_b = _top_k_neighbors(arr_b, k=k, center=center)
    return _overlap_fraction(nn_a, nn_b)


def compute_mknn_matrix(
    keys_a: dict[int, np.ndarray],
    keys_b: dict[int, np.ndarray],
    layers_a: list[int],
    layers_b: list[int],
    k: int = 10,
    center: bool = True,
) -> np.ndarray:
    """Compute the ``(len(layers_a), len(layers_b))`` mKNN similarity matrix across layers."""
    if not layers_a or not layers_b:
        raise ValueError("layers_a and layers_b must be non-empty.")

    nn_a_by_layer = {la: _top_k_neighbors(keys_a[la], k=k, center=center) for la in layers_a}
    nn_b_by_layer = {lb: _top_k_neighbors(keys_b[lb], k=k, center=center) for lb in layers_b}

    mat = np.zeros((len(layers_a), len(layers_b)), dtype=np.float64)
    for i, la in enumerate(layers_a):
        nn_a = nn_a_by_layer[la]
        for j, lb in enumerate(layers_b):
            nn_b = nn_b_by_layer[lb]
            if nn_a.shape[0] != nn_b.shape[0]:
                raise ValueError(
                    f"Sample count mismatch at layers ({la}, {lb}): {nn_a.shape[0]} vs {nn_b.shape[0]}."
                )
            mat[i, j] = _overlap_fraction(nn_a, nn_b)
    return mat
