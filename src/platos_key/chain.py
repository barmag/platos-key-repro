"""Model chaining: three-model fact subsets, key slicing, folds, map composition and statistics."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from platos_key.data import FactRecord

SPLITS = ("train", "val", "test")


def subset_splits(
    splits: dict[str, list[FactRecord]], keep_fact_ids: set[int]
) -> tuple[dict[str, list[FactRecord]], dict[str, np.ndarray]]:
    """Keep records whose ``fact_id`` is in ``keep_fact_ids``, with their row indices per split."""
    kept: dict[str, list[FactRecord]] = {}
    rows: dict[str, np.ndarray] = {}
    for split in SPLITS:
        idx = [i for i, rec in enumerate(splits[split]) if rec.fact_id in keep_fact_ids]
        kept[split] = [splits[split][i] for i in idx]
        rows[split] = np.array(idx, dtype=np.int64)
    return kept, rows


def slice_keys(npz: Mapping[str, np.ndarray], rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Select ``rows[split]`` from every ``{split}_L{layer}`` array of a step-2 keys file."""
    layers = [int(x) for x in np.asarray(npz["layers"]).ravel()]
    out: dict[str, np.ndarray] = {
        "layers": np.asarray(npz["layers"]),
        "num_layers": np.asarray(npz["num_layers"]),
    }
    for split in SPLITS:
        idx = np.asarray(rows[split], dtype=np.int64)
        for layer in layers:
            arr = np.asarray(npz[f"{split}_L{layer}"])
            if idx.size and (idx.min() < 0 or idx.max() >= arr.shape[0]):
                raise ValueError(
                    f"Split {split!r}: row index out of range for {arr.shape[0]} rows at L{layer}."
                )
            out[f"{split}_L{layer}"] = arr[idx]
    return out


def check_key_alignment(sliced: np.ndarray, fresh: np.ndarray, min_cos: float = 0.999) -> float:
    """Minimum row cosine between sliced and freshly extracted keys; raise if below ``min_cos``."""
    a = np.asarray(sliced, dtype=np.float64)
    b = np.asarray(fresh, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Key shapes differ: {a.shape} vs {b.shape}.")
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = num / np.where(den == 0.0, 1.0, den)
    worst = float(cos.min())
    if worst < min_cos:
        raise ValueError(
            f"Key alignment check failed: min row cosine {worst:.4f} < {min_cos} "
            f"(row {int(cos.argmin())})."
        )
    return worst
