"""Minimal Plato's Key proof-of-concept library."""

from platos_key.data import (
    FactRecord,
    SwapPair,
    build_swap_pairs,
    find_last_subject_token,
    load_counterfact,
    load_splits_json,
    save_splits_json,
    split_by_subject,
)
from platos_key.mknn import compute_mknn, compute_mknn_matrix
from platos_key.procrustes import (
    ProcrustesMap,
    apply_procrustes,
    fit_procrustes,
    fit_shuffled_procrustes,
    random_orthogonal_map,
)

__all__ = [
    "FactRecord",
    "ProcrustesMap",
    "SwapPair",
    "apply_procrustes",
    "build_swap_pairs",
    "compute_mknn",
    "compute_mknn_matrix",
    "find_last_subject_token",
    "fit_procrustes",
    "fit_shuffled_procrustes",
    "load_counterfact",
    "load_splits_json",
    "random_orthogonal_map",
    "save_splits_json",
    "split_by_subject",
]
