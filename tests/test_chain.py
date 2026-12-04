from __future__ import annotations

import numpy as np
import pytest

from platos_key.chain import (
    check_key_alignment,
    compose_procrustes,
    slice_keys,
    subject_folds,
    subset_splits,
)
from platos_key.data import FactRecord
from platos_key.procrustes import apply_procrustes, fit_procrustes


def _fact(fid: int, rel: str, subject: str, prompt: str, target: str) -> FactRecord:
    return FactRecord(fid, rel, "{} rel", subject, prompt, target)


def _f(fid: int) -> FactRecord:
    return _fact(fid, "P1", f"S{fid}", f"S{fid} is in", f"T{fid}")


def test_subset_splits_keeps_order_and_rows():
    splits = {"train": [_f(1), _f(2), _f(3)], "val": [_f(4)], "test": [_f(5), _f(6)]}
    kept, rows = subset_splits(splits, {1, 3, 6})
    assert kept["train"] == [_f(1), _f(3)]
    assert kept["val"] == []
    assert kept["test"] == [_f(6)]
    assert rows["train"].tolist() == [0, 2]
    assert rows["val"].tolist() == []
    assert rows["test"].tolist() == [1]
    assert all(r.dtype == np.int64 for r in rows.values())


def _npz() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {"layers": np.array([0, 2]), "num_layers": np.array(3)}
    for split, n in (("train", 4), ("val", 2), ("test", 3)):
        for layer in (0, 2):
            out[f"{split}_L{layer}"] = np.arange(n * 3, dtype=np.float32).reshape(n, 3) + 100 * layer
    return out


def test_slice_keys_selects_rows_per_split():
    npz = _npz()
    rows = {"train": np.array([3, 1]), "val": np.array([0]), "test": np.array([], dtype=np.int64)}
    out = slice_keys(npz, rows)
    for layer in (0, 2):
        np.testing.assert_array_equal(out[f"train_L{layer}"], npz[f"train_L{layer}"][[3, 1]])
        np.testing.assert_array_equal(out[f"val_L{layer}"], npz[f"val_L{layer}"][[0]])
        assert out[f"test_L{layer}"].shape == (0, 3)
    np.testing.assert_array_equal(out["layers"], [0, 2])
    assert int(out["num_layers"]) == 3


def test_slice_keys_rejects_out_of_range_rows():
    rows = {"train": np.array([4]), "val": np.array([0]), "test": np.array([0])}
    with pytest.raises(ValueError, match="'train'"):
        slice_keys(_npz(), rows)


def test_check_key_alignment_raises_on_low_cosine():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 8))
    assert check_key_alignment(a, a.copy()) == pytest.approx(1.0)
    b = a.copy()
    b[2] = -b[2]
    with pytest.raises(ValueError):
        check_key_alignment(a, b)


def _folds_records() -> list[FactRecord]:
    subjects = ["Alpha", "alpha ", "Beta", "Gamma", " gamma", "Delta", "Eps", "Zeta", "Eta", "Theta", "Iota"]
    recs = []
    for i in range(23):
        s = subjects[i % len(subjects)]
        recs.append(_fact(i, f"P{i % 3}", s, f"{s.strip()} is", f"T{i}"))
    return recs


def test_subject_folds_partition_disjoint_and_deterministic():
    recs = _folds_records()
    assert len({r.subject.strip().lower() for r in recs}) == 9
    folds = subject_folds(recs, n_folds=5, seed=3)
    flat = np.concatenate(folds)
    assert sorted(flat.tolist()) == list(range(len(recs)))
    owner: dict[str, int] = {}
    for f, idx in enumerate(folds):
        assert idx.dtype == np.int64 and idx.tolist() == sorted(idx.tolist())
        for i in idx:
            key = recs[i].subject.strip().lower()
            assert owner.setdefault(key, f) == f
    again = subject_folds(recs, n_folds=5, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip(folds, again, strict=True))
    other = subject_folds(recs, n_folds=5, seed=4)
    assert [x.tolist() for x in other] != [x.tolist() for x in folds]


def test_compose_matches_sequential_with_different_hub_means():
    rng = np.random.default_rng(1)
    x, y, z = rng.normal(size=(40, 6)), rng.normal(size=(40, 8)), rng.normal(size=(40, 5))
    m1 = fit_procrustes(x, y)
    m2 = fit_procrustes(y + 3.0, z)
    p = rng.normal(size=(7, 6))
    np.testing.assert_allclose(
        apply_procrustes(compose_procrustes(m1, m2), p),
        apply_procrustes(m2, apply_procrustes(m1, p)),
        atol=1e-10,
    )


def test_compose_with_inverse_is_identity():
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    x = rng.normal(size=(50, 6))
    y = 2.5 * (x - x.mean(0)) @ q.T + 1.0
    fwd, back = fit_procrustes(x, y), fit_procrustes(y, x)
    p = rng.normal(size=(9, 6))
    np.testing.assert_allclose(apply_procrustes(compose_procrustes(fwd, back), p), p, atol=1e-8)
