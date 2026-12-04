from __future__ import annotations

import numpy as np
import pytest

from platos_key.chain import check_key_alignment, slice_keys, subset_splits
from platos_key.data import FactRecord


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
