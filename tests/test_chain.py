from __future__ import annotations

import numpy as np
import pytest

from platos_key.chain import (
    C_CONDITIONS,
    CONTROLS,
    chain_verdict,
    check_key_alignment,
    compose_procrustes,
    compounding_reading,
    drop_fact_rows,
    key_space_compounding,
    rate_with_ci,
    slice_keys,
    subject_folds,
    subject_halves,
    subset_splits,
    summarize_direction,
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


def test_rate_with_ci_empty():
    r = rate_with_ci([])
    assert r["n"] == 0 and r["k"] == 0
    assert np.isnan(r["rate"])


def test_rate_with_ci_counts():
    r = rate_with_ci([True, False, True, True])
    assert r["k"] == 3 and r["n"] == 4 and r["rate"] == 0.75
    assert r["ci_lo"] < 0.75 < r["ci_hi"]


def test_chain_verdict_labels():
    assert chain_verdict(0.85, (0.1, 0.2), [(0.0, 0.05)]) == "composes"
    assert chain_verdict(0.5, (0.1, 0.2), [(0.0, 0.05)]) == "partly_composes"
    assert chain_verdict(0.5, (0.03, 0.1), [(0.0, 0.05)]) == "does_not_compose"


def test_chain_verdict_undefined_retention():
    assert chain_verdict(None, (0.1, 0.2), [(0.0, 0.05)]) == "partly_composes"


def test_compounding_reading_cases():
    ci = (0.15, 0.25)
    assert compounding_reading(0.10, ci) == "better_than_compounding"
    assert compounding_reading(0.20, ci) == "matches_compounding"
    assert compounding_reading(0.30, ci) == "worse_than_compounding"
    assert compounding_reading(float("nan"), ci) == "undefined"


def _row(fold: int, flags: dict[str, bool]) -> dict:
    return {
        "fold": fold,
        "relation_id": "P1",
        "donor_fact_id": 0,
        "recipient_fact_id": 1,
        "exact": dict(flags),
        "first": dict(flags),
        "generated": dict.fromkeys(flags, ""),
    }


def test_summarize_direction_end_to_end():
    c_rows = []
    for i in range(10):
        c_rows.append(
            _row(
                i % 2,
                {
                    "direct": i < 6,
                    "direct_full": i < 7,
                    "chain": i < 3,
                    "self_swap": i < 8,
                    "hop2_only": i < 4,
                    "control_random": False,
                    "control_shuffled": False,
                    "chain_shuffled_hop1": False,
                },
            )
        )
    b_rows = [_row(i % 2, {"hop1_only": i < 5, "self_swap_B": True}) for i in range(10)]
    s = summarize_direction(c_rows, b_rows)
    assert s["retention_chain_vs_direct"] == pytest.approx(0.5)
    assert s["retention_direct_vs_self"] == pytest.approx(0.75)
    assert s["retention_chain_vs_direct_full"] == pytest.approx(3 / 7)
    assert s["r1"] == pytest.approx(0.5)
    assert s["r2"] == pytest.approx(0.5)
    assert s["predicted_chain"] == pytest.approx(0.8 * 0.5 * 0.5)
    assert s["verdict"] in {"partly_composes", "does_not_compose"}
    assert s["compounding"] in {
        "better_than_compounding",
        "matches_compounding",
        "worse_than_compounding",
    }
    assert s["paired_diff"]["diff"] == pytest.approx(-0.3)
    assert s["exact"]["path1_repro"]["n"] == 0
    assert s["exact"]["hop1_only"]["n"] == 10


def test_subject_halves_disjoint_cover_and_deterministic():
    recs = _folds_records()
    h1, h2 = subject_halves(recs, seed=3)
    assert len(h1) > 0 and len(h2) > 0
    assert sorted(np.concatenate([h1, h2]).tolist()) == list(range(len(recs)))
    for h in (h1, h2):
        assert h.dtype == np.int64 and h.tolist() == sorted(h.tolist())
    s1 = {recs[i].subject.strip().lower() for i in h1}
    s2 = {recs[i].subject.strip().lower() for i in h2}
    assert not s1 & s2
    a1, a2 = subject_halves(recs, seed=3)
    assert np.array_equal(h1, a1) and np.array_equal(h2, a2)


def test_subject_halves_needs_two_subjects():
    recs = [_fact(i, "P1", "Solo", "Solo is", f"T{i}") for i in range(4)]
    with pytest.raises(ValueError):
        subject_halves(recs, seed=0)


def test_conditions_include_random_hub_and_direct_full():
    assert "chain_random_hub" in C_CONDITIONS and "chain_random_hub" in CONTROLS
    assert "direct_full" in C_CONDITIONS and "direct_full" not in CONTROLS


def test_summarize_direction_random_hub_blocks_partly():
    c_rows = [
        _row(
            i % 2,
            {
                "direct": i < 60,
                "chain": i < 30,
                "self_swap": i < 80,
                "hop2_only": i < 40,
                "control_random": False,
                "control_shuffled": False,
                "chain_shuffled_hop1": False,
                "chain_random_hub": i < 30,
            },
        )
        for i in range(100)
    ]
    b_rows = [_row(i % 2, {"hop1_only": i < 50, "self_swap_B": True}) for i in range(100)]
    assert summarize_direction(c_rows, b_rows)["verdict"] == "does_not_compose"
    for row in c_rows:
        row["exact"]["chain_random_hub"] = False
    assert summarize_direction(c_rows, b_rows)["verdict"] == "partly_composes"


def _ks_fold(n: int, hop1: float, hop2: float, chain: float) -> dict:
    return {
        "n_test_facts": n,
        "key_space": {
            "hop1": {"cosine": hop1 / 2, "top1_retrieval": hop1},
            "hop2_only": {"cosine": hop2 / 2, "top1_retrieval": hop2},
            "chain": {"cosine": chain / 2, "top1_retrieval": chain},
        },
    }


def test_key_space_compounding_pools_by_facts_and_predicts():
    folds = [_ks_fold(100, 0.5, 0.8, 0.5), _ks_fold(300, 0.7, 0.8, 0.5)]
    ks = key_space_compounding(folds)
    assert ks["hop1"]["top1_retrieval"] == pytest.approx(0.65)
    assert ks["hop1"]["cosine"] == pytest.approx(0.325)
    assert ks["hop2_only"]["top1_retrieval"] == pytest.approx(0.8)
    assert ks["predicted_top1"] == pytest.approx(0.65 * 0.8)
    assert ks["predicted_cosine"] == pytest.approx(0.325 * 0.4)
    assert ks["chain_top1_ci"][0] < 0.5 < ks["chain_top1_ci"][1]
    assert ks["n_facts"] == 400
    assert ks["compounding"] == "matches_compounding"


def test_key_space_compounding_reads_worse_than_compounding():
    ks = key_space_compounding([_ks_fold(400, 0.9, 0.9, 0.4)])
    assert ks["compounding"] == "worse_than_compounding"


def test_drop_fact_rows_removes_listed_facts_per_split():
    records = [_f(i) for i in range(8)]
    idx = {"train": np.arange(0, 4), "val": np.arange(4, 6), "test": np.arange(6, 8)}
    out = drop_fact_rows(idx, records, {1, 3, 7})
    assert out["train"].tolist() == [0, 2]
    assert out["val"].tolist() == [4, 5]
    assert out["test"].tolist() == [6]
    assert all(v.dtype == np.int64 for v in out.values())
    assert idx["train"].tolist() == [0, 1, 2, 3]
