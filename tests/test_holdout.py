"""CPU tests for the unseen-relation holdout: folds, splits, diagnostics and aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key.data import FactRecord
from platos_key.holdout import (
    SUBJECT_TYPE_GROUPS,
    build_holdout_fold,
    holdout_verdict,
    key_sees_relation,
    key_space_metrics,
    load_aligned_keys,
    out_of_span_fraction,
    paired_bootstrap_diff,
    relation_id_folds,
    subject_type_folds,
    summarize_condition,
    summarize_scheme,
)


def _fact(fid: int, rel: str, subject: str, prompt: str, target: str) -> FactRecord:
    return FactRecord(fid, rel, "{} rel", subject, prompt, target)


def _counted(counts: dict[str, int]) -> list[FactRecord]:
    recs: list[FactRecord] = []
    for rel, n in counts.items():
        for i in range(n):
            subj = f"{rel}-s{i}"
            recs.append(_fact(len(recs), rel, subj, f"{subj} is", f" {rel}-a{i % 3}"))
    return recs


# --- fold assignment ----------------------------------------------------------------------------


def test_subject_type_groups_match_spec_table() -> None:
    expected = {
        "person": {
            "P27", "P103", "P19", "P20", "P937", "P108", "P1303", "P641",
            "P413", "P106", "P101", "P136", "P39", "P463", "P140",
        },
        "product": {"P178", "P176", "P127"},
        "place": {"P37", "P17", "P30", "P36", "P131", "P276"},
        "work": {"P364", "P449", "P495", "P407"},
        "organization": {"P159", "P740"},
    }
    assert {g: set(rels) for g, rels in SUBJECT_TYPE_GROUPS.items()} == expected
    all_rels = [r for rels in SUBJECT_TYPE_GROUPS.values() for r in rels]
    assert len(all_rels) == len(set(all_rels))


def test_subject_type_folds_reports_unmapped_and_never_holds_them_out() -> None:
    recs = _counted({"P27": 3, "P178": 2, "P138": 4})
    folds, unmapped = subject_type_folds(recs)
    assert folds == [("person", frozenset({"P27"})), ("product", frozenset({"P178"}))]
    assert unmapped == ["P138"]
    assert all("P138" not in rels for _, rels in folds)


def test_relation_id_folds_partition_and_balance() -> None:
    counts = {"A": 50, "B": 40, "C": 30, "D": 20, "E": 10, "F": 5, "G": 5}
    recs = _counted(counts)
    folds = relation_id_folds(recs, n_folds=3)
    rel_sets = [rels for _, rels in folds]
    assert set().union(*rel_sets) == set(counts)
    for i in range(len(rel_sets)):
        for j in range(i + 1, len(rel_sets)):
            assert not rel_sets[i] & rel_sets[j]
    sizes = [sum(counts[r] for r in rels) for rels in rel_sets]
    assert max(sizes) - min(sizes) <= 50
    assert relation_id_folds(recs, n_folds=3) == folds
    assert [name for name, _ in folds] == [f"rel_fold_{i}" for i in range(len(folds))]


def test_relation_id_folds_greedy_order() -> None:
    recs = _counted({"A": 10, "B": 8, "C": 3, "D": 2})
    folds = relation_id_folds(recs, n_folds=2)
    assert [rels for _, rels in folds] == [frozenset({"A", "D"}), frozenset({"B", "C"})]


def test_key_sees_relation_both_prompt_shapes() -> None:
    subject_first = _fact(0, "P176", "Toyota Tundra", "Toyota Tundra is developed by", " Toyota")
    relation_first = _fact(
        1, "P103", " Danielle Darrieux", "The mother tongue of Danielle Darrieux is", " French"
    )
    assert key_sees_relation(subject_first) is False
    assert key_sees_relation(relation_first) is True


# --- one fold's split ---------------------------------------------------------------------------


def _fold_records(n_r1: int = 6, n_r2: int = 6, n_r3: int = 12) -> list[FactRecord]:
    recs: list[FactRecord] = []
    for rel, n in (("R1", n_r1), ("R2", n_r2), ("R3", n_r3)):
        for i in range(n):
            subj = f"{rel}-s{i}"
            recs.append(_fact(len(recs), rel, subj, f"{subj} is", f" a{i}"))
    recs.append(_fact(len(recs), "R1", " Shared", "Shared is", " x"))
    recs.append(_fact(len(recs), "R3", "shared ", "shared  is", " y"))
    return recs


HELD = frozenset({"R1", "R2"})


def _subjects(recs: list[FactRecord], idx: np.ndarray) -> set[str]:
    return {recs[i].subject.strip().lower() for i in idx}


def test_fold_test_contains_only_heldout_relations() -> None:
    recs = _fold_records()
    fold = build_holdout_fold(recs, "f", HELD, seed=0)
    assert fold.name == "f" and fold.heldout_relations == HELD
    assert len(fold.test_idx) > 0
    assert {recs[i].relation_id for i in fold.test_idx} <= HELD


def test_fold_subjects_disjoint_with_cross_relation_subject() -> None:
    recs = _fold_records()
    fold = build_holdout_fold(recs, "f", HELD, seed=0)
    test_subj = _subjects(recs, fold.test_idx)
    assert not test_subj & _subjects(recs, fold.unseen_fit_idx)
    assert not test_subj & _subjects(recs, fold.seen_fit_idx)
    shared_r3 = next(i for i, r in enumerate(recs) if r.relation_id == "R3" and "shared" in r.subject)
    assert shared_r3 not in set(fold.unseen_fit_idx) | set(fold.seen_fit_idx)


def test_fold_unseen_fit_excludes_heldout_relations() -> None:
    recs = _fold_records()
    fold = build_holdout_fold(recs, "f", HELD, seed=0)
    assert not {recs[i].relation_id for i in fold.unseen_fit_idx} & HELD


def test_fold_seen_fit_is_size_matched_and_contains_h_fit() -> None:
    recs = _fold_records()
    fold = build_holdout_fold(recs, "f", HELD, seed=0)
    assert len(fold.seen_fit_idx) == len(fold.unseen_fit_idx)
    assert len(fold.seen_heldout_idx) > 0
    assert set(fold.seen_heldout_idx) <= set(fold.seen_fit_idx)
    assert {recs[i].relation_id for i in fold.seen_heldout_idx} <= HELD
    assert not set(fold.seen_heldout_idx) & set(fold.test_idx)
    for arr in (fold.test_idx, fold.seen_heldout_idx, fold.unseen_fit_idx, fold.seen_fit_idx):
        assert arr.dtype == np.int64 and np.all(np.diff(arr) > 0)


def test_fold_ceil_half_subjects_go_to_test() -> None:
    recs = _fold_records(n_r1=5, n_r2=1, n_r3=20)
    recs = [r for r in recs if r.subject.strip().lower() != "shared"]
    fold = build_holdout_fold(recs, "f", HELD, seed=0)
    test_rels = [recs[i].relation_id for i in fold.test_idx]
    fit_rels = [recs[i].relation_id for i in fold.seen_heldout_idx]
    assert test_rels.count("R1") == 3 and fit_rels.count("R1") == 2
    assert test_rels.count("R2") == 1 and fit_rels.count("R2") == 0


def test_fold_seed_determinism() -> None:
    recs = _fold_records()
    a = build_holdout_fold(recs, "f", HELD, seed=0)
    b = build_holdout_fold(recs, "f", HELD, seed=0)
    for field in ("test_idx", "seen_heldout_idx", "unseen_fit_idx", "seen_fit_idx"):
        assert np.array_equal(getattr(a, field), getattr(b, field))
    c = build_holdout_fold(recs, "f", HELD, seed=1)
    assert not np.array_equal(a.test_idx, c.test_idx)


def test_fold_rejects_unmatchable_size() -> None:
    recs = _fold_records(n_r3=2)
    with pytest.raises(ValueError):
        build_holdout_fold(recs, "f", HELD, seed=0)


def test_fold_subject_under_two_heldout_relations_never_in_test_and_fit() -> None:
    recs = _fold_records(n_r3=30)
    recs.append(_fact(len(recs), "R1", "Dual", "Dual is", " p"))
    recs.append(_fact(len(recs), "R2", "Dual", "Dual is", " q"))
    for seed in range(20):
        fold = build_holdout_fold(recs, "f", HELD, seed=seed)
        test_subj = _subjects(recs, fold.test_idx)
        assert not test_subj & _subjects(recs, fold.seen_heldout_idx)
        assert not test_subj & _subjects(recs, fold.seen_fit_idx)


# --- diagnostics, bootstrap and verdict ---------------------------------------------------------


def test_key_space_metrics_identity() -> None:
    true = np.random.default_rng(0).standard_normal((20, 8))
    m = key_space_metrics(true.copy(), true, mu_b=true.mean(axis=0))
    assert m["cosine"] == pytest.approx(1.0)
    assert m["top1_retrieval"] == 1.0


def test_key_space_metrics_permuted_rows_retrieval_zero() -> None:
    true = np.random.default_rng(0).standard_normal((20, 8))
    m = key_space_metrics(np.roll(true, 1, axis=0), true, mu_b=np.zeros(8))
    assert m["top1_retrieval"] == 0.0


def test_out_of_span_fraction_inside_and_orthogonal() -> None:
    e = np.eye(4)
    train = np.vstack([e[0], -e[0], e[1], -e[1]])
    inside = np.vstack([e[0] + 2 * e[1], 3 * e[1]])
    assert out_of_span_fraction(train, inside) == pytest.approx(0.0, abs=1e-12)
    assert out_of_span_fraction(train, np.vstack([e[2], -2 * e[2]])) == pytest.approx(1.0)


def test_paired_bootstrap_identical_inputs() -> None:
    a = np.random.default_rng(0).random(200) < 0.3
    res = paired_bootstrap_diff(a, a.copy())
    assert res["diff"] == 0.0
    assert res["lo"] <= 0.0 <= res["hi"]


def test_paired_bootstrap_recovers_shift() -> None:
    a = np.ones(400, dtype=bool)
    b = np.arange(400) % 2 == 0
    res = paired_bootstrap_diff(a, b)
    assert res["diff"] == pytest.approx(0.5)
    assert res["lo"] > 0.4


def test_holdout_verdict_rules() -> None:
    assert holdout_verdict(0.85, (0.1, 0.2), [(0.0, 0.05)]) == "carries_over"
    assert holdout_verdict(0.5, (0.1, 0.2), [(0.0, 0.05)]) == "partly"
    assert holdout_verdict(0.5, (0.03, 0.08), [(0.0, 0.05)]) == "does_not_carry_over"


def test_holdout_verdict_with_undefined_retention() -> None:
    assert holdout_verdict(None, (0.1, 0.2), [(0.0, 0.05)]) == "partly"


# --- aggregation over repeats -------------------------------------------------------------------

CONDS = ("rotated_unseen", "rotated_seen", "self_swap", "control_random", "control_shuffled")


def test_summarize_condition_mean_and_range() -> None:
    res = summarize_condition([(10, 100), (20, 100), (30, 100)])
    assert res["rate"] == pytest.approx(0.2)
    assert res["min"] == pytest.approx(0.1) and res["max"] == pytest.approx(0.3)
    assert res["n_per_repeat"] == 100
    assert res["ci_lo"] < 0.2 < res["ci_hi"]


def test_summarize_condition_handles_zero_pairs() -> None:
    res = summarize_condition([(0, 0)])
    assert np.isnan(res["rate"])
    assert res["n_per_repeat"] == 0


def _synthetic_rows() -> list[dict]:
    hits = {"rotated_seen": 40, "rotated_unseen": 36, "self_swap": 50,
            "control_random": 2, "control_shuffled": 2}
    rows = []
    for repeat in range(2):
        for i in range(100):
            flags = {c: i < hits[c] for c in CONDS}
            rows.append({"repeat": repeat, "key_sees_relation": i % 2 == 0,
                         "exact": flags, "first": dict(flags)})
    return rows


def test_summarize_scheme_retention_and_verdict() -> None:
    res = summarize_scheme(_synthetic_rows(), CONDS)
    assert res["exact"]["rotated_seen"]["rate"] == pytest.approx(0.40)
    assert res["retention_vs_seen"] == pytest.approx(0.9)
    assert res["retention_vs_self_swap"] == pytest.approx(0.72)
    assert res["verdict"] == "carries_over"
    assert len(res["paired_diff"]) == 2
    assert res["paired_diff"][0]["diff"] == pytest.approx(0.04)
    assert set(res["by_key_sees_relation"]) == {"true", "false"}
    assert res["by_key_sees_relation"]["true"]["rotated_seen"]["n_per_repeat"] == 50


# --- key loading --------------------------------------------------------------------------------


def test_load_aligned_keys_rejects_row_mismatch_and_missing_layer() -> None:
    npz = {
        "train_L4": np.arange(6.0).reshape(3, 2),
        "val_L4": np.full((1, 2), 10.0),
        "test_L4": np.full((2, 2), 20.0),
    }
    out = load_aligned_keys(npz, {"train": 3, "val": 1, "test": 2}, layer=4)
    assert out.shape == (6, 2)
    assert np.array_equal(out[:3], npz["train_L4"]) and out[3, 0] == 10.0 and out[5, 0] == 20.0
    with pytest.raises(ValueError, match="val"):
        load_aligned_keys(npz, {"train": 3, "val": 2, "test": 2}, layer=4)
    with pytest.raises(ValueError, match="L8"):
        load_aligned_keys(npz, {"train": 3, "val": 1, "test": 2}, layer=8)
