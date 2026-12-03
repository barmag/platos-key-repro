"""CPU tests for the unseen-relation holdout: folds, splits, diagnostics and aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from platos_key.data import FactRecord
from platos_key.holdout import (
    SUBJECT_TYPE_GROUPS,
    build_holdout_fold,
    key_sees_relation,
    relation_id_folds,
    subject_type_folds,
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
