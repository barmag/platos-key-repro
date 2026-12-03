"""CPU tests for the unseen-relation holdout: folds, splits, diagnostics and aggregation."""

from __future__ import annotations

from platos_key.data import FactRecord
from platos_key.holdout import (
    SUBJECT_TYPE_GROUPS,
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
