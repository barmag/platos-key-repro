"""Unseen-relation holdout: fold assignment, size-matched splits, diagnostics and aggregation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from platos_key.data import FactRecord

# Dominant subject type per CounterFact relation (strict scheme). See
# docs/superpowers/specs/2026-12-03-relation-holdout-design.md.
SUBJECT_TYPE_GROUPS: dict[str, tuple[str, ...]] = {
    "person": (
        "P27", "P103", "P19", "P20", "P937", "P108", "P1303", "P641",
        "P413", "P106", "P101", "P136", "P39", "P463", "P140",
    ),
    "product": ("P178", "P176", "P127"),
    "place": ("P37", "P17", "P30", "P36", "P131", "P276"),
    "work": ("P364", "P449", "P495", "P407"),
    "organization": ("P159", "P740"),
}


def subject_type_folds(
    records: Sequence[FactRecord],
) -> tuple[list[tuple[str, frozenset[str]]], list[str]]:
    """Strict-scheme folds: one per subject-type group present, plus unmapped relation IDs."""
    present = {r.relation_id for r in records}
    folds = [
        (group, frozenset(rel for rel in rels if rel in present))
        for group, rels in SUBJECT_TYPE_GROUPS.items()
    ]
    folds = [(group, rels) for group, rels in folds if rels]
    mapped = {rel for rels in SUBJECT_TYPE_GROUPS.values() for rel in rels}
    return folds, sorted(present - mapped)


def relation_id_folds(
    records: Sequence[FactRecord], n_folds: int = 5
) -> list[tuple[str, frozenset[str]]]:
    """Lenient-scheme folds: relation IDs assigned greedily to balance fact counts."""
    counts = Counter(r.relation_id for r in records)
    bins: list[set[str]] = [set() for _ in range(n_folds)]
    sizes = [0] * n_folds
    for rel, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        target = min(range(n_folds), key=lambda i: (sizes[i], i))
        bins[target].add(rel)
        sizes[target] += n
    return [(f"rel_fold_{i}", frozenset(b)) for i, b in enumerate(b for b in bins if b)]


def key_sees_relation(rec: FactRecord) -> bool:
    """True if the prompt has text before the subject, so the subject key can attend to it."""
    return rec.prompt.find(rec.subject.strip()) > 0


def _subject_key(rec: FactRecord) -> str:
    return rec.subject.strip().lower()


@dataclass(frozen=True)
class HoldoutFold:
    """Index sets (into the record list) for one holdout fold."""

    name: str
    heldout_relations: frozenset[str]
    test_idx: np.ndarray
    seen_heldout_idx: np.ndarray
    unseen_fit_idx: np.ndarray
    seen_fit_idx: np.ndarray


def _sorted_idx(values: Sequence[int]) -> np.ndarray:
    return np.array(sorted(values), dtype=np.int64)


def build_holdout_fold(
    records: Sequence[FactRecord],
    name: str,
    heldout_relations: frozenset[str],
    seed: int,
) -> HoldoutFold:
    """Split held-out relations by subject into test / fit halves and build size-matched fits.

    ``H_test`` takes ``ceil(s/2)`` of each held-out relation's ``s`` subjects. The unseen fit is
    every other-relation fact whose subject never appears among the held-out facts. The seen fit
    is ``H_fit`` plus a random subsample of the unseen fit, of the same total size.
    """
    rng = np.random.default_rng(seed)

    by_rel_subject: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, rec in enumerate(records):
        if rec.relation_id in heldout_relations:
            by_rel_subject[rec.relation_id][_subject_key(rec)].append(i)

    test: list[int] = []
    h_fit: list[int] = []
    for rel in sorted(by_rel_subject):
        subjects = sorted(by_rel_subject[rel])
        order = rng.permutation(len(subjects))
        n_test = (len(subjects) + 1) // 2
        for rank, j in enumerate(order):
            (test if rank < n_test else h_fit).extend(by_rel_subject[rel][subjects[j]])
    # A subject held out under two relations may land in test for one and fit for the other.
    test_subjects = {_subject_key(records[i]) for i in test}
    h_fit = [i for i in h_fit if _subject_key(records[i]) not in test_subjects]

    heldout_subjects = {s for subj_map in by_rel_subject.values() for s in subj_map}
    other = [
        i
        for i, rec in enumerate(records)
        if rec.relation_id not in heldout_relations and _subject_key(rec) not in heldout_subjects
    ]
    if len(other) <= len(h_fit):
        raise ValueError(
            f"Fold {name!r}: cannot size-match, |O|={len(other)} <= |H_fit|={len(h_fit)}."
        )
    filler = rng.choice(np.array(other, dtype=np.int64), size=len(other) - len(h_fit), replace=False)

    return HoldoutFold(
        name=name,
        heldout_relations=heldout_relations,
        test_idx=_sorted_idx(test),
        seen_heldout_idx=_sorted_idx(h_fit),
        unseen_fit_idx=_sorted_idx(other),
        seen_fit_idx=_sorted_idx(h_fit + filler.tolist()),
    )
