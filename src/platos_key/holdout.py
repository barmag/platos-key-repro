"""Unseen-relation holdout: fold assignment, size-matched splits, diagnostics and aggregation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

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
