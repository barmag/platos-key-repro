"""Dark-memory helpers: candidate selection, qualification inputs, controls, and statistics.

A dark memory (Plato's Key §3) is a fact the donor recalls on a direct prompt but the
recipient misses, while the recipient still stores it: it answers with in-context examples,
under a paraphrase, or ranks the correct answer first among same-relation answers.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from platos_key.data import FactRecord


def _norm(text: str) -> str:
    return text.strip().lower()


def select_dark_candidates(
    records: Sequence[FactRecord],
    src_mask: Sequence[bool],
    dst_mask: Sequence[bool],
    exclude_subjects: set[str],
    max_n: int | None,
    seed: int,
) -> list[FactRecord]:
    """Facts the source recalls and the destination misses, minus excluded subjects.

    With ``max_n``, a seeded random subset of that size is kept, in the original order.
    """
    if len(src_mask) != len(records) or len(dst_mask) != len(records):
        raise ValueError("src_mask and dst_mask must match records length.")
    excluded = {_norm(s) for s in exclude_subjects}
    kept = [
        rec
        for rec, src_ok, dst_ok in zip(records, src_mask, dst_mask, strict=True)
        if src_ok and not dst_ok and _norm(rec.subject) not in excluded
    ]
    if max_n is not None and len(kept) > max_n:
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(len(kept), size=max_n, replace=False).tolist())
        kept = [kept[i] for i in chosen]
    return kept


def build_fewshot_records(
    dark: Sequence[FactRecord],
    pool: Sequence[FactRecord],
    n_shots: int = 3,
    seed: int = 42,
) -> list[FactRecord | None]:
    """Prefix each fact's prompt with ``n_shots`` solved same-relation examples from ``pool``.

    Examples never share the fact's subject or answer, so the answer cannot be copied.
    Selection is seeded per ``fact_id``, independent of the other facts. Returns ``None``
    where too few examples exist.
    """
    by_relation: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in pool:
        by_relation[rec.relation_id].append(rec)

    out: list[FactRecord | None] = []
    for fact in dark:
        options = [
            ex
            for ex in by_relation.get(fact.relation_id, [])
            if _norm(ex.subject) != _norm(fact.subject)
            and _norm(ex.target_true) != _norm(fact.target_true)
        ]
        if len(options) < n_shots:
            out.append(None)
            continue
        rng = np.random.default_rng([seed, fact.fact_id])
        picks = rng.choice(len(options), size=n_shots, replace=False)
        shots = [options[int(i)].prompt + options[int(i)].target_true for i in picks]
        out.append(replace(fact, prompt="\n".join([*shots, fact.prompt])))
    return out


def answers_by_relation(records: Sequence[FactRecord]) -> dict[str, list[str]]:
    """Distinct answers (case/whitespace-insensitive) per relation, sorted for determinism."""
    seen: dict[str, dict[str, str]] = defaultdict(dict)
    for rec in records:
        seen[rec.relation_id].setdefault(_norm(rec.target_true), rec.target_true)
    return {rel: [answers[k] for k in sorted(answers)] for rel, answers in seen.items()}


def sample_answer_candidates(
    fact: FactRecord,
    answers: dict[str, list[str]],
    n: int = 50,
    seed: int = 42,
) -> list[str]:
    """The correct answer followed by up to ``n - 1`` other answers of the same relation."""
    correct = _norm(fact.target_true)
    distractors = [a for a in answers.get(fact.relation_id, []) if _norm(a) != correct]
    if len(distractors) > n - 1:
        rng = np.random.default_rng([seed, fact.fact_id])
        idx = sorted(rng.choice(len(distractors), size=n - 1, replace=False).tolist())
        distractors = [distractors[i] for i in idx]
    return [fact.target_true, *distractors]


def rank_of_first(scores: Sequence[float]) -> int:
    """1-based rank of ``scores[0]``: one plus the number of strictly higher scores."""
    return 1 + sum(s > scores[0] for s in scores[1:])


def wrong_subject_partner(
    records: Sequence[FactRecord],
    first_token_ids: Sequence[int],
    seed: int = 42,
) -> list[int]:
    """For each fact, a same-relation fact with a different answer and first answer token.

    Returns -1 where no such partner exists. Seeded per index.
    """
    if len(first_token_ids) != len(records):
        raise ValueError("first_token_ids must match records length.")
    by_relation: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_relation[rec.relation_id].append(idx)

    partners: list[int] = []
    for i, rec in enumerate(records):
        options = [
            j
            for j in by_relation[rec.relation_id]
            if j != i
            and _norm(records[j].target_true) != _norm(rec.target_true)
            and first_token_ids[j] != first_token_ids[i]
        ]
        if not options:
            partners.append(-1)
            continue
        rng = np.random.default_rng([seed, i])
        partners.append(int(options[int(rng.integers(0, len(options)))]))
    return partners


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def rate_with_ci(flags: Sequence[bool]) -> dict[str, Any]:
    """Success rate of boolean ``flags`` with a Wilson 95% interval."""
    n = len(flags)
    k = int(sum(bool(f) for f in flags))
    if n == 0:
        return {"acc": None, "k": 0, "n": 0, "ci_low": None, "ci_high": None}
    lo, hi = wilson_interval(k, n)
    return {"acc": k / n, "k": k, "n": n, "ci_low": lo, "ci_high": hi}
