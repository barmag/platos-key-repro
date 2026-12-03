"""CounterFact dataset loading, subject-token alignment, and swap-pair construction."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset


@dataclass(frozen=True)
class FactRecord:
    """Single factual recall prompt from CounterFact."""

    fact_id: int
    relation_id: str
    relation: str
    subject: str
    prompt: str
    target_true: str


@dataclass(frozen=True)
class SwapPair:
    """Donor-recipient counterfactual key-swap evaluation pair within one relation."""

    donor_idx: int
    recipient_idx: int
    relation_id: str
    donor_subject: str
    donor_target: str
    recipient_subject: str
    recipient_target: str
    recipient_prompt: str


def load_counterfact(scan_limit: int | None = None) -> list[FactRecord]:
    """Load and sanity-filter ``NeelNanda/counterfact-tracing`` records."""
    dataset = load_dataset("NeelNanda/counterfact-tracing", split="train")
    records: list[FactRecord] = []

    for idx, row in enumerate(dataset):
        if scan_limit is not None and idx >= scan_limit:
            break
        subject = str(row["subject"])
        subj_clean = subject.strip()
        prompt = str(row["prompt"])
        target_true = str(row["target_true"])

        if not subj_clean or not target_true.strip():
            continue
        if subj_clean not in prompt or len(prompt.strip()) <= len(subj_clean):
            continue

        records.append(
            FactRecord(
                fact_id=idx,
                relation_id=str(row["relation_id"]),
                relation=str(row["relation"]),
                subject=subject,
                prompt=prompt,
                target_true=target_true,
            )
        )
    return records


def find_last_subject_token(prompt: str, subject: str, tokenizer: Any) -> int:
    """Return the token index of the last token overlapping ``subject.strip()`` in ``prompt``."""
    subj = subject.strip()
    if not subj:
        raise ValueError("Subject must be non-empty.")

    start = prompt.find(subj)
    if start == -1:
        raise ValueError(f"Subject {subj!r} not found in prompt {prompt!r}.")
    end = start + len(subj)

    encoded = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    if offsets and isinstance(offsets[0], list):
        offsets = offsets[0]

    matching_indices = [
        idx
        for idx, (tok_start, tok_end) in enumerate(offsets)
        if tok_start != tok_end and tok_start < end and tok_end > start
    ]
    if not matching_indices:
        raise ValueError(
            f"No non-special tokens overlapped subject {subj!r} [{start}:{end}] in {prompt!r}."
        )
    return int(matching_indices[-1])


def filter_alignable(records: list[FactRecord], tokenizer: Any) -> list[FactRecord]:
    """Keep records whose subject maps to at least one prompt token under ``tokenizer``."""
    kept: list[FactRecord] = []
    for rec in records:
        try:
            find_last_subject_token(rec.prompt, rec.subject, tokenizer)
        except ValueError:
            continue
        kept.append(rec)
    return kept


def split_by_subject(
    records: list[FactRecord],
    train_frac: float = 0.75,
    val_frac: float = 0.10,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, list[FactRecord]]:
    """Partition records into train/val/test with zero subject overlap across splits."""
    total_frac = train_frac + val_frac + test_frac
    if not np.isclose(total_frac, 1.0, atol=1e-6):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_frac}.")
    if not records:
        return {"train": [], "val": [], "test": []}

    by_subject: dict[str, list[FactRecord]] = defaultdict(list)
    for rec in records:
        by_subject[rec.subject.strip().lower()].append(rec)

    unique_subjects = sorted(by_subject.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_subjects))
    shuffled_subjects = [unique_subjects[i] for i in perm]

    n_subj = len(shuffled_subjects)
    n_train = int(round(n_subj * train_frac))
    n_val = int(round(n_subj * val_frac))
    if n_subj >= 3:
        n_train = max(1, min(n_train, n_subj - 2))
        n_val = max(1, min(n_val, n_subj - n_train - 1))

    train_subjects = shuffled_subjects[:n_train]
    val_subjects = shuffled_subjects[n_train : n_train + n_val]
    test_subjects = shuffled_subjects[n_train + n_val :]

    return {
        "train": [rec for s in train_subjects for rec in by_subject[s]],
        "val": [rec for s in val_subjects for rec in by_subject[s]],
        "test": [rec for s in test_subjects for rec in by_subject[s]],
    }


def build_swap_pairs(
    records: list[FactRecord],
    seed: int = 42,
    recipient_first_token_ids: list[int] | None = None,
) -> list[SwapPair]:
    """Pair each donor fact with a same-relation recipient fact having a distinct answer."""
    if recipient_first_token_ids is not None and len(recipient_first_token_ids) != len(records):
        raise ValueError("recipient_first_token_ids length must match records length.")

    by_relation: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_relation[rec.relation_id].append(idx)

    rng = np.random.default_rng(seed)
    pairs: list[SwapPair] = []

    for relation_id in sorted(by_relation.keys()):
        rel_indices = by_relation[relation_id]
        for donor_idx in rel_indices:
            donor = records[donor_idx]
            donor_ans = donor.target_true.strip().lower()
            candidates = [
                rec_idx
                for rec_idx in rel_indices
                if rec_idx != donor_idx
                and records[rec_idx].target_true.strip().lower() != donor_ans
                and (
                    recipient_first_token_ids is None
                    or recipient_first_token_ids[rec_idx] != recipient_first_token_ids[donor_idx]
                )
            ]
            if not candidates:
                continue
            recipient_idx = int(candidates[int(rng.integers(0, len(candidates)))])
            recipient = records[recipient_idx]
            pairs.append(
                SwapPair(
                    donor_idx=donor_idx,
                    recipient_idx=recipient_idx,
                    relation_id=relation_id,
                    donor_subject=donor.subject,
                    donor_target=donor.target_true,
                    recipient_subject=recipient.subject,
                    recipient_target=recipient.target_true,
                    recipient_prompt=recipient.prompt,
                )
            )
    return pairs


def save_splits_json(splits: dict[str, list[FactRecord]], path: Path) -> None:
    """Persist train/val/test FactRecord splits as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {split: [asdict(rec) for rec in recs] for split, recs in splits.items()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_splits_json(path: Path) -> dict[str, list[FactRecord]]:
    """Load train/val/test FactRecord splits from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        split: [FactRecord(**item) for item in items]
        for split, items in raw.items()
    }


def _fact_key(subject: str, relation_id: str, target: str) -> tuple[str, str, str]:
    return (subject.strip().lower(), relation_id, target.strip().lower())


@dataclass
class ParaphraseIndex:
    """Paraphrase prompts from the original CounterFact, keyed by (subject, relation, answer)."""

    table: dict[tuple[str, str, str], list[str]]

    def lookup(self, rec: FactRecord) -> list[str]:
        return list(self.table.get(_fact_key(rec.subject, rec.relation_id, rec.target_true), []))


def build_paraphrase_index(rows: Any) -> ParaphraseIndex:
    """Index ``azhx/counterfact``-style rows (``requested_rewrite`` + ``paraphrase_prompts``)."""
    table: dict[tuple[str, str, str], list[str]] = {}
    for row in rows:
        rw = row["requested_rewrite"]
        key = _fact_key(str(rw["subject"]), str(rw["relation_id"]), str(rw["target_true"]["str"]))
        table.setdefault(key, []).extend(str(p) for p in row["paraphrase_prompts"])
    return ParaphraseIndex(table)


def load_counterfact_paraphrases() -> ParaphraseIndex:
    """Load paraphrase prompts from the original CounterFact release (train + test splits)."""
    dataset = load_dataset("azhx/counterfact")
    rows = [row for split in ("train", "test") for row in dataset[split]]
    return build_paraphrase_index(rows)


def save_dark_facts_json(
    path: Path,
    candidates: dict[str, list[FactRecord]],
    paraphrases: dict[int, list[str]],
    summary: dict[str, Any],
) -> None:
    """Persist per-direction dark-memory candidates, their paraphrases, and a summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary,
        "candidates": {d: [asdict(r) for r in recs] for d, recs in candidates.items()},
        "paraphrases": {str(fid): prompts for fid, prompts in paraphrases.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_dark_facts_json(path: Path) -> dict[str, Any]:
    """Load the output of :func:`save_dark_facts_json`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "summary": raw["summary"],
        "candidates": {
            d: [FactRecord(**item) for item in items] for d, items in raw["candidates"].items()
        },
        "paraphrases": {int(fid): prompts for fid, prompts in raw["paraphrases"].items()},
    }
