"""Step 1: Filter CounterFact to facts recalled by both donor and recipient LLMs."""

from __future__ import annotations

import argparse
import gc
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from platos_key.data import (
    FactRecord,
    find_last_subject_token,
    load_counterfact,
    save_splits_json,
    split_by_subject,
)
from platos_key.modeling import (
    DEFAULT_DONOR_ID,
    DEFAULT_RECIPIENT_ID,
    check_recalled_mask,
    load_model_and_tokenizer,
)


def _filter_alignable(records: list[FactRecord], tokenizer) -> list[FactRecord]:
    kept: list[FactRecord] = []
    for rec in records:
        try:
            find_last_subject_token(rec.prompt, rec.subject, tokenizer)
        except ValueError:
            continue
        kept.append(rec)
    return kept


def _drop_singleton_relations(records: list[FactRecord]) -> list[FactRecord]:
    answers_by_rel: dict[str, set[str]] = {}
    for rec in records:
        answers_by_rel.setdefault(rec.relation_id, set()).add(rec.target_true.strip().lower())
    valid_rels = {rel for rel, answers in answers_by_rel.items() if len(answers) >= 2}
    return [rec for rec in records if rec.relation_id in valid_rels]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    parser.add_argument("--recipient-id", default=DEFAULT_RECIPIENT_ID)
    parser.add_argument("--scan-limit", type=int, default=None)
    parser.add_argument("--max-shared", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/shared_facts.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading CounterFact (scan_limit={args.scan_limit})...")
    records = load_counterfact(scan_limit=args.scan_limit)
    print(f"Loaded {len(records)} sanity-filtered CounterFact rows.")

    print(f"Checking donor recall: {args.donor_id}")
    donor_model, donor_tok = load_model_and_tokenizer(args.donor_id, device=args.device)
    records = _filter_alignable(records, donor_tok)
    donor_mask = check_recalled_mask(donor_model, donor_tok, records, batch_size=args.batch_size)
    donor_recalled = [rec for rec, ok in zip(records, donor_mask, strict=True) if ok]
    print(f"Donor recalled: {len(donor_recalled)} / {len(records)}")

    del donor_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Checking recipient recall: {args.recipient_id}")
    rec_model, rec_tok = load_model_and_tokenizer(args.recipient_id, device=args.device)
    donor_recalled = _filter_alignable(donor_recalled, rec_tok)
    rec_mask = check_recalled_mask(rec_model, rec_tok, donor_recalled, batch_size=args.batch_size)
    shared = [rec for rec, ok in zip(donor_recalled, rec_mask, strict=True) if ok]
    print(f"Shared recalled before relation check: {len(shared)}")

    del rec_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    shared = _drop_singleton_relations(shared)
    if len(shared) > args.max_shared:
        rng = np.random.default_rng(args.seed)
        chosen = sorted(rng.choice(len(shared), size=args.max_shared, replace=False).tolist())
        shared = [shared[i] for i in chosen]
        shared = _drop_singleton_relations(shared)

    splits = split_by_subject(shared, seed=args.seed)
    save_splits_json(splits, args.output)

    rel_counts = Counter(rec.relation_id for rec in shared)
    print(f"Saved {len(shared)} shared facts across {len(rel_counts)} relations to {args.output}")
    for split_name, recs in splits.items():
        n_subj = len({r.subject.strip().lower() for r in recs})
        print(f"  {split_name:>5}: {len(recs):4d} facts ({n_subj} unique subjects)")


if __name__ == "__main__":
    main()
