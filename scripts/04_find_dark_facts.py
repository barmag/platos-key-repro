"""Step 4: Find dark-memory candidates, facts one model recalls and the other misses.

Runs a full greedy recall pass of both models over CounterFact (the same check as step 1).
For each direction src -> dst it keeps facts src recalls and dst misses whose subject is
disjoint from the shared train/val splits used to fit and select the Procrustes map.
"""

from __future__ import annotations

import argparse
import gc
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from platos_key.dark import select_dark_candidates
from platos_key.data import (
    filter_alignable,
    load_counterfact,
    load_counterfact_paraphrases,
    load_splits_json,
    save_dark_facts_json,
)
from platos_key.modeling import (
    DEFAULT_DONOR_ID,
    DEFAULT_RECIPIENT_ID,
    check_recalled_mask,
    load_model_and_tokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts-path", type=Path, default=Path("artifacts/shared_facts.json"))
    parser.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    parser.add_argument("--recipient-id", default=DEFAULT_RECIPIENT_ID)
    parser.add_argument("--scan-limit", type=int, default=None)
    parser.add_argument("--max-dark", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="Defaults to <facts-path dir>/dark_facts.json"
    )
    return parser.parse_args()


def _recall_mask(model_id: str, records, batch_size: int, device: str | None) -> list[bool]:
    print(f"Checking recall: {model_id}")
    model, tokenizer = load_model_and_tokenizer(model_id, device=device)
    mask = check_recalled_mask(model, tokenizer, records, batch_size=batch_size)
    print(f"  recalled {sum(mask)} / {len(records)}")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return mask


def main() -> None:
    args = parse_args()
    output = args.output or args.facts_path.parent / "dark_facts.json"

    splits = load_splits_json(args.facts_path)
    fit_subjects = {r.subject.strip().lower() for s in ("train", "val") for r in splits[s]}
    shared_ids = {r.fact_id for recs in splits.values() for r in recs}

    print(f"Loading CounterFact (scan_limit={args.scan_limit})...")
    records = load_counterfact(scan_limit=args.scan_limit)
    for model_id in (args.donor_id, args.recipient_id):
        records = filter_alignable(records, AutoTokenizer.from_pretrained(model_id, use_fast=True))
    print(f"{len(records)} facts alignable in both tokenizers.")

    donor_mask = _recall_mask(args.donor_id, records, args.batch_size, args.device)
    recipient_mask = _recall_mask(args.recipient_id, records, args.batch_size, args.device)

    both_ids = {
        r.fact_id for r, d, q in zip(records, donor_mask, recipient_mask, strict=True) if d and q
    }
    overlap = len(both_ids & shared_ids)
    print(
        f"Both recall {len(both_ids)} facts; {overlap} of the {len(shared_ids)} step-1 shared "
        f"facts are among them."
    )

    candidates = {
        "donor_to_recipient": select_dark_candidates(
            records, donor_mask, recipient_mask, fit_subjects, args.max_dark, args.seed
        ),
        "recipient_to_donor": select_dark_candidates(
            records, recipient_mask, donor_mask, fit_subjects, args.max_dark, args.seed
        ),
    }
    uncapped = {
        "donor_to_recipient": len(
            select_dark_candidates(records, donor_mask, recipient_mask, fit_subjects, None, 0)
        ),
        "recipient_to_donor": len(
            select_dark_candidates(records, recipient_mask, donor_mask, fit_subjects, None, 0)
        ),
    }
    raw_misses = {
        "donor_to_recipient": sum(d and not q for d, q in zip(donor_mask, recipient_mask, strict=True)),
        "recipient_to_donor": sum(q and not d for d, q in zip(donor_mask, recipient_mask, strict=True)),
    }

    print("Loading paraphrases from azhx/counterfact...")
    index = load_counterfact_paraphrases()
    paraphrases: dict[int, list[str]] = {}
    for recs in candidates.values():
        for rec in recs:
            prompts = index.lookup(rec)
            if prompts:
                paraphrases[rec.fact_id] = prompts

    summary = {
        "donor_model": args.donor_id,
        "recipient_model": args.recipient_id,
        "n_alignable": len(records),
        "n_donor_recalled": int(sum(donor_mask)),
        "n_recipient_recalled": int(sum(recipient_mask)),
        "n_both_recalled": len(both_ids),
        "n_shared_step1": len(shared_ids),
        "n_shared_step1_in_both": overlap,
        "max_dark": args.max_dark,
        "directions": {
            d: {
                "n_misses": int(raw_misses[d]),
                "n_subject_disjoint": int(uncapped[d]),
                "n_candidates": len(recs),
                "n_with_paraphrases": sum(r.fact_id in paraphrases for r in recs),
                "relations": dict(Counter(r.relation_id for r in recs).most_common()),
            }
            for d, recs in candidates.items()
        },
    }
    save_dark_facts_json(output, candidates, paraphrases, summary)

    print(f"Saved {output}")
    for d, info in summary["directions"].items():
        print(
            f"  {d}: misses={info['n_misses']} subject-disjoint={info['n_subject_disjoint']} "
            f"candidates={info['n_candidates']} with_paraphrases={info['n_with_paraphrases']}"
        )


if __name__ == "__main__":
    main()
