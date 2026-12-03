"""Step 5: Qualify dark-memory candidates and test whether a rotated donor key recovers them.

For each direction src -> dst, using the layers step 3 picked on shared validation facts:

1. Qualification (dst model): a miss is a dark memory if dst answers it with in-context
   examples, under a paraphrase, or ranks the answer first among same-relation answers.
2. Swaps on each fact's own prompt at dst's last subject token: the rotated src key, dst's
   own key (= no swap), random/shuffled rotations, and a rotated key of a wrong subject.

Writes ``dark_results.json`` (aggregates + per-fact rows) and ``dark_keys.npz`` (swap keys
for the notebook's live demo).
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from platos_key.dark import (
    answers_by_relation,
    build_fewshot_records,
    rate_with_ci,
    sample_answer_candidates,
    wrong_subject_partner,
)
from platos_key.data import (
    FactRecord,
    SwapPair,
    load_counterfact,
    load_dark_facts_json,
    load_splits_json,
)
from platos_key.modeling import (
    DEFAULT_DONOR_ID,
    DEFAULT_RECIPIENT_ID,
    check_recalled_mask,
    describe_text_arch,
    evaluate_swaps_exact,
    extract_subject_keys,
    load_model_and_tokenizer,
    rank_correct_answer,
    target_first_token_id,
)
from platos_key.procrustes import (
    apply_procrustes,
    fit_procrustes,
    fit_shuffled_procrustes,
    random_orthogonal_map,
)

CONDITIONS = (
    "rotated",
    "recipient_own_key",
    "control_random",
    "control_shuffled",
    "control_wrong_subject",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--facts-path", type=Path, default=None)
    parser.add_argument("--dark-facts-path", type=Path, default=None)
    parser.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    parser.add_argument("--recipient-id", default=DEFAULT_RECIPIENT_ID)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rank-batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--n-shots", type=int, default=3)
    parser.add_argument("--n-rank-candidates", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _free(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _masked_recall(model, tok, recs: list[FactRecord | None], batch_size: int) -> list[bool]:
    """Recall check on the non-None records; None counts as a failure."""
    idx = [i for i, r in enumerate(recs) if r is not None]
    mask = check_recalled_mask(model, tok, [recs[i] for i in idx], batch_size=batch_size)
    out = [False] * len(recs)
    for i, ok in zip(idx, mask, strict=True):
        out[i] = ok
    return out


def _paraphrase_pass(
    model, tok, dark: list[FactRecord], paraphrases: dict[int, list[str]], batch_size: int
) -> list[bool]:
    owners: list[int] = []
    variants: list[FactRecord] = []
    for i, rec in enumerate(dark):
        for prompt in paraphrases.get(rec.fact_id, []):
            owners.append(i)
            variants.append(replace(rec, prompt=prompt))
    mask = check_recalled_mask(model, tok, variants, batch_size=batch_size)
    out = [False] * len(dark)
    for owner, ok in zip(owners, mask, strict=True):
        out[owner] = out[owner] or ok
    return out


def _evaluate_direction(
    direction_key: str,
    src_id: str,
    dst_id: str,
    src_npz: Any,
    dst_npz: Any,
    step3: dict[str, Any],
    splits: dict[str, list[FactRecord]],
    dark: list[FactRecord],
    paraphrases: dict[int, list[str]],
    answers: dict[str, list[str]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    l_src = int(step3["best_transfer_layers"]["donor_layer"])
    l_dst = int(step3["best_transfer_layers"]["recipient_layer"])
    print(f"\n=== Dark memories: {src_id} L{l_src} -> {dst_id} L{l_dst} ({direction_key}) ===")
    print(f"  {len(dark)} candidates")

    src_model, src_tok = load_model_and_tokenizer(src_id, device=args.device)
    src_keys = extract_subject_keys(src_model, src_tok, dark, [l_src], batch_size=args.batch_size)[
        l_src
    ]
    _free(src_model)

    dst_model, dst_tok = load_model_and_tokenizer(dst_id, device=args.device)
    arch = describe_text_arch(dst_model.config)
    own_keys = extract_subject_keys(dst_model, dst_tok, dark, [l_dst], batch_size=args.batch_size)[
        l_dst
    ]

    print("  Qualification: few-shot...")
    fewshot_recs = build_fewshot_records(dark, splits["train"], n_shots=args.n_shots, seed=args.seed)
    fewshot_pass = _masked_recall(dst_model, dst_tok, fewshot_recs, args.batch_size)
    print("  Qualification: paraphrase...")
    para_pass = _paraphrase_pass(dst_model, dst_tok, dark, paraphrases, args.batch_size)
    print("  Qualification: rank among same-relation answers...")
    cand_lists = [
        sample_answer_candidates(r, answers, n=args.n_rank_candidates, seed=args.seed) for r in dark
    ]
    ranks = rank_correct_answer(
        dst_model, dst_tok, dark, cand_lists, batch_size=args.rank_batch_size
    )
    rank_pass = [r == 1 for r in ranks]
    qualified = [a or b or c for a, b, c in zip(fewshot_pass, para_pass, rank_pass, strict=True)]

    pmap = fit_procrustes(src_npz[f"train_L{l_src}"], dst_npz[f"train_L{l_dst}"])
    pmap_random = random_orthogonal_map(pmap, seed=args.seed)
    pmap_shuffled = fit_shuffled_procrustes(
        src_npz[f"train_L{l_src}"], dst_npz[f"train_L{l_dst}"], seed=args.seed
    )
    rotated = apply_procrustes(pmap, src_keys).astype(np.float32)
    keys = {
        "rotated": rotated,
        "recipient_own_key": own_keys.astype(np.float32),
        "control_random": apply_procrustes(pmap_random, src_keys).astype(np.float32),
        "control_shuffled": apply_procrustes(pmap_shuffled, src_keys).astype(np.float32),
    }

    first_ids = [target_first_token_id(dst_tok, r.target_true) for r in dark]
    partners = wrong_subject_partner(dark, first_ids, seed=args.seed)
    wrong_keys = np.zeros_like(rotated)
    for i, j in enumerate(partners):
        if j >= 0:
            wrong_keys[i] = rotated[j]
    keys["control_wrong_subject"] = wrong_keys

    pairs = [
        SwapPair(i, i, r.relation_id, r.subject, r.target_true, r.subject, r.target_true, r.prompt)
        for i, r in enumerate(dark)
    ]
    wrong_idx = [i for i, j in enumerate(partners) if j >= 0]

    per_fact: dict[str, list[dict[str, Any] | None]] = {}
    for cond in CONDITIONS:
        idx = wrong_idx if cond == "control_wrong_subject" else list(range(len(dark)))
        res = evaluate_swaps_exact(
            dst_model,
            dst_tok,
            [pairs[i] for i in idx],
            keys[cond],
            l_dst,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            max_examples=0,
            return_per_pair=True,
        )
        column: list[dict[str, Any] | None] = [None] * len(dark)
        for i, entry in zip(idx, res.get("per_pair", []), strict=True):
            column[i] = entry
        per_fact[cond] = column
        print(f"  {cond:<24} exact={res['exact_prefix_acc'] * 100:5.1f}% (n={res['n_pairs']})")
    _free(dst_model)

    groups = {
        "all": [True] * len(dark),
        "qualified": qualified,
        "unqualified": [not q for q in qualified],
    }
    metrics: dict[str, dict[str, Any]] = {}
    for cond in CONDITIONS:
        metrics[cond] = {}
        for gname, gmask in groups.items():
            cells = [c for c, keep in zip(per_fact[cond], gmask, strict=True) if keep and c]
            metrics[cond][gname] = {
                "exact": rate_with_ci([c["exact"] for c in cells]),
                "first_token": rate_with_ci([c["first"] for c in cells]),
            }

    rows = []
    for i, rec in enumerate(dark):
        rows.append(
            {
                "fact_id": rec.fact_id,
                "relation_id": rec.relation_id,
                "relation": rec.relation,
                "subject": rec.subject.strip(),
                "prompt": rec.prompt,
                "target": rec.target_true.strip(),
                "fewshot_available": fewshot_recs[i] is not None,
                "fewshot_pass": fewshot_pass[i],
                "n_paraphrases": len(paraphrases.get(rec.fact_id, [])),
                "paraphrase_pass": para_pass[i],
                "rank": int(ranks[i]),
                "n_rank_candidates": len(cand_lists[i]),
                "rank_pass": rank_pass[i],
                "qualified": qualified[i],
                "wrong_partner_fact_id": dark[partners[i]].fact_id if partners[i] >= 0 else None,
                "swaps": {cond: per_fact[cond][i] for cond in CONDITIONS},
            }
        )

    n = len(dark)
    summary = {
        "donor_model": src_id,
        "recipient_model": dst_id,
        "donor_layer": l_src,
        "recipient_layer": l_dst,
        "recipient_arch": arch,
        "n_candidates": n,
        "qualification": {
            "fewshot": rate_with_ci(fewshot_pass),
            "fewshot_available": int(sum(r is not None for r in fewshot_recs)),
            "paraphrase": rate_with_ci(para_pass),
            "paraphrase_available": int(sum(rec.fact_id in paraphrases for rec in dark)),
            "rank": rate_with_ci(rank_pass),
            "any": rate_with_ci(qualified),
        },
        "n_wrong_subject_pairs": len(wrong_idx),
        "metrics": metrics,
        "shared_test_reference": {
            "rotated_best": step3["metrics"]["rotated_best"]["exact_prefix_acc"],
            "self_swap": step3["metrics"]["self_swap"]["exact_prefix_acc"],
        },
        "facts": rows,
    }
    npz = {
        f"{direction_key}_fact_ids": np.array([r.fact_id for r in dark], dtype=np.int64),
        f"{direction_key}_dst_layer": np.array(l_dst, dtype=np.int32),
        f"{direction_key}_wrong_partner": np.array(partners, dtype=np.int64),
        **{f"{direction_key}_{cond}": arr for cond, arr in keys.items()},
    }
    return summary, npz


def _pct(cell: dict[str, Any]) -> str:
    if cell["acc"] is None:
        return "   n/a"
    return f"{cell['acc'] * 100:5.1f}% [{cell['ci_low'] * 100:4.1f}-{cell['ci_high'] * 100:4.1f}]"


def main() -> None:
    args = parse_args()
    facts_path = args.facts_path or args.artifacts_dir / "shared_facts.json"
    dark_path = args.dark_facts_path or args.artifacts_dir / "dark_facts.json"

    splits = load_splits_json(facts_path)
    dark_data = load_dark_facts_json(dark_path)
    step3 = json.loads((args.artifacts_dir / "results.json").read_text(encoding="utf-8"))
    donor_npz = np.load(args.artifacts_dir / "keys_donor.npz")
    recipient_npz = np.load(args.artifacts_dir / "keys_recipient.npz")
    answers = answers_by_relation(load_counterfact())

    directions = [
        ("donor_to_recipient", args.donor_id, args.recipient_id, donor_npz, recipient_npz),
        ("recipient_to_donor", args.recipient_id, args.donor_id, recipient_npz, donor_npz),
    ]
    results: dict[str, Any] = {"dark_facts_summary": dark_data["summary"]}
    all_keys: dict[str, np.ndarray] = {}
    for dir_key, src_id, dst_id, src_npz, dst_npz in directions:
        if step3[dir_key]["donor_model"] != src_id:
            raise ValueError(
                f"results.json {dir_key} donor is {step3[dir_key]['donor_model']}, expected {src_id}"
            )
        summary, npz = _evaluate_direction(
            dir_key,
            src_id,
            dst_id,
            src_npz,
            dst_npz,
            step3[dir_key],
            splits,
            dark_data["candidates"][dir_key],
            dark_data["paraphrases"],
            answers,
            args,
        )
        results[dir_key] = summary
        all_keys.update(npz)

    out_json = args.artifacts_dir / "dark_results.json"
    out_npz = args.artifacts_dir / "dark_keys.npz"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez(out_npz, **all_keys)
    print(f"\nSaved {out_json} and {out_npz}")

    print("\n================ Dark-memory summary ================")
    for dir_key, _, _, _, _ in directions:
        res = results[dir_key]
        q = res["qualification"]
        print(f"\n[{dir_key}] {res['donor_model']} -> {res['recipient_model']}")
        print(
            f"  candidates={res['n_candidates']}  qualified={_pct(q['any'])}  "
            f"(few-shot {_pct(q['fewshot'])}, paraphrase {_pct(q['paraphrase'])}, "
            f"rank {_pct(q['rank'])})"
        )
        print(f"  {'condition':<24} {'qualified':>22} {'unqualified':>22} {'all':>22}")
        for cond in CONDITIONS:
            m = res["metrics"][cond]
            print(
                f"  {cond:<24} {_pct(m['qualified']['exact']):>22} "
                f"{_pct(m['unqualified']['exact']):>22} {_pct(m['all']['exact']):>22}"
            )
        wins = [f for f in res["facts"] if f["swaps"]["rotated"]["exact"]][:3]
        for f in wins:
            print(
                f"    {f['prompt']!r} -> {f['swaps']['rotated']['generated']!r} "
                f"[target={f['target']}, own key: {f['swaps']['recipient_own_key']['generated']!r}, "
                f"qualified={f['qualified']}]"
            )


if __name__ == "__main__":
    main()
