"""Step 6: Unseen-relation holdout — transfer on relations / subject types absent from the fit.

For each direction, scheme (lenient relation-ID folds, strict subject-type folds), repeat and
fold, fit a Procrustes map without the fold's held-out relations ("unseen") and a size-matched
map that includes half of their subjects ("seen"), then evaluate both on the same test pairs.
Keys come from step 2 and layers from step 3; only the recipient model is loaded.
"""

from __future__ import annotations

import argparse
import gc
import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from platos_key.data import FactRecord, build_swap_pairs, load_splits_json
from platos_key.holdout import (
    build_holdout_fold,
    key_sees_relation,
    key_space_metrics,
    load_aligned_keys,
    out_of_span_fraction,
    relation_id_folds,
    subject_type_folds,
    summarize_scheme,
)
from platos_key.modeling import (
    DEFAULT_DONOR_ID,
    DEFAULT_RECIPIENT_ID,
    evaluate_swaps_exact,
    load_model_and_tokenizer,
    target_first_token_id,
)
from platos_key.procrustes import (
    apply_procrustes,
    fit_procrustes,
    fit_shuffled_procrustes,
    random_orthogonal_map,
)

CONDITIONS = ("rotated_unseen", "rotated_seen", "self_swap", "control_random", "control_shuffled")
SCHEMES = ("relation_id", "subject_type")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts-path", type=Path, default=Path("artifacts/shared_facts.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    parser.add_argument("--recipient-id", default=DEFAULT_RECIPIENT_ID)
    parser.add_argument("--schemes", default=",".join(SCHEMES))
    parser.add_argument("--n-folds", type=int, default=5, help="Lenient scheme only.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-pairs", type=int, default=None, help="Cap pairs per fold (smoke).")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    args.schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    unknown = set(args.schemes) - set(SCHEMES)
    if unknown:
        parser.error(f"Unknown scheme(s): {sorted(unknown)}; choose from {SCHEMES}.")
    if args.output is None:
        args.output = args.artifacts_dir / "holdout_results.json"
    return args


def _scheme_folds(
    scheme: str, records: list[FactRecord], n_folds: int
) -> tuple[list[tuple[str, frozenset[str]]], list[str]]:
    if scheme == "relation_id":
        return relation_id_folds(records, n_folds=n_folds), []
    return subject_type_folds(records)


def _fit_maps(src: np.ndarray, dst: np.ndarray, fold: Any, seed: int) -> dict[str, Any]:
    u, s = fold.unseen_fit_idx, fold.seen_fit_idx
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Rank-deficient Procrustes fit")
        unseen = fit_procrustes(src[u], dst[u])
        seen = fit_procrustes(src[s], dst[s])
        shuffled = fit_shuffled_procrustes(src[u], dst[u], seed=seed)
    return {
        "unseen": unseen,
        "seen": seen,
        "shuffled": shuffled,
        "random": random_orthogonal_map(unseen, seed=seed),
    }


def _run_fold(
    *,
    model: Any,
    tok: Any,
    records: list[FactRecord],
    first_ids: list[int],
    src_keys: np.ndarray,
    dst_keys: np.ndarray,
    l_dst: int,
    fold: Any,
    repeat: int,
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    maps = _fit_maps(src_keys, dst_keys, fold, seed)
    test_idx = fold.test_idx
    test_records = [records[i] for i in test_idx]
    src_test, dst_test = src_keys[test_idx], dst_keys[test_idx]

    mapped_unseen = apply_procrustes(maps["unseen"], src_test)
    mapped_seen = apply_procrustes(maps["seen"], src_test)
    key_space = {
        "unseen": key_space_metrics(mapped_unseen, dst_test, maps["unseen"].mu_b),
        "seen": key_space_metrics(mapped_seen, dst_test, maps["seen"].mu_b),
        "out_of_span_unseen": out_of_span_fraction(src_keys[fold.unseen_fit_idx], src_test),
        "out_of_span_seen": out_of_span_fraction(src_keys[fold.seen_fit_idx], src_test),
    }

    pairs = build_swap_pairs(
        test_records, seed=seed, recipient_first_token_ids=[first_ids[i] for i in test_idx]
    )
    if args.limit_pairs is not None:
        pairs = pairs[: args.limit_pairs]

    cond_keys = {
        "rotated_unseen": mapped_unseen,
        "rotated_seen": mapped_seen,
        "self_swap": dst_test,
        "control_random": apply_procrustes(maps["random"], src_test),
        "control_shuffled": apply_procrustes(maps["shuffled"], src_test),
    }
    per_cond: dict[str, list[dict[str, Any]]] = {}
    rates: dict[str, dict[str, float]] = {}
    for cond, keys in cond_keys.items():
        res = evaluate_swaps_exact(
            model,
            tok,
            pairs,
            keys,
            l_dst,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            max_examples=0,
            return_per_pair=True,
        )
        per_cond[cond] = res.get("per_pair", [])
        rates[cond] = {"exact": res["exact_prefix_acc"], "first": res["first_token_acc"]}

    fold_row = {
        "repeat": repeat,
        "fold": fold.name,
        "heldout_relations": sorted(fold.heldout_relations),
        "n_fit": int(len(fold.unseen_fit_idx)),
        "n_h_fit": int(len(fold.seen_heldout_idx)),
        "n_test_facts": int(len(test_idx)),
        "n_test_pairs": len(pairs),
        "rates": rates,
        "key_space": key_space,
    }
    pair_rows = []
    for j, pair in enumerate(pairs):
        donor = test_records[pair.donor_idx]
        pair_rows.append(
            {
                "repeat": repeat,
                "fold": fold.name,
                "relation_id": pair.relation_id,
                "donor_fact_id": donor.fact_id,
                "recipient_fact_id": test_records[pair.recipient_idx].fact_id,
                "key_sees_relation": key_sees_relation(donor),
                "exact": {c: bool(per_cond[c][j]["exact"]) for c in CONDITIONS},
                "first": {c: bool(per_cond[c][j]["first"]) for c in CONDITIONS},
                "generated": {c: per_cond[c][j]["generated"] for c in CONDITIONS},
            }
        )
    return fold_row, pair_rows


def _print_summary(direction: str, scheme: str, summ: dict[str, Any]) -> None:
    cells = "  ".join(
        f"{c}={summ['exact'][c]['rate'] * 100:5.1f}%" for c in CONDITIONS
    )
    r = summ["retention_vs_seen"]
    r_txt = "n/a" if r is None else f"{r:.3f}"
    print(f"  [{direction} | {scheme}] {cells}  R={r_txt}  verdict={summ['verdict']}")


def main() -> None:
    args = parse_args()
    splits = load_splits_json(args.facts_path)
    records = splits["train"] + splits["val"] + splits["test"]
    sizes = {k: len(v) for k, v in splits.items()}
    results = json.loads((args.artifacts_dir / "results.json").read_text(encoding="utf-8"))
    donor_npz = np.load(args.artifacts_dir / "keys_donor.npz")
    recipient_npz = np.load(args.artifacts_dir / "keys_recipient.npz")

    directions = [
        ("donor_to_recipient", args.donor_id, args.recipient_id, donor_npz, recipient_npz),
        ("recipient_to_donor", args.recipient_id, args.donor_id, recipient_npz, donor_npz),
    ]
    rel_counts = Counter(r.relation_id for r in records)
    scheme_folds = {s: _scheme_folds(s, records, args.n_folds) for s in args.schemes}
    for scheme, (_, unmapped) in scheme_folds.items():
        if unmapped:
            print(f"[{scheme}] unmapped: {unmapped} (kept in every fit, never tested)", flush=True)

    config: dict[str, Any] = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "layers": {},
        "folds": {
            s: [
                {"name": name, "relations": sorted(rels), "n_facts": sum(rel_counts[r] for r in rels)}
                for name, rels in folds
            ]
            for s, (folds, _) in scheme_folds.items()
        },
        "unmapped": {s: unmapped for s, (_, unmapped) in scheme_folds.items()},
    }
    summary: dict[str, Any] = {}
    fold_rows: dict[str, Any] = {}
    pair_rows: dict[str, Any] = {}

    for direction, src_id, dst_id, src_npz, dst_npz in directions:
        layers = results[direction]["best_transfer_layers"]
        l_src, l_dst = int(layers["donor_layer"]), int(layers["recipient_layer"])
        config["layers"][direction] = {"src_model": src_id, "dst_model": dst_id,
                                       "src_layer": l_src, "dst_layer": l_dst}
        src_keys = load_aligned_keys(src_npz, sizes, l_src)
        dst_keys = load_aligned_keys(dst_npz, sizes, l_dst)

        print(f"\n=== {src_id} L{l_src} -> {dst_id} L{l_dst} ({direction}) ===", flush=True)
        model, tok = load_model_and_tokenizer(dst_id, device=args.device)
        first_ids = [target_first_token_id(tok, r.target_true) for r in records]
        summary[direction], fold_rows[direction], pair_rows[direction] = {}, {}, {}

        for scheme in args.schemes:
            folds, _ = scheme_folds[scheme]
            s_folds, s_pairs = [], []
            for repeat in range(args.repeats):
                for fold_idx, (name, rels) in enumerate(folds):
                    seed = args.seed + 1000 * repeat + fold_idx
                    fold = build_holdout_fold(records, name, rels, seed)
                    row, prs = _run_fold(
                        model=model, tok=tok, records=records, first_ids=first_ids,
                        src_keys=src_keys, dst_keys=dst_keys, l_dst=l_dst, fold=fold,
                        repeat=repeat, seed=seed, args=args,
                    )
                    s_folds.append(row)
                    s_pairs.extend(prs)
                    print(
                        f"  {scheme} r{repeat} {name}: n_fit={row['n_fit']} "
                        f"pairs={row['n_test_pairs']} "
                        f"unseen={row['rates']['rotated_unseen']['exact'] * 100:.1f}% "
                        f"seen={row['rates']['rotated_seen']['exact'] * 100:.1f}%",
                        flush=True,
                    )
            summary[direction][scheme] = summarize_scheme(s_pairs, CONDITIONS)
            fold_rows[direction][scheme] = s_folds
            pair_rows[direction][scheme] = s_pairs

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "summary": summary, "folds": fold_rows, "pairs": pair_rows}
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ Summary (exact prefix, mean over repeats) ================")
    for direction, by_scheme in summary.items():
        for scheme, summ in by_scheme.items():
            _print_summary(direction, scheme, summ)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
