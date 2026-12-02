"""Step 3: Bidirectional Procrustes & mKNN layer sweeps and held-out test evaluations."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from platos_key.data import build_swap_pairs, load_splits_json
from platos_key.mknn import compute_mknn_matrix
from platos_key.modeling import (
    DEFAULT_DONOR_ID,
    DEFAULT_RECIPIENT_ID,
    collect_subject_routing,
    describe_text_arch,
    evaluate_swaps_exact,
    evaluate_swaps_fast,
    load_model_and_tokenizer,
    mean_topk_jaccard,
    target_first_token_id,
)
from platos_key.procrustes import (
    apply_procrustes,
    fit_procrustes,
    fit_shuffled_procrustes,
    random_orthogonal_map,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts-path", type=Path, default=Path("artifacts/shared_facts.json"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    parser.add_argument("--recipient-id", default=DEFAULT_RECIPIENT_ID)
    parser.add_argument("--mknn-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _evaluate_direction(
    direction_key: str,
    src_model_id: str,
    dst_model_id: str,
    src_npz: Any,
    dst_npz: Any,
    splits: dict,
    mknn_k: int,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    device: str | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    src_layers = [int(x) for x in src_npz["layers"]]
    dst_layers = [int(x) for x in dst_npz["layers"]]
    src_num_layers = int(src_npz["num_layers"])
    dst_num_layers = int(dst_npz["num_layers"])

    print(f"\n=== Direction: {src_model_id} -> {dst_model_id} ({direction_key}) ===")
    dst_model, dst_tok = load_model_and_tokenizer(dst_model_id, device=device)
    arch = describe_text_arch(dst_model.config)
    print(
        f"  Recipient arch: PLE={arch['has_ple']} MoE={arch['has_moe']} "
        f"kv_dead_from_layer={arch['kv_dead_from_layer']}"
    )

    val_first_ids = [target_first_token_id(dst_tok, r.target_true) for r in splits["val"]]
    test_first_ids = [target_first_token_id(dst_tok, r.target_true) for r in splits["test"]]
    val_pairs = build_swap_pairs(
        splits["val"], seed=seed, recipient_first_token_ids=val_first_ids
    )
    test_pairs = build_swap_pairs(
        splits["test"], seed=seed + 1, recipient_first_token_ids=test_first_ids
    )
    print(f"  Swap pairs: val={len(val_pairs)}, test={len(test_pairs)}")

    val_src = {layer: src_npz[f"val_L{layer}"] for layer in src_layers}
    val_dst = {layer: dst_npz[f"val_L{layer}"] for layer in dst_layers}
    mknn_mat = compute_mknn_matrix(
        val_src, val_dst, src_layers, dst_layers, k=min(mknn_k, len(splits["val"]) - 1)
    )

    transfer_mat = np.zeros((len(src_layers), len(dst_layers)), dtype=np.float64)
    for i, l_src in enumerate(tqdm(src_layers, desc="Layer sweep")):
        train_src = src_npz[f"train_L{l_src}"]
        for j, l_dst in enumerate(dst_layers):
            pmap = fit_procrustes(train_src, dst_npz[f"train_L{l_dst}"], fast_svd=True)
            mapped_val = apply_procrustes(pmap, val_src[l_src])
            transfer_mat[i, j] = evaluate_swaps_fast(
                dst_model, dst_tok, val_pairs, mapped_val, l_dst, batch_size=batch_size
            )

    best_i, best_j = np.unravel_index(int(np.argmax(transfer_mat)), transfer_mat.shape)
    mknn_i, mknn_j = np.unravel_index(int(np.argmax(mknn_mat)), mknn_mat.shape)

    l_src_best, l_dst_best = src_layers[best_i], dst_layers[best_j]
    l_src_mknn, l_dst_mknn = src_layers[mknn_i], dst_layers[mknn_j]

    pmap_best = fit_procrustes(src_npz[f"train_L{l_src_best}"], dst_npz[f"train_L{l_dst_best}"])
    pmap_mknn = fit_procrustes(src_npz[f"train_L{l_src_mknn}"], dst_npz[f"train_L{l_dst_mknn}"])
    pmap_random = random_orthogonal_map(pmap_best, seed=seed)
    pmap_shuffled = fit_shuffled_procrustes(
        src_npz[f"train_L{l_src_best}"], dst_npz[f"train_L{l_dst_best}"], seed=seed
    )

    test_src_best = src_npz[f"test_L{l_src_best}"]
    test_src_mknn = src_npz[f"test_L{l_src_mknn}"]
    test_dst_best = dst_npz[f"test_L{l_dst_best}"]

    mapped_best = apply_procrustes(pmap_best, test_src_best)
    mapped_random = apply_procrustes(pmap_random, test_src_best)
    mapped_shuffled = apply_procrustes(pmap_shuffled, test_src_best)

    # name -> (mapped keys, recipient layer, mask PLE at swapped position downstream)
    eval_conditions: dict[str, tuple[np.ndarray, int, bool]] = {
        "rotated_best": (mapped_best, l_dst_best, False),
        "self_swap": (test_dst_best, l_dst_best, False),
        "rotated_mknn": (apply_procrustes(pmap_mknn, test_src_mknn), l_dst_mknn, False),
        "control_random": (mapped_random, l_dst_best, False),
        "control_shuffled": (mapped_shuffled, l_dst_best, False),
    }
    if arch["has_ple"]:
        eval_conditions["rotated_best_ple_masked"] = (mapped_best, l_dst_best, True)
        eval_conditions["self_swap_ple_masked"] = (test_dst_best, l_dst_best, True)

    metrics: dict[str, Any] = {}
    for cond_name, (mapped_keys, target_layer, mask_ple) in eval_conditions.items():
        res = evaluate_swaps_exact(
            dst_model,
            dst_tok,
            test_pairs,
            mapped_keys,
            target_layer,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            max_examples=25 if cond_name == "rotated_best" else 5,
            mask_ple=mask_ple,
        )
        metrics[cond_name] = res

    routing: dict[str, float] | None = None
    if arch["has_moe"]:
        print("  Collecting MoE routing at swapped subject position...")
        route_inputs = {
            "self_swap": test_dst_best,
            "rotated_best": mapped_best,
            "control_random": mapped_random,
            "control_shuffled": mapped_shuffled,
            "no_swap": None,
        }
        routes = {
            name: collect_subject_routing(
                dst_model, dst_tok, test_pairs, keys, l_dst_best, batch_size=batch_size
            )
            for name, keys in route_inputs.items()
        }
        routing = {
            name: mean_topk_jaccard(routes[name], routes["self_swap"])
            for name in route_inputs
            if name != "self_swap"
        }
        routing["n_moe_layers_after_swap"] = int(routes["self_swap"].shape[1])

    del dst_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    self_exact = metrics["self_swap"]["exact_prefix_acc"]
    rot_exact = metrics["rotated_best"]["exact_prefix_acc"]
    retention = (rot_exact / self_exact) if self_exact > 0 else 0.0

    summary = {
        "donor_model": src_model_id,
        "recipient_model": dst_model_id,
        "n_train": len(splits["train"]),
        "n_val_pairs": len(val_pairs),
        "n_test_pairs": len(test_pairs),
        "best_transfer_layers": {
            "donor_layer": l_src_best,
            "recipient_layer": l_dst_best,
            "donor_depth_pct": round(100.0 * (l_src_best + 1) / src_num_layers, 1),
            "recipient_depth_pct": round(100.0 * (l_dst_best + 1) / dst_num_layers, 1),
            "val_first_token_acc": float(transfer_mat[best_i, best_j]),
        },
        "best_mknn_layers": {
            "donor_layer": l_src_mknn,
            "recipient_layer": l_dst_mknn,
            "donor_depth_pct": round(100.0 * (l_src_mknn + 1) / src_num_layers, 1),
            "recipient_depth_pct": round(100.0 * (l_dst_mknn + 1) / dst_num_layers, 1),
            "val_mknn": float(mknn_mat[mknn_i, mknn_j]),
        },
        "retention_vs_self_swap": retention,
        "recipient_arch": arch,
        "metrics": metrics,
    }
    if routing is not None:
        summary["routing_jaccard_vs_self_swap"] = routing
    heatmap_arrays = {
        f"{direction_key}_src_layers": np.array(src_layers, dtype=np.int32),
        f"{direction_key}_dst_layers": np.array(dst_layers, dtype=np.int32),
        f"{direction_key}_src_num_layers": np.array(src_num_layers, dtype=np.int32),
        f"{direction_key}_dst_num_layers": np.array(dst_num_layers, dtype=np.int32),
        f"{direction_key}_transfer_mat": transfer_mat,
        f"{direction_key}_mknn_mat": mknn_mat,
        f"{direction_key}_dst_kv_dead_from": np.array(
            -1 if arch["kv_dead_from_layer"] is None else arch["kv_dead_from_layer"],
            dtype=np.int32,
        ),
    }
    return summary, heatmap_arrays


def main() -> None:
    args = parse_args()
    splits = load_splits_json(args.facts_path)
    donor_npz = np.load(args.artifacts_dir / "keys_donor.npz")
    recipient_npz = np.load(args.artifacts_dir / "keys_recipient.npz")

    directions = [
        ("donor_to_recipient", args.donor_id, args.recipient_id, donor_npz, recipient_npz),
        ("recipient_to_donor", args.recipient_id, args.donor_id, recipient_npz, donor_npz),
    ]

    all_results: dict[str, Any] = {}
    all_heatmaps: dict[str, np.ndarray] = {}

    for dir_key, src_id, dst_id, src_arrs, dst_arrs in directions:
        summary, heatmaps = _evaluate_direction(
            direction_key=dir_key,
            src_model_id=src_id,
            dst_model_id=dst_id,
            src_npz=src_arrs,
            dst_npz=dst_arrs,
            splits=splits,
            mknn_k=args.mknn_k,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            device=args.device,
        )
        all_results[dir_key] = summary
        all_heatmaps.update(heatmaps)

    results_path = args.artifacts_dir / "results.json"
    heatmaps_path = args.artifacts_dir / "layer_heatmaps.npz"
    results_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    np.savez(heatmaps_path, **all_heatmaps)

    print("\n================ Summary ================")
    for dir_key, res in all_results.items():
        print(f"\n[{dir_key}] {res['donor_model']} -> {res['recipient_model']}")
        bt = res["best_transfer_layers"]
        bm = res["best_mknn_layers"]
        print(
            f"  Best transfer layers: L{bt['donor_layer']} ({bt['donor_depth_pct']}%) -> "
            f"L{bt['recipient_layer']} ({bt['recipient_depth_pct']}%)"
        )
        print(
            f"  Best mKNN layers:     L{bm['donor_layer']} ({bm['donor_depth_pct']}%) -> "
            f"L{bm['recipient_layer']} ({bm['recipient_depth_pct']}%) [mKNN={bm['val_mknn']:.3f}]"
        )
        for cond, m in res["metrics"].items():
            print(
                f"  {cond:<24} exact={m['exact_prefix_acc']*100:5.1f}%  "
                f"first_tok={m['first_token_acc']*100:5.1f}%"
            )
        print(f"  Retention vs self-swap: {res['retention_vs_self_swap']*100:5.1f}%")
        if res["recipient_arch"]["kv_dead_from_layer"] is not None:
            print(f"  Recipient KV-shared dead zone: L>={res['recipient_arch']['kv_dead_from_layer']}")
        if "routing_jaccard_vs_self_swap" in res:
            rj = res["routing_jaccard_vs_self_swap"]
            print(
                "  Routing Jaccard vs self-swap: "
                + ", ".join(f"{k}={v:.3f}" for k, v in rj.items() if k != "n_moe_layers_after_swap")
                + f" (over {rj['n_moe_layers_after_swap']} layers)"
            )

        flips = [ex for ex in res["metrics"]["rotated_best"]["examples"] if ex["flipped_to_donor"]]
        if flips:
            print("  Sample flips:")
            for ex in flips[:3]:
                print(
                    f"    {ex['recipient_prompt']!r} (orig={ex['recipient_target']}) "
                    f"+ donor({ex['donor_subject']}) -> {ex['generated']!r} "
                    f"[expected={ex['donor_target']}]"
                )


if __name__ == "__main__":
    main()
