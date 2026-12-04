"""Step 7: Three-model chain fact set and keys.

Keeps the Path 1 facts (recalled by Gemma-3 and Qwen3) that a third model also recalls, keeping
Path 1's train/val/test assignment. Extracts the new model's keys, slices the Path 1 keys to the
kept rows, and re-extracts a few Qwen3 keys to check that the slices line up.
"""

from __future__ import annotations

import argparse
import gc
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from platos_key.chain import SPLITS, check_key_alignment, slice_keys, subset_splits
from platos_key.data import filter_alignable, load_splits_json, save_splits_json
from platos_key.modeling import (
    check_recalled_mask,
    extract_subject_keys,
    get_decoder_layers,
    load_model_and_tokenizer,
)

PATH1_KEY_FILES = {"gemma3": "keys_donor.npz", "qwen3": "keys_recipient.npz"}
PATH1_MODEL_IDS = {"gemma3": "google/gemma-3-12b-pt", "qwen3": "Qwen/Qwen3-8B-Base"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path1-dir", type=Path, default=Path("artifacts/gemma3-12b_qwen3-8b"))
    parser.add_argument("--new-model-id", default="google/gemma-2-9b")
    parser.add_argument("--new-name", default="gemma2")
    parser.add_argument("--layer-stride", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check-n", type=int, default=16)
    parser.add_argument("--check-layer", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b")
    )
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _select_layers(num_layers: int, stride: int) -> list[int]:
    """Step 2's grid rule: every ``stride``-th layer from 0, plus the last layer."""
    layers = list(range(0, num_layers, stride))
    if (num_layers - 1) not in layers:
        layers.append(num_layers - 1)
    return layers


def _free(model: object) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits_json(args.path1_dir / "shared_facts.json")
    all_records = [r for s in SPLITS for r in splits[s]]
    print(f"Path 1 facts: {len(all_records)}", flush=True)

    print(f"Checking recall: {args.new_model_id}", flush=True)
    model, tok = load_model_and_tokenizer(args.new_model_id, device=args.device)
    alignable = filter_alignable(all_records, tok)
    mask = check_recalled_mask(model, tok, alignable, batch_size=args.batch_size)
    keep = {rec.fact_id for rec, ok in zip(alignable, mask, strict=True) if ok}
    print(
        f"  alignable {len(alignable)} / {len(all_records)}; recalled {len(keep)} "
        f"({100.0 * len(keep) / max(len(alignable), 1):.1f}%)",
        flush=True,
    )
    chain_splits, rows = subset_splits(splits, keep)
    save_splits_json(chain_splits, args.output_dir / "chain_facts.json")
    np.savez(args.output_dir / "chain_rows.npz", **rows)
    for split in SPLITS:
        recs = chain_splits[split]
        print(
            f"  {split:>5}: {len(recs):4d} facts, "
            f"{len({r.subject.strip().lower() for r in recs})} subjects, "
            f"{len(Counter(r.relation_id for r in recs))} relations",
            flush=True,
        )

    num_layers = len(get_decoder_layers(model))
    layers = _select_layers(num_layers, args.layer_stride)
    print(f"Extracting {args.new_name} keys at {len(layers)} layers: {layers}", flush=True)
    payload: dict[str, np.ndarray] = {
        "layers": np.array(layers, dtype=np.int32),
        "num_layers": np.array(num_layers, dtype=np.int32),
    }
    for split in SPLITS:
        keys = extract_subject_keys(
            model, tok, chain_splits[split], layers=layers, batch_size=args.batch_size
        )
        for layer, matrix in keys.items():
            payload[f"{split}_L{layer}"] = matrix
    np.savez(args.output_dir / f"keys_{args.new_name}.npz", **payload)
    _free(model)

    sliced: dict[str, dict[str, np.ndarray]] = {}
    for name, fname in PATH1_KEY_FILES.items():
        sliced[name] = slice_keys(np.load(args.path1_dir / fname), rows)
        np.savez(args.output_dir / f"keys_{name}.npz", **sliced[name])
        print(f"Sliced Path 1 {fname} -> keys_{name}.npz", flush=True)

    flat = [(s, i) for s in SPLITS for i in range(len(chain_splits[s]))]
    rng = np.random.default_rng(args.seed)
    picks = [flat[j] for j in rng.choice(len(flat), size=min(args.check_n, len(flat)), replace=False)]
    print(f"Alignment check: {len(picks)} Qwen3 keys at L{args.check_layer}", flush=True)
    model, tok = load_model_and_tokenizer(PATH1_MODEL_IDS["qwen3"], device=args.device)
    fresh = extract_subject_keys(
        model, tok, [chain_splits[s][i] for s, i in picks], layers=[args.check_layer],
        batch_size=args.batch_size,
    )[args.check_layer]
    _free(model)
    stored = np.stack([sliced["qwen3"][f"{s}_L{args.check_layer}"][i] for s, i in picks])
    worst = check_key_alignment(stored, fresh)
    print(f"  min row cosine {worst:.5f} (>= 0.999 required)", flush=True)
    print(f"Done. Outputs in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
