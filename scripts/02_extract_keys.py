"""Step 2: Extract layer-wise last-subject-token keys for donor and recipient LLMs."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import torch

from platos_key.data import load_splits_json
from platos_key.modeling import (
    DEFAULT_DONOR_ID,
    DEFAULT_RECIPIENT_ID,
    extract_subject_keys,
    get_decoder_layers,
    load_model_and_tokenizer,
)


def _select_layers(num_layers: int, stride: int) -> list[int]:
    if stride < 1:
        raise ValueError(f"layer_stride must be >= 1, got {stride}.")
    layers = list(range(0, num_layers, stride))
    if (num_layers - 1) not in layers:
        layers.append(num_layers - 1)
    return layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts-path", type=Path, default=Path("artifacts/shared_facts.json"))
    parser.add_argument("--donor-id", default=DEFAULT_DONOR_ID)
    parser.add_argument("--recipient-id", default=DEFAULT_RECIPIENT_ID)
    parser.add_argument("--layer-stride", type=int, default=2)
    parser.add_argument("--donor-layer-stride", type=int, default=None)
    parser.add_argument("--recipient-layer-stride", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


def _extract_and_save(
    role: str,
    model_id: str,
    splits: dict,
    layer_stride: int,
    batch_size: int,
    device: str | None,
    output_dir: Path,
) -> None:
    print(f"Extracting {role} keys from {model_id}...")
    model, tokenizer = load_model_and_tokenizer(model_id, device=device)
    num_layers = len(get_decoder_layers(model))
    layers = _select_layers(num_layers, layer_stride)
    print(f"  {num_layers} layers total; extracting {len(layers)} layers: {layers}")

    payload: dict[str, np.ndarray] = {
        "layers": np.array(layers, dtype=np.int32),
        "num_layers": np.array(num_layers, dtype=np.int32),
    }
    for split_name in ("train", "val", "test"):
        split_keys = extract_subject_keys(
            model, tokenizer, splits[split_name], layers=layers, batch_size=batch_size
        )
        for layer, matrix in split_keys.items():
            payload[f"{split_name}_L{layer}"] = matrix

    out_path = output_dir / f"keys_{role}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)
    print(f"  Saved {out_path}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    splits = load_splits_json(args.facts_path)
    donor_stride = args.donor_layer_stride if args.donor_layer_stride is not None else args.layer_stride
    recipient_stride = (
        args.recipient_layer_stride if args.recipient_layer_stride is not None else args.layer_stride
    )
    _extract_and_save(
        role="donor",
        model_id=args.donor_id,
        splits=splits,
        layer_stride=donor_stride,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
    )
    _extract_and_save(
        role="recipient",
        model_id=args.recipient_id,
        splits=splits,
        layer_stride=recipient_stride,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
