"""Model loading, hidden-state extraction, and residual-stream swap evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from platos_key.data import FactRecord, SwapPair, find_last_subject_token

DEFAULT_DONOR_ID = "google/gemma-2-2b"
DEFAULT_RECIPIENT_ID = "Qwen/Qwen2.5-1.5B"


def resolve_device(preferred: str | None = None) -> str:
    """Return requested device or auto-detect CUDA/ROCm availability."""
    if preferred is not None:
        return preferred
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model_and_tokenizer(model_id: str, device: str | None = None) -> tuple[Any, Any]:
    """Load causal LM and fast tokenizer with Strix Halo / Gemma-2 safe settings."""
    dev = resolve_device(device)
    dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
    model_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if "gemma-2" in model_id.lower() or "gemma2" in model_id.lower():
        # Gemma-2 requires bfloat16 + eager attention on ROCm to avoid softcap/fp16 overflow.
        model_kwargs["attn_implementation"] = "eager"

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs).to(dev)
    model.eval()
    return model, tokenizer


def _attr_path(obj: Any, *attrs: str) -> Any:
    cur = obj
    for attr in attrs:
        cur = getattr(cur, attr, None)
        if cur is None:
            return None
    return cur


def get_decoder_layers(model: Any) -> Any:
    """Locate transformer decoder block list across supported causal LM architectures."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
    ):
        layers = _attr_path(model, *path)
        if layers is not None:
            return layers
    raise ValueError(f"Unsupported model architecture for layer hooks: {type(model).__name__}")


def get_hidden_size(model: Any) -> int:
    """Resolve text decoder hidden size across standard and multimodal wrapper configs."""
    text_cfg = getattr(model.config, "text_config", None)
    for cfg in (text_cfg, model.config):
        if cfg is None:
            continue
        for attr in ("hidden_size", "n_embd"):
            val = getattr(cfg, attr, None)
            if val is not None:
                return int(val)
    raise ValueError("Could not determine model hidden size from config.")


def shifted_positions(
    raw_positions: list[int] | torch.Tensor,
    attention_mask: torch.Tensor,
    padding_side: str,
) -> torch.Tensor:
    """Adjust unpadded token indices for left-padded batches."""
    pos = torch.as_tensor(raw_positions, dtype=torch.long, device=attention_mask.device)
    if padding_side == "right":
        return pos
    if padding_side == "left":
        left_pads = (attention_mask == 0).sum(dim=1).to(dtype=torch.long)
        return pos + left_pads
    raise ValueError(f"Unsupported padding_side: {padding_side!r}")


def make_residual_swap_hook(
    positions: torch.Tensor,
    replacement_vectors: torch.Tensor,
) -> Callable[[Any, Any, Any], Any]:
    """Create a forward hook that swaps the hidden state once on the prefill pass."""
    did_swap = False

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        nonlocal did_swap
        if did_swap:
            return output
        did_swap = True

        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        modified = hidden.clone()

        batch_idx = torch.arange(modified.shape[0], device=modified.device)
        pos = positions.to(device=modified.device, dtype=torch.long)
        vecs = replacement_vectors.to(device=modified.device, dtype=modified.dtype)
        modified[batch_idx, pos, :] = vecs

        if is_tuple:
            return (modified, *output[1:])
        return modified

    return hook


def target_first_token_id(tokenizer: Any, target_true: str) -> int:
    """Return first token ID for ``target_true`` (preserving leading whitespace)."""
    ids = tokenizer.encode(target_true, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(target_true.strip(), add_special_tokens=False)
    if not ids:
        raise ValueError(f"Target string {target_true!r} produced zero tokens.")
    return int(ids[0])


def _target_token_ids(tokenizer: Any, target_true: str) -> list[int]:
    ids = tokenizer.encode(target_true, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(target_true.strip(), add_special_tokens=False)
    return [int(x) for x in ids]


def check_recalled_mask(
    model: Any,
    tokenizer: Any,
    records: list[FactRecord],
    batch_size: int = 16,
    max_new_tokens: int = 5,
) -> list[bool]:
    """Identify which facts the model recalls under greedy completion."""
    if not records:
        return []

    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    recalled = [False] * len(records)
    multi_token_candidates: list[int] = []

    try:
        tokenizer.padding_side = "right"
        for start in tqdm(range(0, len(records), batch_size), desc="Recall check", leave=False):
            batch = records[start : start + batch_size]
            prompts = [r.prompt for r in batch]
            enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
            last_nonpad = enc["attention_mask"].sum(dim=1) - 1

            with torch.inference_mode():
                logits = model(**enc, use_cache=False).logits

            batch_idx = torch.arange(len(batch), device=device)
            pred_ids = logits[batch_idx, last_nonpad].argmax(dim=-1).tolist()

            for offset, (rec, pred_id) in enumerate(zip(batch, pred_ids, strict=True)):
                t_ids = _target_token_ids(tokenizer, rec.target_true)
                if not t_ids or pred_id != t_ids[0]:
                    continue
                if len(t_ids) == 1:
                    recalled[start + offset] = True
                else:
                    multi_token_candidates.append(start + offset)

        if multi_token_candidates:
            tokenizer.padding_side = "left"
            for start in range(0, len(multi_token_candidates), batch_size):
                cand_indices = multi_token_candidates[start : start + batch_size]
                prompts = [records[i].prompt for i in cand_indices]
                enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
                prompt_len = enc["input_ids"].shape[1]

                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                for row_idx, rec_idx in enumerate(cand_indices):
                    cont = tokenizer.decode(gen_ids[row_idx, prompt_len:], skip_special_tokens=True)
                    expected = records[rec_idx].target_true.strip().lower()
                    recalled[rec_idx] = cont.strip().lower().startswith(expected)
    finally:
        tokenizer.padding_side = orig_side

    return recalled


def extract_subject_keys(
    model: Any,
    tokenizer: Any,
    records: list[FactRecord],
    layers: list[int],
    batch_size: int = 16,
) -> dict[int, np.ndarray]:
    """Extract post-layer residual hidden states at the last subject token."""
    hidden_size = get_hidden_size(model)

    if not records:
        return {layer: np.empty((0, int(hidden_size)), dtype=np.float32) for layer in layers}

    raw_positions = [find_last_subject_token(r.prompt, r.subject, tokenizer) for r in records]
    out = {layer: np.empty((len(records), int(hidden_size)), dtype=np.float32) for layer in layers}

    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "right"
        for start in tqdm(range(0, len(records), batch_size), desc="Extract keys", leave=False):
            end = min(start + batch_size, len(records))
            batch_prompts = [r.prompt for r in records[start:end]]
            enc = tokenizer(batch_prompts, padding=True, return_tensors="pt").to(device)
            pos = torch.tensor(raw_positions[start:end], dtype=torch.long, device=device)
            batch_idx = torch.arange(end - start, device=device)

            with torch.inference_mode():
                outputs = model(**enc, output_hidden_states=True, use_cache=False)

            for layer in layers:
                vecs = outputs.hidden_states[layer + 1][batch_idx, pos, :]
                out[layer][start:end] = vecs.float().cpu().numpy()
    finally:
        tokenizer.padding_side = orig_side

    return out


def evaluate_swaps_fast(
    model: Any,
    tokenizer: Any,
    swap_pairs: list[SwapPair],
    mapped_donor_keys: np.ndarray,
    recipient_layer: int,
    batch_size: int = 16,
) -> float:
    """Measure first-token swap transfer accuracy in a single forward pass per batch.

    ``mapped_donor_keys`` must have shape ``(n_split_records, d_recipient)`` and is
    indexed by ``pair.donor_idx``.
    """
    if not swap_pairs:
        return 0.0

    device = next(model.parameters()).device
    target_layer = get_decoder_layers(model)[recipient_layer]
    raw_positions = [
        find_last_subject_token(p.recipient_prompt, p.recipient_subject, tokenizer)
        for p in swap_pairs
    ]
    donor_first_ids = [target_first_token_id(tokenizer, p.donor_target) for p in swap_pairs]

    correct = 0
    orig_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "right"
        for start in range(0, len(swap_pairs), batch_size):
            end = min(start + batch_size, len(swap_pairs))
            batch_pairs = swap_pairs[start:end]
            prompts = [p.recipient_prompt for p in batch_pairs]
            enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
            last_nonpad = enc["attention_mask"].sum(dim=1) - 1

            pos = shifted_positions(raw_positions[start:end], enc["attention_mask"], "right")
            vecs = torch.from_numpy(
                np.stack([mapped_donor_keys[p.donor_idx] for p in batch_pairs])
            )

            handle = target_layer.register_forward_hook(make_residual_swap_hook(pos, vecs))
            try:
                with torch.inference_mode():
                    logits = model(**enc, use_cache=False).logits
            finally:
                handle.remove()

            batch_idx = torch.arange(len(batch_pairs), device=device)
            pred_ids = logits[batch_idx, last_nonpad].argmax(dim=-1).tolist()
            for pred_id, target_id in zip(pred_ids, donor_first_ids[start:end], strict=True):
                if pred_id == target_id:
                    correct += 1
    finally:
        tokenizer.padding_side = orig_side

    return correct / len(swap_pairs)


def evaluate_swaps_exact(
    model: Any,
    tokenizer: Any,
    swap_pairs: list[SwapPair],
    mapped_donor_keys: np.ndarray,
    recipient_layer: int,
    batch_size: int = 16,
    max_new_tokens: int = 5,
    max_examples: int = 25,
) -> dict[str, Any]:
    """Measure greedy multi-token exact-prefix and first-token swap transfer accuracy.

    ``mapped_donor_keys`` must have shape ``(n_split_records, d_recipient)`` and is
    indexed by ``pair.donor_idx``.
    """
    if not swap_pairs:
        return {"first_token_acc": 0.0, "exact_prefix_acc": 0.0, "n_pairs": 0, "examples": []}

    device = next(model.parameters()).device
    target_layer = get_decoder_layers(model)[recipient_layer]
    raw_positions = [
        find_last_subject_token(p.recipient_prompt, p.recipient_subject, tokenizer)
        for p in swap_pairs
    ]
    donor_first_ids = [target_first_token_id(tokenizer, p.donor_target) for p in swap_pairs]

    first_correct = 0
    exact_correct = 0
    examples: list[dict[str, Any]] = []
    orig_side = tokenizer.padding_side

    try:
        tokenizer.padding_side = "left"
        for start in tqdm(
            range(0, len(swap_pairs), batch_size), desc="Exact swap eval", leave=False
        ):
            end = min(start + batch_size, len(swap_pairs))
            batch_pairs = swap_pairs[start:end]
            prompts = [p.recipient_prompt for p in batch_pairs]
            enc = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
            prompt_len = enc["input_ids"].shape[1]

            pos = shifted_positions(raw_positions[start:end], enc["attention_mask"], "left")
            vecs = torch.from_numpy(
                np.stack([mapped_donor_keys[p.donor_idx] for p in batch_pairs])
            )

            handle = target_layer.register_forward_hook(make_residual_swap_hook(pos, vecs))
            try:
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
            finally:
                handle.remove()

            for row_idx, pair in enumerate(batch_pairs):
                cont_ids = gen_ids[row_idx, prompt_len:]
                first_tok_match = int(cont_ids[0].item()) == donor_first_ids[start + row_idx]
                cont_text = tokenizer.decode(cont_ids, skip_special_tokens=True)
                expected = pair.donor_target.strip().lower()
                exact_match = cont_text.strip().lower().startswith(expected)

                first_correct += int(first_tok_match)
                exact_correct += int(exact_match)

                if len(examples) < max_examples:
                    examples.append(
                        {
                            "relation_id": pair.relation_id,
                            "recipient_prompt": pair.recipient_prompt,
                            "recipient_subject": pair.recipient_subject.strip(),
                            "recipient_target": pair.recipient_target.strip(),
                            "donor_subject": pair.donor_subject.strip(),
                            "donor_target": pair.donor_target.strip(),
                            "generated": cont_text.strip(),
                            "flipped_to_donor": exact_match,
                        }
                    )
    finally:
        tokenizer.padding_side = orig_side

    n_pairs = len(swap_pairs)
    return {
        "first_token_acc": first_correct / n_pairs,
        "exact_prefix_acc": exact_correct / n_pairs,
        "n_pairs": n_pairs,
        "examples": examples,
    }
