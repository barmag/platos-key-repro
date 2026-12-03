"""Model loading, hidden-state extraction, and residual-stream swap evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from platos_key.dark import rank_of_first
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
    model_kwargs: dict[str, Any] = {"dtype": dtype}
    if "gemma-2" in model_id.lower() or "gemma2" in model_id.lower():
        # Gemma-2 requires bfloat16 + eager attention on ROCm to avoid softcap/fp16 overflow.
        model_kwargs["attn_implementation"] = "eager"

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load straight onto the target device: `.from_pretrained(...).to(dev)` materializes a full
    # CPU copy first, doubling peak memory on unified-memory APUs (~104 GB for gemma-4-26B-A4B).
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map=dev, **model_kwargs)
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


def _text_config(config: Any) -> Any:
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        return getter()
    return getattr(config, "text_config", None) or config


def kv_dead_from_layer(num_layers: int, num_kv_shared_layers: int | None) -> int | None:
    """First layer whose output swap cannot reach later tokens under cross-layer KV sharing.

    KV-shared layers reuse K/V stored by the last non-shared layer of each attention type,
    and that K/V is computed from the store layer's *input*. A residual swap at the output of
    layer ``first_shared - 1`` (or later) is therefore never attended to by any later token.
    """
    if not num_kv_shared_layers:
        return None
    first_shared = num_layers - int(num_kv_shared_layers)
    if first_shared < 1:
        return None
    return first_shared - 1


def describe_text_arch(config: Any) -> dict[str, Any]:
    """Summarize text-decoder features that can confound residual swaps (PLE, MoE, KV sharing)."""
    cfg = _text_config(config)
    num_layers = int(cfg.num_hidden_layers)
    num_kv_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    dead_from = kv_dead_from_layer(num_layers, num_kv_shared)
    return {
        "model_type": getattr(cfg, "model_type", None),
        "num_layers": num_layers,
        "has_ple": bool(getattr(cfg, "hidden_size_per_layer_input", 0) or 0),
        "has_moe": bool(getattr(cfg, "enable_moe_block", False)),
        "num_experts": getattr(cfg, "num_experts", None),
        "top_k_experts": getattr(cfg, "top_k_experts", None),
        "num_kv_shared_layers": num_kv_shared,
        "first_kv_shared_layer": (num_layers - num_kv_shared) if num_kv_shared else None,
        "kv_dead_from_layer": dead_from,
    }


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


def make_capture_hook(positions: torch.Tensor, sink: list[torch.Tensor]) -> Callable[[Any, Any, Any], None]:
    """Create a forward hook that records the layer output at one position per batch row."""

    def hook(_module: Any, _inputs: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        pos = positions.to(device=hidden.device, dtype=torch.long)
        sink.append(hidden[batch_idx, pos, :].detach())

    return hook


def make_per_layer_input_mask_hook(
    positions: torch.Tensor,
) -> Callable[[Any, tuple, dict], tuple[tuple, dict] | None]:
    """Create a ``forward_pre_hook(with_kwargs=True)`` zeroing PLE inputs once on prefill.

    Gemma-4 decoder layers receive ``per_layer_input`` (positional arg 1 or keyword), which
    re-injects the original token's per-layer embedding. Zeroing it at the swapped position
    tests whether that re-injection resists a residual swap. Later (decode) calls are no-ops.
    """
    did_fire = False

    def hook(_module: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
        nonlocal did_fire
        if did_fire:
            return None
        did_fire = True

        in_kwargs = kwargs.get("per_layer_input") is not None
        if in_kwargs:
            ple = kwargs["per_layer_input"]
        elif len(args) > 1 and args[1] is not None:
            ple = args[1]
        else:
            return None

        masked = ple.clone()
        batch_idx = torch.arange(masked.shape[0], device=masked.device)
        pos = positions.to(device=masked.device, dtype=torch.long)
        masked[batch_idx, pos] = 0
        if in_kwargs:
            return args, {**kwargs, "per_layer_input": masked}
        return (args[0], masked, *args[2:]), kwargs

    return hook


def make_router_capture_hook(
    positions: torch.Tensor, seq_len: int, sink: list[torch.Tensor]
) -> Callable[[Any, Any, Any], None]:
    """Record a router's top-k expert indices at one position per batch row.

    The router sees flattened ``(batch * seq_len, d)`` tokens and returns
    ``(probs, top_k_weights, top_k_index)``.
    """

    def hook(_module: Any, _inputs: Any, output: Any) -> None:
        top_k_index = output[-1]
        pos = positions.to(device=top_k_index.device, dtype=torch.long)
        flat = torch.arange(pos.shape[0], device=pos.device) * seq_len + pos
        sink.append(top_k_index[flat].detach().cpu())

    return hook


def mean_topk_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Jaccard overlap between top-k expert sets; ``a``/``b`` shaped ``(..., k)``."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return float("nan")
    k = a.shape[-1]
    inter = (a[..., :, None] == b[..., None, :]).any(axis=-1).sum(axis=-1)
    return float(np.mean(inter / (2 * k - inter)))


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
    """Extract decoder-layer outputs at the last subject token via forward hooks.

    Hooks capture exactly the tensor ``make_residual_swap_hook`` overwrites, including the
    last layer (``hidden_states[-1]`` would instead be the post-final-norm output).
    """
    hidden_size = get_hidden_size(model)

    if not records:
        return {layer: np.empty((0, int(hidden_size)), dtype=np.float32) for layer in layers}

    raw_positions = [find_last_subject_token(r.prompt, r.subject, tokenizer) for r in records]
    out = {layer: np.empty((len(records), int(hidden_size)), dtype=np.float32) for layer in layers}

    device = next(model.parameters()).device
    decoder_layers = get_decoder_layers(model)
    orig_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "right"
        for start in tqdm(range(0, len(records), batch_size), desc="Extract keys", leave=False):
            end = min(start + batch_size, len(records))
            batch_prompts = [r.prompt for r in records[start:end]]
            enc = tokenizer(batch_prompts, padding=True, return_tensors="pt").to(device)
            pos = torch.tensor(raw_positions[start:end], dtype=torch.long, device=device)

            sinks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
            handles = [
                decoder_layers[layer].register_forward_hook(make_capture_hook(pos, sinks[layer]))
                for layer in layers
            ]
            try:
                with torch.inference_mode():
                    model(**enc, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()

            for layer in layers:
                if len(sinks[layer]) != 1:
                    raise RuntimeError(f"Layer {layer} fired {len(sinks[layer])} times (expected 1).")
                out[layer][start:end] = sinks[layer][0].float().cpu().numpy()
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
    mask_ple: bool = False,
    return_per_pair: bool = False,
) -> dict[str, Any]:
    """Measure greedy multi-token exact-prefix and first-token swap transfer accuracy.

    ``mapped_donor_keys`` must have shape ``(n_split_records, d_recipient)`` and is
    indexed by ``pair.donor_idx``. With ``mask_ple``, per-layer-embedding inputs at the
    swapped position are zeroed in every layer after ``recipient_layer``. With
    ``return_per_pair``, the result also holds ``per_pair``: one
    ``{"exact", "first", "generated"}`` entry per pair, in order.
    """
    if not swap_pairs:
        return {"first_token_acc": 0.0, "exact_prefix_acc": 0.0, "n_pairs": 0, "examples": []}

    device = next(model.parameters()).device
    decoder_layers = get_decoder_layers(model)
    target_layer = decoder_layers[recipient_layer]
    later_layers = list(decoder_layers)[recipient_layer + 1 :] if mask_ple else []
    raw_positions = [
        find_last_subject_token(p.recipient_prompt, p.recipient_subject, tokenizer)
        for p in swap_pairs
    ]
    donor_first_ids = [target_first_token_id(tokenizer, p.donor_target) for p in swap_pairs]

    first_correct = 0
    exact_correct = 0
    examples: list[dict[str, Any]] = []
    per_pair: list[dict[str, Any]] = []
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

            handles = [target_layer.register_forward_hook(make_residual_swap_hook(pos, vecs))]
            handles += [
                layer.register_forward_pre_hook(
                    make_per_layer_input_mask_hook(pos), with_kwargs=True
                )
                for layer in later_layers
            ]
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
                for handle in handles:
                    handle.remove()

            for row_idx, pair in enumerate(batch_pairs):
                cont_ids = gen_ids[row_idx, prompt_len:]
                first_tok_match = int(cont_ids[0].item()) == donor_first_ids[start + row_idx]
                cont_text = tokenizer.decode(cont_ids, skip_special_tokens=True)
                expected = pair.donor_target.strip().lower()
                exact_match = cont_text.strip().lower().startswith(expected)

                first_correct += int(first_tok_match)
                exact_correct += int(exact_match)
                if return_per_pair:
                    per_pair.append(
                        {
                            "exact": bool(exact_match),
                            "first": bool(first_tok_match),
                            "generated": cont_text.strip(),
                        }
                    )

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
    result: dict[str, Any] = {
        "first_token_acc": first_correct / n_pairs,
        "exact_prefix_acc": exact_correct / n_pairs,
        "n_pairs": n_pairs,
        "examples": examples,
    }
    if return_per_pair:
        result["per_pair"] = per_pair
    return result


def score_continuations(
    model: Any,
    prefix_ids: list[list[int]],
    cont_ids: list[list[int]],
    batch_size: int = 32,
    pad_token_id: int = 0,
) -> list[float]:
    """Sum of log-probs of each ``cont_ids[i]`` following ``prefix_ids[i]``.

    Sequences are right-padded, so padding never affects the scored positions.
    """
    if len(prefix_ids) != len(cont_ids):
        raise ValueError("prefix_ids and cont_ids must have equal length.")
    device = next(model.parameters()).device
    scores: list[float] = []
    for start in range(0, len(prefix_ids), batch_size):
        prefixes = prefix_ids[start : start + batch_size]
        conts = cont_ids[start : start + batch_size]
        seqs = [list(p) + list(c) for p, c in zip(prefixes, conts, strict=True)]
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for row, seq in enumerate(seqs):
            ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[row, : len(seq)] = 1
        with torch.inference_mode():
            logits = model(
                input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False
            ).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        for row, (prefix, cont) in enumerate(zip(prefixes, conts, strict=True)):
            pos = torch.arange(len(prefix) - 1, len(prefix) - 1 + len(cont), device=logp.device)
            tok = torch.tensor(cont, dtype=torch.long, device=logp.device)
            scores.append(float(logp[row, pos, tok].sum().item()))
    return scores


def rank_correct_answer(
    model: Any,
    tokenizer: Any,
    records: list[FactRecord],
    candidates_per_record: list[list[str]],
    batch_size: int = 32,
) -> list[int]:
    """1-based rank of the correct answer (``candidates[0]``) by summed answer log-prob.

    Prompt and answer are tokenized separately and concatenated, so every candidate is
    scored on the same prompt tokens.
    """
    prefixes: list[list[int]] = []
    conts: list[list[int]] = []
    owners: list[int] = []
    for idx, (rec, cands) in enumerate(zip(records, candidates_per_record, strict=True)):
        prefix = [int(x) for x in tokenizer(rec.prompt, add_special_tokens=True)["input_ids"]]
        for cand in cands:
            prefixes.append(prefix)
            conts.append(_target_token_ids(tokenizer, cand))
            owners.append(idx)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    flat: list[float] = []
    for start in tqdm(
        range(0, len(prefixes), batch_size * 64), desc="Rank candidates", leave=False
    ):
        end = start + batch_size * 64
        flat += score_continuations(
            model, prefixes[start:end], conts[start:end], batch_size=batch_size, pad_token_id=pad_id
        )

    per_record: list[list[float]] = [[] for _ in records]
    for owner, score in zip(owners, flat, strict=True):
        per_record[owner].append(score)
    return [rank_of_first(scores) for scores in per_record]


def swap_next_token_topk(
    model: Any,
    tokenizer: Any,
    prompt: str,
    subject: str,
    key: np.ndarray,
    layer: int,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Top-``k`` next tokens after ``prompt`` with ``key`` swapped in at the last subject token."""
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    pos = torch.tensor([find_last_subject_token(prompt, subject, tokenizer)], device=device)
    vec = torch.from_numpy(np.asarray(key, dtype=np.float32)[None, :])
    target_layer = get_decoder_layers(model)[layer]
    handle = target_layer.register_forward_hook(make_residual_swap_hook(pos, vec))
    try:
        with torch.inference_mode():
            logits = model(**enc, use_cache=False).logits[0, -1]
    finally:
        handle.remove()
    probs = torch.softmax(logits.float(), dim=-1)
    top = torch.topk(probs, k)
    return [
        {"token_id": int(i), "token": tokenizer.decode([int(i)]), "prob": float(p)}
        for p, i in zip(top.values.tolist(), top.indices.tolist(), strict=True)
    ]


def collect_subject_routing(
    model: Any,
    tokenizer: Any,
    swap_pairs: list[SwapPair],
    mapped_donor_keys: np.ndarray | None,
    recipient_layer: int,
    batch_size: int = 16,
) -> np.ndarray:
    """Top-k expert indices at the swapped subject position in every MoE layer after the swap.

    Returns ``(n_pairs, n_later_moe_layers, k)``. With ``mapped_donor_keys=None`` no swap is
    applied, giving the recipient's native routing for its own subject.
    """
    device = next(model.parameters()).device
    decoder_layers = get_decoder_layers(model)
    routers = [
        layer.router
        for layer in list(decoder_layers)[recipient_layer + 1 :]
        if getattr(layer, "router", None) is not None
    ]
    top_k = int(getattr(_text_config(model.config), "top_k_experts", 0) or 0)
    if not swap_pairs or not routers:
        return np.empty((len(swap_pairs), 0, top_k), dtype=np.int64)

    target_layer = decoder_layers[recipient_layer]
    raw_positions = [
        find_last_subject_token(p.recipient_prompt, p.recipient_subject, tokenizer)
        for p in swap_pairs
    ]

    batches: list[np.ndarray] = []
    orig_side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "right"
        for start in range(0, len(swap_pairs), batch_size):
            end = min(start + batch_size, len(swap_pairs))
            batch_pairs = swap_pairs[start:end]
            enc = tokenizer(
                [p.recipient_prompt for p in batch_pairs], padding=True, return_tensors="pt"
            ).to(device)
            seq_len = enc["input_ids"].shape[1]
            pos = shifted_positions(raw_positions[start:end], enc["attention_mask"], "right")

            sinks: list[list[torch.Tensor]] = [[] for _ in routers]
            handles = [
                router.register_forward_hook(make_router_capture_hook(pos, seq_len, sink))
                for router, sink in zip(routers, sinks, strict=True)
            ]
            if mapped_donor_keys is not None:
                vecs = torch.from_numpy(
                    np.stack([mapped_donor_keys[p.donor_idx] for p in batch_pairs])
                )
                handles.append(
                    target_layer.register_forward_hook(make_residual_swap_hook(pos, vecs))
                )
            try:
                with torch.inference_mode():
                    model(**enc, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()

            # (n_layers, batch, k) -> (batch, n_layers, k)
            batches.append(torch.stack([sink[0] for sink in sinks]).permute(1, 0, 2).numpy())
    finally:
        tokenizer.padding_side = orig_side

    return np.concatenate(batches, axis=0)
