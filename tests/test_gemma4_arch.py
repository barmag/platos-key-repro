"""CPU tests for Gemma-4 swap diagnostics: KV-sharing dead zone, PLE masking, MoE routing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from platos_key.modeling import (
    describe_text_arch,
    get_decoder_layers,
    kv_dead_from_layer,
    make_capture_hook,
    make_per_layer_input_mask_hook,
    make_residual_swap_hook,
    make_router_capture_hook,
    mean_topk_jaccard,
)

gemma4 = pytest.importorskip("transformers.models.gemma4")

TINY_LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
]


def _tiny_gemma4(**overrides):
    kwargs = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 6,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "global_head_dim": 16,
        "vocab_size_per_layer_input": 64,
        "hidden_size_per_layer_input": 8,
        "num_kv_shared_layers": 2,
        "sliding_window": 64,
        "layer_types": TINY_LAYER_TYPES,
    }
    kwargs.update(overrides)
    torch.manual_seed(0)
    cfg = gemma4.Gemma4TextConfig(**kwargs)
    return gemma4.Gemma4ForCausalLM(cfg).eval()


def _last_logits(model, ids, hooks=()):
    handles = [register() for register in hooks]
    try:
        with torch.inference_mode():
            return model(ids, use_cache=False).logits[:, -1, :].clone()
    finally:
        for handle in handles:
            handle.remove()


# --- pure helpers -----------------------------------------------------------------------


def test_kv_dead_from_layer_matches_gemma4_edge_configs() -> None:
    assert kv_dead_from_layer(42, 18) == 23  # gemma-4-E4B
    assert kv_dead_from_layer(35, 20) == 14  # gemma-4-E2B
    assert kv_dead_from_layer(48, 0) is None
    assert kv_dead_from_layer(48, None) is None


def test_describe_text_arch_reads_nested_text_config() -> None:
    e4b = SimpleNamespace(
        text_config=SimpleNamespace(
            model_type="gemma4_text",
            num_hidden_layers=42,
            num_kv_shared_layers=18,
            hidden_size_per_layer_input=256,
            enable_moe_block=False,
        )
    )
    arch = describe_text_arch(e4b)
    assert arch["has_ple"] and not arch["has_moe"]
    assert arch["first_kv_shared_layer"] == 24
    assert arch["kv_dead_from_layer"] == 23

    qwen = SimpleNamespace(model_type="qwen3", num_hidden_layers=36)
    arch = describe_text_arch(qwen)
    assert not arch["has_ple"] and not arch["has_moe"]
    assert arch["kv_dead_from_layer"] is None


def test_mean_topk_jaccard_known_sets() -> None:
    a = np.array([[[0, 1]], [[2, 3]]])
    b = np.array([[[1, 0]], [[3, 4]]])
    # pair 0: identical sets -> 1.0; pair 1: {2,3} vs {3,4} -> 1/3
    assert mean_topk_jaccard(a, b) == pytest.approx((1.0 + 1.0 / 3.0) / 2)
    assert np.isnan(mean_topk_jaccard(np.empty((3, 0, 2)), np.empty((3, 0, 2))))


def test_capture_hook_records_positions_for_tensor_and_tuple() -> None:
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    pos = torch.tensor([1, 3])
    for output in (hidden, (hidden, None)):
        sink: list[torch.Tensor] = []
        make_capture_hook(pos, sink)(None, None, output)
        assert torch.equal(sink[0], torch.stack([hidden[0, 1], hidden[1, 3]]))


class _PleLayer(nn.Module):
    def forward(self, x: torch.Tensor, per_layer_input: torch.Tensor | None = None) -> torch.Tensor:
        return x + per_layer_input.sum(dim=-1, keepdim=True)


def test_ple_mask_hook_positional_and_kwarg_prefill_only() -> None:
    pos = torch.tensor([1, 2])
    for as_kwarg in (False, True):
        layer = _PleLayer()
        handle = layer.register_forward_pre_hook(
            make_per_layer_input_mask_hook(pos), with_kwargs=True
        )
        try:
            x = torch.zeros(2, 4, 1)
            ple = torch.ones(2, 4, 3)
            out = layer(x, per_layer_input=ple) if as_kwarg else layer(x, ple)
            assert out[0, 1, 0] == 0 and out[1, 2, 0] == 0
            assert out[0, 0, 0] == 3 and out[1, 1, 0] == 3
            assert torch.equal(ple, torch.ones(2, 4, 3))  # caller tensor untouched

            # 1-token decode step must be a no-op (no IndexError on position 2).
            dec = layer(torch.zeros(2, 1, 1), torch.ones(2, 1, 3))
            assert torch.equal(dec, torch.full((2, 1, 1), 3.0))
        finally:
            handle.remove()


def test_router_capture_hook_indexes_flattened_tokens() -> None:
    batch, seq_len, k = 2, 5, 2
    top_k_index = torch.arange(batch * seq_len * k).reshape(batch * seq_len, k)
    sink: list[torch.Tensor] = []
    make_router_capture_hook(torch.tensor([1, 4]), seq_len, sink)(
        None, None, (None, None, top_k_index)
    )
    assert torch.equal(sink[0], torch.stack([top_k_index[1], top_k_index[seq_len + 4]]))


# --- tiny random Gemma-4 models ---------------------------------------------------------


def test_tiny_gemma4_arch_matches_attention_flags() -> None:
    model = _tiny_gemma4()
    layers = get_decoder_layers(model)
    assert len(layers) == 6
    arch = describe_text_arch(model.config)
    assert arch["kv_dead_from_layer"] == 3
    shared = [i for i, layer in enumerate(layers) if layer.self_attn.is_kv_shared_layer]
    assert shared == [4, 5]


def test_tiny_gemma4_kv_shared_dead_zone_blocks_swap() -> None:
    model = _tiny_gemma4()
    layers = get_decoder_layers(model)
    dead_from = describe_text_arch(model.config)["kv_dead_from_layer"]
    ids = torch.randint(3, 64, (2, 7), generator=torch.Generator().manual_seed(1))
    pos = torch.tensor([2, 3])
    vecs = torch.randn(2, 32, generator=torch.Generator().manual_seed(2)) * 10.0

    base = _last_logits(model, ids)
    for layer_idx in range(len(layers)):
        swapped = _last_logits(
            model,
            ids,
            hooks=[
                lambda i=layer_idx: layers[i].register_forward_hook(
                    make_residual_swap_hook(pos, vecs)
                )
            ],
        )
        if layer_idx < dead_from:
            assert not torch.allclose(swapped, base), f"swap at L{layer_idx} had no effect"
        else:
            assert torch.equal(swapped, base), f"swap at L{layer_idx} leaked past KV sharing"


def test_tiny_gemma4_ple_mask_reaches_decoder_layers() -> None:
    model = _tiny_gemma4(num_kv_shared_layers=0)
    layers = get_decoder_layers(model)
    ids = torch.randint(3, 64, (2, 7), generator=torch.Generator().manual_seed(3))
    pos = torch.tensor([2, 3])

    base = _last_logits(model, ids)
    masked = _last_logits(
        model,
        ids,
        hooks=[
            lambda i=i: layers[i].register_forward_pre_hook(
                make_per_layer_input_mask_hook(pos), with_kwargs=True
            )
            for i in range(1, len(layers))
        ],
    )
    assert not torch.allclose(masked, base)


def test_tiny_gemma4_capture_hook_matches_hidden_states() -> None:
    model = _tiny_gemma4(num_kv_shared_layers=0)
    layers = get_decoder_layers(model)
    ids = torch.randint(3, 64, (2, 7), generator=torch.Generator().manual_seed(4))
    pos = torch.tensor([2, 5])
    sinks: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(layers))}
    handles = [layers[i].register_forward_hook(make_capture_hook(pos, sinks[i])) for i in sinks]
    try:
        with torch.inference_mode():
            out = model(ids, output_hidden_states=True, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    batch_idx = torch.arange(2)
    for i in range(len(layers) - 1):
        assert torch.allclose(sinks[i][0], out.hidden_states[i + 1][batch_idx, pos])
    # The final hidden_states entry is post-norm; hooks capture the pre-norm layer output.
    last = len(layers) - 1
    assert not torch.allclose(sinks[last][0], out.hidden_states[last + 1][batch_idx, pos])


def test_tiny_gemma4_moe_router_capture_shape() -> None:
    model = _tiny_gemma4(
        num_hidden_layers=3,
        layer_types=None,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=16,
    )
    layers = get_decoder_layers(model)
    assert describe_text_arch(model.config)["has_moe"]
    ids = torch.randint(3, 64, (2, 6), generator=torch.Generator().manual_seed(5))
    sink: list[torch.Tensor] = []
    handle = layers[1].router.register_forward_hook(
        make_router_capture_hook(torch.tensor([1, 4]), ids.shape[1], sink)
    )
    try:
        with torch.inference_mode():
            model(ids, use_cache=False)
    finally:
        handle.remove()
    assert sink[0].shape == (2, 2)
    assert int(sink[0].min()) >= 0 and int(sink[0].max()) < 4
