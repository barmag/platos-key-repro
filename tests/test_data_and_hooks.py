"""CPU unit tests for data splits, swap pairs, token alignment, and KV-safe swap hooks."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from platos_key.data import (
    FactRecord,
    build_swap_pairs,
    find_last_subject_token,
    split_by_subject,
)
from platos_key.modeling import (
    get_decoder_layers,
    get_hidden_size,
    make_residual_swap_hook,
    shifted_positions,
)


class _MockOffsetTokenizer:
    """Minimal mock tokenizer supporting ``return_offsets_mapping=True`` with a BOS token."""

    def __init__(self) -> None:
        self._spans = None

    def __call__(self, prompt: str, add_special_tokens: bool = True, return_offsets_mapping: bool = True):
        assert return_offsets_mapping
        offsets: list[tuple[int, int]] = [(0, 0)] if add_special_tokens else []
        idx = 0
        while idx < len(prompt):
            if prompt[idx] == " ":
                start = idx
                idx += 1
                while idx < len(prompt) and prompt[idx] != " ":
                    idx += 1
                offsets.append((start, idx))
            else:
                start = idx
                while idx < len(prompt) and prompt[idx] != " ":
                    idx += 1
                offsets.append((start, idx))
        return {"offset_mapping": offsets}


def _make_sample_records() -> list[FactRecord]:
    return [
        FactRecord(0, "P36", "capital of {} is", " France", "The capital of France is", " Paris"),
        FactRecord(1, "P36", "capital of {} is", " Germany", "The capital of Germany is", " Berlin"),
        FactRecord(2, "P36", "capital of {} is", " Italy", "The capital of Italy is", " Rome"),
        FactRecord(3, "P36", "capital of {} is", " Spain", "The capital of Spain is", " Madrid"),
        FactRecord(4, "P103", "mother tongue of {} is", " France", "The mother tongue of France is", " French"),
        FactRecord(5, "P103", "mother tongue of {} is", " Germany", "The mother tongue of Germany is", " German"),
        FactRecord(6, "P999", "solo rel {}", " Alone", "Solo rel Alone", " OnlyOne"),
    ]


def test_split_by_subject_has_zero_subject_leakage() -> None:
    records = _make_sample_records()
    splits = split_by_subject(records, train_frac=0.5, val_frac=0.25, test_frac=0.25, seed=1)

    train_subjs = {r.subject.strip().lower() for r in splits["train"]}
    val_subjs = {r.subject.strip().lower() for r in splits["val"]}
    test_subjs = {r.subject.strip().lower() for r in splits["test"]}

    assert train_subjs.isdisjoint(val_subjs)
    assert train_subjs.isdisjoint(test_subjs)
    assert val_subjs.isdisjoint(test_subjs)
    assert sum(len(v) for v in splits.values()) == len(records)


def test_build_swap_pairs_respects_relation_and_distinct_targets() -> None:
    records = _make_sample_records()
    first_ids = [10, 20, 30, 40, 50, 60, 70]
    pairs = build_swap_pairs(records, seed=42, recipient_first_token_ids=first_ids)

    # P999 only has 1 record, so all 6 remaining records in P36 and P103 should pair
    assert len(pairs) == 6
    for pair in pairs:
        assert pair.donor_idx != pair.recipient_idx
        assert pair.donor_target.strip().lower() != pair.recipient_target.strip().lower()
        assert pair.relation_id in ("P36", "P103")


def test_find_last_subject_token_handles_leading_space_and_multiword_subject() -> None:
    tok = _MockOffsetTokenizer()
    prompt = "The capital of Danielle Darrieux is"
    # Tokens: [BOS(0,0), 'The'(0,3), ' capital'(3,11), ' of'(11,14), ' Danielle'(14,23), ' Darrieux'(23,32), ' is'(32,35)]
    pos = find_last_subject_token(prompt, " Danielle Darrieux", tok)
    assert pos == 5


def test_shifted_positions_right_and_left_padding() -> None:
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    assert shifted_positions([2, 3], mask, "right").tolist() == [2, 3]

    left_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert shifted_positions([2, 3], left_mask, "left").tolist() == [4, 3]


class _DummyLayer(nn.Module):
    def __init__(self, return_tuple: bool) -> None:
        super().__init__()
        self.return_tuple = return_tuple

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, None]:
        return (x, None) if self.return_tuple else x


def test_swap_hook_tuple_tensor_and_kv_cache_safety() -> None:
    for return_tuple in (True, False):
        layer = _DummyLayer(return_tuple=return_tuple)
        positions = torch.tensor([1, 3], dtype=torch.long)
        replacement = torch.tensor([[9.0, 9.0, 9.0, 9.0], [8.0, 8.0, 8.0, 8.0]], dtype=torch.float16)

        handle = layer.register_forward_hook(make_residual_swap_hook(positions, replacement))
        try:
            # Prefill forward (batch=2, seq_len=5, dim=4)
            prefill_in = torch.zeros((2, 5, 4), dtype=torch.float32)
            out1 = layer(prefill_in)
            hidden1 = out1[0] if return_tuple else out1

            assert torch.allclose(hidden1[0, 1], torch.full((4,), 9.0))
            assert torch.allclose(hidden1[1, 3], torch.full((4,), 8.0))
            assert torch.allclose(hidden1[0, 0], torch.zeros(4))
            assert torch.allclose(hidden1[1, 2], torch.zeros(4))

            # Subsequent 1-token KV-cached decode step MUST be a no-op (no IndexError!)
            decode_in = torch.ones((2, 1, 4), dtype=torch.float32)
            out2 = layer(decode_in)
            hidden2 = out2[0] if return_tuple else out2
            assert torch.allclose(hidden2, decode_in)
        finally:
            handle.remove()


def test_multimodal_wrapper_layer_and_hidden_size_resolution() -> None:
    fake_layers = ["L0", "L1"]
    mm_wrapper = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=fake_layers)),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=3840)),
    )
    assert get_decoder_layers(mm_wrapper) is fake_layers
    assert get_hidden_size(mm_wrapper) == 3840

    std_model = SimpleNamespace(
        model=SimpleNamespace(layers=fake_layers),
        config=SimpleNamespace(hidden_size=2048),
    )
    assert get_decoder_layers(std_model) is fake_layers
    assert get_hidden_size(std_model) == 2048
