"""CPU tests for dark-memory candidate selection, qualification checks, and swap helpers."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from platos_key.dark import (
    answers_by_relation,
    build_fewshot_records,
    rank_of_first,
    rate_with_ci,
    sample_answer_candidates,
    select_dark_candidates,
    wilson_interval,
    wrong_subject_partner,
)
from platos_key.data import (
    FactRecord,
    SwapPair,
    build_paraphrase_index,
    filter_alignable,
    load_dark_facts_json,
    save_dark_facts_json,
)
from platos_key.modeling import (
    evaluate_swaps_exact,
    extract_subject_keys,
    rank_correct_answer,
    score_continuations,
    swap_next_token_topk,
)


def _fact(fid: int, rel: str, subject: str, prompt: str, target: str) -> FactRecord:
    return FactRecord(fid, rel, "{} rel", subject, prompt, target)


def _records() -> list[FactRecord]:
    return [
        _fact(0, "P36", " France", "The capital of France is", " Paris"),
        _fact(1, "P36", " Germany", "The capital of Germany is", " Berlin"),
        _fact(2, "P36", " Italy", "The capital of Italy is", " Rome"),
        _fact(3, "P36", " Spain", "The capital of Spain is", " Madrid"),
        _fact(4, "P36", " Lazio", "The capital of Lazio is", " Rome"),
        _fact(5, "P103", " Danielle Darrieux", "The mother tongue of Danielle Darrieux is", " French"),
        _fact(6, "P103", " Gerhard Schroeder", "The mother tongue of Gerhard Schroeder is", " German"),
    ]


# --- candidate selection ------------------------------------------------------------------


def test_select_dark_candidates_keeps_src_only_and_excludes_fit_subjects() -> None:
    recs = _records()
    src = [True, True, True, True, False, True, True]
    dst = [False, True, False, False, False, False, False]
    # fact 1 is recalled by both (not dark); fact 4 not recalled by src; fact 2's subject is a
    # fit subject given with different case/whitespace.
    out = select_dark_candidates(recs, src, dst, exclude_subjects={"italy "}, max_n=None, seed=0)
    assert [r.fact_id for r in out] == [0, 3, 5, 6]


def test_select_dark_candidates_cap_is_deterministic_subset_in_original_order() -> None:
    recs = _records()
    src = [True] * len(recs)
    dst = [False] * len(recs)
    a = select_dark_candidates(recs, src, dst, exclude_subjects=set(), max_n=3, seed=7)
    b = select_dark_candidates(recs, src, dst, exclude_subjects=set(), max_n=3, seed=7)
    ids = [r.fact_id for r in a]
    assert ids == [r.fact_id for r in b]
    assert len(ids) == 3
    assert ids == sorted(ids)


def test_select_dark_candidates_rejects_mask_length_mismatch() -> None:
    with pytest.raises(ValueError):
        select_dark_candidates(_records(), [True], [False], exclude_subjects=set(), max_n=None, seed=0)


# --- few-shot qualification ---------------------------------------------------------------


def test_fewshot_prompt_uses_same_relation_other_subjects_and_other_answers() -> None:
    pool = _records()
    dark = [_fact(100, "P36", " Lazio", "The capital of Lazio is", " Rome")]
    (out,) = build_fewshot_records(dark, pool, n_shots=3, seed=0)
    assert out is not None
    lines = out.prompt.split("\n")
    assert lines[-1] == "The capital of Lazio is"
    shots = set(lines[:-1])
    # Allowed shots: P36 facts with a subject other than Lazio and an answer other than Rome.
    assert shots == {
        "The capital of France is Paris",
        "The capital of Germany is Berlin",
        "The capital of Spain is Madrid",
    }
    assert out.target_true == " Rome"
    assert out.fact_id == 100


def test_fewshot_returns_none_when_too_few_examples() -> None:
    pool = _records()
    dark = [_fact(101, "P103", " Nobody", "The mother tongue of Nobody is", " French")]
    # Only one P103 fact (German) has a different answer.
    assert build_fewshot_records(dark, pool, n_shots=3, seed=0) == [None]


def test_fewshot_choice_does_not_depend_on_other_dark_facts() -> None:
    pool = [_fact(i, "P1", f" S{i}", f"S{i} likes", f" A{i}") for i in range(20)]
    target = _fact(500, "P1", " Q", "Q likes", " Z")
    other = _fact(501, "P1", " R", "R likes", " Y")
    alone = build_fewshot_records([target], pool, n_shots=3, seed=3)[0]
    paired = build_fewshot_records([other, target], pool, n_shots=3, seed=3)[1]
    assert alone == paired


# --- rank qualification ------------------------------------------------------------------


def test_answers_by_relation_dedupes_case_and_whitespace() -> None:
    recs = [*_records(), _fact(9, "P36", " Latium", "The capital of Latium is", "rome")]
    table = answers_by_relation(recs)
    assert sorted(a.strip().lower() for a in table["P36"]) == ["berlin", "madrid", "paris", "rome"]
    assert sorted(a.strip() for a in table["P103"]) == ["French", "German"]


def test_sample_answer_candidates_puts_correct_first_and_caps() -> None:
    table = {"P1": [f" A{i}" for i in range(80)]}
    fact = _fact(3, "P1", " S", "S likes", " A5")
    cands = sample_answer_candidates(fact, table, n=50, seed=0)
    assert cands[0] == " A5"
    assert len(cands) == 50
    assert len({c.strip().lower() for c in cands}) == 50


def test_sample_answer_candidates_small_relation_uses_all_answers() -> None:
    table = {"P1": [" A", " B", " C"]}
    fact = _fact(3, "P1", " S", "S likes", " b")
    cands = sample_answer_candidates(fact, table, n=50, seed=0)
    assert cands[0] == " b"
    assert sorted(c.strip() for c in cands[1:]) == ["A", "C"]


def test_rank_of_first_counts_strictly_better_scores() -> None:
    assert rank_of_first([-1.0, -2.0, -3.0]) == 1
    assert rank_of_first([-2.5, -2.0, -3.0, -0.1]) == 3


# --- wrong-subject control ----------------------------------------------------------------


def test_wrong_subject_partner_same_relation_different_answer_and_first_token() -> None:
    recs = _records()
    first_ids = [10, 20, 30, 40, 30, 50, 60]
    partners = wrong_subject_partner(recs, first_ids, seed=0)
    assert len(partners) == len(recs)
    for i, j in enumerate(partners):
        assert j != i
        assert recs[j].relation_id == recs[i].relation_id
        assert recs[j].target_true.strip().lower() != recs[i].target_true.strip().lower()
        assert first_ids[j] != first_ids[i]
    # Rome (2) may not pair with Lazio (4, also Rome) and vice versa.
    assert partners[2] != 4 and partners[4] != 2


def test_wrong_subject_partner_marks_unpairable_with_minus_one() -> None:
    recs = [_fact(0, "P1", " A", "A x", " same"), _fact(1, "P1", " B", "B x", " Same")]
    assert wrong_subject_partner(recs, [1, 1], seed=0) == [-1, -1]


# --- statistics ---------------------------------------------------------------------------


def test_wilson_interval_known_values() -> None:
    lo, hi = wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)


def test_rate_with_ci_counts_flags() -> None:
    out = rate_with_ci([True, False, False, False])
    assert out["k"] == 1 and out["n"] == 4
    assert out["acc"] == pytest.approx(0.25)
    assert 0.0 < out["ci_low"] < 0.25 < out["ci_high"] < 1.0
    empty = rate_with_ci([])
    assert empty["n"] == 0 and empty["acc"] is None


# --- data helpers -------------------------------------------------------------------------


def test_build_paraphrase_index_from_original_counterfact_rows() -> None:
    rows = [
        {
            "requested_rewrite": {
                "subject": "Danielle Darrieux",
                "relation_id": "P103",
                "target_true": {"id": "Q150", "str": "French"},
            },
            "paraphrase_prompts": ["X. Danielle Darrieux, a native", "Y. Danielle Darrieux spoke"],
        }
    ]
    index = build_paraphrase_index(rows)
    fact = _records()[5]  # subject " Danielle Darrieux", target " French"
    assert index.lookup(fact) == ["X. Danielle Darrieux, a native", "Y. Danielle Darrieux spoke"]
    assert index.lookup(_records()[6]) == []


def test_dark_facts_json_roundtrip(tmp_path) -> None:
    recs = _records()
    path = tmp_path / "dark.json"
    save_dark_facts_json(
        path,
        candidates={"donor_to_recipient": recs[:2], "recipient_to_donor": recs[2:3]},
        paraphrases={0: ["p0"], 2: ["p2a", "p2b"]},
        summary={"n_donor_recalled": 5},
    )
    loaded = load_dark_facts_json(path)
    assert loaded["candidates"]["donor_to_recipient"] == recs[:2]
    assert loaded["candidates"]["recipient_to_donor"] == recs[2:3]
    assert loaded["paraphrases"] == {0: ["p0"], 2: ["p2a", "p2b"]}
    assert loaded["summary"] == {"n_donor_recalled": 5}
    assert json.loads(path.read_text())["paraphrases"]["2"] == ["p2a", "p2b"]


# --- tiny real model + offline word-level tokenizer ---------------------------------------

WORDS = ["The", "capital", "of", "France", "Germany", "Italy", "Spain", "Lazio", "is", "Paris", "Berlin", "Rome", "Madrid", "mother", "tongue", "Danielle", "Darrieux", "Gerhard", "Schroeder", "French", "German"]


@pytest.fixture(scope="module")
def tiny_tok() -> PreTrainedTokenizerFast:
    vocab = {"[PAD]": 0, "[BOS]": 1, "[UNK]": 2}
    for w in WORDS:
        vocab.setdefault(w, len(vocab))
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="[BOS] $A", special_tokens=[("[BOS]", 1)]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", bos_token="[BOS]", unk_token="[UNK]"
    )
    tok.padding_side = "right"
    return tok


@pytest.fixture(scope="module")
def tiny_model(tiny_tok) -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=len(tiny_tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    return LlamaForCausalLM(cfg).eval()


def _manual_logprob(model, prefix: list[int], cont: list[int]) -> float:
    ids = torch.tensor([prefix + cont])
    with torch.inference_mode():
        logp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
    return float(sum(logp[len(prefix) - 1 + t, tok].item() for t, tok in enumerate(cont)))


def test_score_continuations_matches_unbatched_sum_of_logprobs(tiny_model) -> None:
    prefixes = [[1, 4, 5], [1, 4, 5, 6, 7, 8], [1, 9]]
    conts = [[10], [11, 12, 13], [14, 15]]
    got = score_continuations(tiny_model, prefixes, conts, batch_size=2, pad_token_id=0)
    want = [_manual_logprob(tiny_model, p, c) for p, c in zip(prefixes, conts, strict=True)]
    assert got == pytest.approx(want, abs=1e-4)


def test_rank_correct_answer_matches_manual_ranking(tiny_model, tiny_tok) -> None:
    rec = _records()[0]
    cands = [" Paris", " Berlin", " Rome", " Madrid"]
    (rank,) = rank_correct_answer(tiny_model, tiny_tok, [rec], [cands], batch_size=3)
    prefix = tiny_tok(rec.prompt)["input_ids"]
    scores = [
        _manual_logprob(tiny_model, prefix, tiny_tok.encode(c, add_special_tokens=False))
        for c in cands
    ]
    assert rank == 1 + sum(s > scores[0] for s in scores[1:])


def test_swap_next_token_topk_own_key_is_identity(tiny_model, tiny_tok) -> None:
    rec = _records()[1]
    layer = 1
    own = extract_subject_keys(tiny_model, tiny_tok, [rec], layers=[layer])[layer][0]
    swapped = swap_next_token_topk(tiny_model, tiny_tok, rec.prompt, rec.subject, own, layer, k=4)
    ids = torch.tensor([tiny_tok(rec.prompt)["input_ids"]])
    with torch.inference_mode():
        probs = torch.softmax(tiny_model(ids).logits[0, -1].float(), dim=-1)
    top = torch.topk(probs, 4)
    assert [t["token_id"] for t in swapped] == top.indices.tolist()
    assert [t["prob"] for t in swapped] == pytest.approx(top.values.tolist(), abs=1e-5)


def test_swap_next_token_topk_other_key_changes_distribution(tiny_model, tiny_tok) -> None:
    rec = _records()[1]
    layer = 1
    own = extract_subject_keys(tiny_model, tiny_tok, [rec], layers=[layer])[layer][0]
    base = swap_next_token_topk(tiny_model, tiny_tok, rec.prompt, rec.subject, own, layer, k=3)
    other = swap_next_token_topk(
        tiny_model, tiny_tok, rec.prompt, rec.subject, own + 50.0, layer, k=3
    )
    assert [t["prob"] for t in base] != pytest.approx([t["prob"] for t in other], abs=1e-3)


def test_evaluate_swaps_exact_per_pair_flags_agree_with_aggregate(tiny_model, tiny_tok) -> None:
    recs = _records()[:4]
    keys = extract_subject_keys(tiny_model, tiny_tok, recs, layers=[1])[1]
    pairs = [
        SwapPair(i, i, r.relation_id, r.subject, r.target_true, r.subject, r.target_true, r.prompt)
        for i, r in enumerate(recs)
    ]
    res = evaluate_swaps_exact(
        tiny_model, tiny_tok, pairs, keys, 1, batch_size=3, max_new_tokens=2, return_per_pair=True
    )
    per = res["per_pair"]
    assert len(per) == len(pairs)
    assert np.mean([p["exact"] for p in per]) == pytest.approx(res["exact_prefix_acc"])
    assert np.mean([p["first"] for p in per]) == pytest.approx(res["first_token_acc"])
    assert all(isinstance(p["generated"], str) for p in per)
    assert "per_pair" not in evaluate_swaps_exact(tiny_model, tiny_tok, pairs, keys, 1, max_new_tokens=2)


def test_filter_alignable_drops_records_whose_subject_is_missing(tiny_tok) -> None:
    good = _records()[0]
    bad = _fact(99, "P36", " Atlantis", "The capital of France is", " Paris")
    assert filter_alignable([good, bad], tiny_tok) == [good]
