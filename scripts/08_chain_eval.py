"""Step 8: Chain vs direct — do Procrustes maps compose?

Per direction (src -> hub -> dst): sweep the direct src -> dst map over the layer grids on
validation, then sweep only the hub layer for the chain with the same endpoint layers. Test with a
5-fold subject cross-fit over train + test, every condition scored on the same swap pairs. Each fit
set is split by subject into halves H1 / H2: hop 1 and the direct map are fit on H1, hop 2 on H2,
so the chain cannot relay fact identity through the hub. A random-noise hub is a control. Then load
the hub model to score hop 1 alone.

Facts whose last subject token is at position 0 in any model's tokenization are dropped: with no
BOS token (Qwen3), that key is the attention-sink state, with norms ~60x the median, and it
dominates the Frobenius-norm scale of whichever half it lands in.
"""

from __future__ import annotations

import argparse
import gc
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from platos_key.chain import (
    SPLITS,
    compose_procrustes,
    drop_fact_rows,
    key_space_compounding,
    subject_folds,
    subject_halves,
    summarize_direction,
)
from platos_key.data import (
    FactRecord,
    build_swap_pairs,
    find_last_subject_token,
    load_splits_json,
)
from platos_key.holdout import key_space_metrics, load_aligned_keys
from platos_key.modeling import (
    evaluate_swaps_exact,
    evaluate_swaps_fast,
    load_model_and_tokenizer,
    target_first_token_id,
)
from platos_key.procrustes import (
    apply_procrustes,
    fit_procrustes,
    fit_shuffled_procrustes,
    random_orthogonal_map,
)

DIRECTIONS = {"forward": ("a", "b", "c"), "reverse": ("c", "b", "a")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chain-dir", type=Path, default=Path("artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b")
    )
    parser.add_argument(
        "--path1-results", type=Path, default=Path("artifacts/gemma3-12b_qwen3-8b/results.json")
    )
    parser.add_argument("--a-id", default="google/gemma-2-9b")
    parser.add_argument("--b-id", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--c-id", default="google/gemma-3-12b-pt")
    parser.add_argument("--a-name", default="gemma2")
    parser.add_argument("--b-name", default="qwen3")
    parser.add_argument("--c-name", default="gemma3")
    parser.add_argument("--directions", default="forward,reverse")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--limit-pairs", type=int, default=None, help="Cap val and fold pairs.")
    parser.add_argument("--layer-subset", type=int, default=1, help="Keep every Nth grid layer.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    args.directions = [d.strip() for d in args.directions.split(",") if d.strip()]
    unknown = set(args.directions) - set(DIRECTIONS)
    if unknown:
        parser.error(f"Unknown direction(s): {sorted(unknown)}; choose from {sorted(DIRECTIONS)}.")
    if args.output is None:
        args.output = args.chain_dir / "chain_results.json"
    return args


class Keys:
    """Lazy per-layer access to one model's keys, rows in ``train + val + test`` order."""

    def __init__(self, path: Path, sizes: dict[str, int]):
        self.npz = np.load(path)
        self.sizes = sizes
        self.grid = [int(x) for x in self.npz["layers"]]
        self.num_layers = int(self.npz["num_layers"])
        self._cache: dict[int, np.ndarray] = {}

    def __getitem__(self, layer: int) -> np.ndarray:
        if layer not in self._cache:
            self._cache[layer] = load_aligned_keys(self.npz, self.sizes, layer)
        return self._cache[layer]


def _quiet_fit(src: np.ndarray, dst: np.ndarray, *, fast: bool = False) -> Any:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Rank-deficient Procrustes fit")
        return fit_procrustes(src, dst, fast_svd=fast)


def _quiet_shuffled(src: np.ndarray, dst: np.ndarray, seed: int) -> Any:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Rank-deficient Procrustes fit")
        return fit_shuffled_procrustes(src, dst, seed=seed)


def _free(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _position0_fact_ids(records: list[FactRecord], model_ids: list[str]) -> dict[str, list[int]]:
    """Per model, fact IDs whose last subject token is the first token of the prompt."""
    from transformers import AutoTokenizer

    out = {}
    for model_id in model_ids:
        tok = AutoTokenizer.from_pretrained(model_id)
        out[model_id] = [
            r.fact_id for r in records if find_last_subject_token(r.prompt, r.subject, tok) == 0
        ]
    return out


def _pairs(records: list[FactRecord], first_ids: list[int], seed: int, limit: int | None) -> list:
    pairs = build_swap_pairs(records, seed=seed, recipient_first_token_ids=first_ids)
    return pairs if limit is None else pairs[:limit]


def _halves(records: list[FactRecord], ids: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split ``ids`` (record indices) by subject into halves H1 / H2."""
    a, b = subject_halves([records[i] for i in ids], seed)
    return ids[a], ids[b]


def _path1_layers(results: dict, names: tuple[str, str]) -> tuple[int, int] | None:
    """Path 1 best layers for (src_name, dst_name) if it is a Path 1 direction (gemma3=donor)."""
    key = {("gemma3", "qwen3"): "donor_to_recipient", ("qwen3", "gemma3"): "recipient_to_donor"}
    if names not in key:
        return None
    best = results[key[names]]["best_transfer_layers"]
    return int(best["donor_layer"]), int(best["recipient_layer"])


def _score(
    model: Any, tok: Any, pairs: list, conds: dict[str, tuple[np.ndarray, int]], args: Any
) -> tuple[dict[str, list[dict]], dict[str, dict[str, float]]]:
    per_pair, rates = {}, {}
    for cond, (keys, layer) in conds.items():
        res = evaluate_swaps_exact(
            model, tok, pairs, keys, layer, batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens, max_examples=0, return_per_pair=True,
        )
        per_pair[cond] = res.get("per_pair", [])
        rates[cond] = {"exact": res["exact_prefix_acc"], "first": res["first_token_acc"]}
    return per_pair, rates


def _pair_rows(fold: int, pairs: list, recs: list[FactRecord], per_pair: dict) -> list[dict]:
    rows = []
    for j, pair in enumerate(pairs):
        rows.append(
            {
                "fold": fold,
                "relation_id": pair.relation_id,
                "donor_fact_id": recs[pair.donor_idx].fact_id,
                "recipient_fact_id": recs[pair.recipient_idx].fact_id,
                "exact": {c: bool(v[j]["exact"]) for c, v in per_pair.items()},
                "first": {c: bool(v[j]["first"]) for c, v in per_pair.items()},
                "generated": {c: v[j]["generated"] for c, v in per_pair.items()},
            }
        )
    return rows


def _run_direction(
    direction: str, models: dict, keys: dict, records: list[FactRecord], idx: dict,
    path1: dict, args: Any,
) -> dict[str, Any]:
    s, h, d = (models[r] for r in DIRECTIONS[direction])
    src, hub, dst = keys[s["name"]], keys[h["name"]], keys[d["name"]]
    tr, va = idx["train"], idx["val"]
    tr1, tr2 = _halves(records, tr, args.seed)
    val_recs = [records[i] for i in va]
    print(f"\n=== {direction}: {s['id']} -> {h['id']} -> {d['id']} ===", flush=True)

    model, tok = load_model_and_tokenizer(d["id"], device=args.device)
    dst_first = [target_first_token_id(tok, r.target_true) for r in records]
    val_pairs = _pairs(val_recs, [dst_first[i] for i in va], args.seed, args.limit_pairs)
    src_grid, hub_grid, dst_grid = (
        k.grid[:: args.layer_subset] for k in (src, hub, dst)
    )

    sweep = np.zeros((len(src_grid), len(dst_grid)))
    for i, ls in enumerate(src_grid):
        for j, ld in enumerate(dst_grid):
            pmap = _quiet_fit(src[ls][tr1], dst[ld][tr1], fast=True)
            sweep[i, j] = evaluate_swaps_fast(
                model, tok, val_pairs, apply_procrustes(pmap, src[ls][va]), ld,
                batch_size=args.batch_size,
            )
        print(f"  direct sweep src L{ls}: best dst {dst_grid[int(sweep[i].argmax())]} "
              f"({sweep[i].max() * 100:.1f}%)", flush=True)
    bi, bj = np.unravel_index(int(sweep.argmax()), sweep.shape)
    l_src, l_dst = src_grid[bi], dst_grid[bj]

    hub_sweep = []
    for lb in hub_grid:
        hop1 = _quiet_fit(src[l_src][tr1], hub[lb][tr1], fast=True)
        hop2 = _quiet_fit(hub[lb][tr2], dst[l_dst][tr2], fast=True)
        mapped = apply_procrustes(compose_procrustes(hop1, hop2), src[l_src][va])
        acc = evaluate_swaps_fast(model, tok, val_pairs, mapped, l_dst, batch_size=args.batch_size)
        hub_sweep.append({"hub_layer": lb, "val_first": float(acc)})
        print(f"  hub sweep L{lb}: {acc * 100:.1f}%", flush=True)
    l_hub = max(hub_sweep, key=lambda x: (x["val_first"], -x["hub_layer"]))["hub_layer"]
    print(f"  layers: src L{l_src}, hub L{l_hub}, dst L{l_dst} "
          f"(direct val {sweep[bi, bj] * 100:.1f}%)", flush=True)

    pool = np.concatenate([tr, idx["test"]])
    folds = subject_folds([records[i] for i in pool], args.n_folds, args.seed)
    p1_c = _path1_layers(path1, (h["name"], d["name"]))
    p1_b = _path1_layers(path1, (s["name"], h["name"]))

    def fold_split(f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        test_ids = pool[folds[f]]
        fit_ids = np.setdiff1d(pool, test_ids)
        h1, h2 = _halves(records, fit_ids, args.seed + f)
        return fit_ids, h1, h2, test_ids

    c_rows, fold_rows = [], []
    for f in range(len(folds)):
        fit_ids, h1, h2, test_ids = fold_split(f)
        recs = [records[i] for i in test_ids]
        pairs = _pairs(recs, [dst_first[i] for i in test_ids], args.seed + f, args.limit_pairs)
        x_src, x_hub, x_dst = src[l_src], hub[l_hub], dst[l_dst]
        direct = _quiet_fit(x_src[h1], x_dst[h1])
        direct_full = _quiet_fit(x_src[fit_ids], x_dst[fit_ids])
        hop1 = _quiet_fit(x_src[h1], x_hub[h1])
        hop2 = _quiet_fit(x_hub[h2], x_dst[h2])
        chain = compose_procrustes(hop1, hop2)
        chain_shuf = compose_procrustes(_quiet_shuffled(x_src[h1], x_hub[h1], args.seed + f), hop2)
        noise = np.random.default_rng(args.seed + f).standard_normal(
            (len(records), x_hub.shape[1])
        ).astype(np.float32)
        chain_rand = compose_procrustes(
            _quiet_fit(x_src[h1], noise[h1]), _quiet_fit(noise[h2], x_dst[h2])
        )
        t_src = x_src[test_ids]
        conds = {
            "direct": (apply_procrustes(direct, t_src), l_dst),
            "direct_full": (apply_procrustes(direct_full, t_src), l_dst),
            "chain": (apply_procrustes(chain, t_src), l_dst),
            "self_swap": (x_dst[test_ids], l_dst),
            "hop2_only": (apply_procrustes(hop2, x_hub[test_ids]), l_dst),
            "control_random": (
                apply_procrustes(random_orthogonal_map(direct, seed=args.seed + f), t_src), l_dst
            ),
            "control_shuffled": (
                apply_procrustes(
                    _quiet_shuffled(x_src[h1], x_dst[h1], args.seed + f), t_src
                ),
                l_dst,
            ),
            "chain_shuffled_hop1": (apply_procrustes(chain_shuf, t_src), l_dst),
            "chain_random_hub": (apply_procrustes(chain_rand, t_src), l_dst),
        }
        if p1_c is not None:
            lh1, ld1 = p1_c
            p1 = _quiet_fit(hub[lh1][fit_ids], dst[ld1][fit_ids])
            conds["path1_repro"] = (apply_procrustes(p1, hub[lh1][test_ids]), ld1)
        key_space = {
            name: key_space_metrics(conds[name][0], x_dst[test_ids], m.mu_b)
            for name, m in (
                ("direct", direct), ("direct_full", direct_full), ("chain", chain),
                ("chain_random_hub", chain_rand), ("hop2_only", hop2),
            )
        }
        key_space["hop1"] = key_space_metrics(
            apply_procrustes(hop1, t_src), x_hub[test_ids], hop1.mu_b
        )
        per_pair, rates = _score(model, tok, pairs, conds, args)
        c_rows.extend(_pair_rows(f, pairs, recs, per_pair))
        fold_rows.append({"fold": f, "n_fit": int(len(fit_ids)), "n_h1": int(len(h1)),
                          "n_h2": int(len(h2)), "n_test_facts": int(len(test_ids)),
                          "n_pairs_c": len(pairs), "rates_c": rates, "key_space": key_space})
        pct = {c: f"{rates[c]['exact'] * 100:.1f}%" for c in rates}
        print(f"  fold {f}: fit={len(fit_ids)} (H1 {len(h1)}, H2 {len(h2)}) pairs={len(pairs)} "
              f"direct={pct['direct']} full={pct['direct_full']} chain={pct['chain']} "
              f"rand_hub={pct['chain_random_hub']} self={pct['self_swap']}", flush=True)
    _free(model)

    model, tok = load_model_and_tokenizer(h["id"], device=args.device)
    hub_first = [target_first_token_id(tok, r.target_true) for r in records]
    b_rows = []
    for f in range(len(folds)):
        fit_ids, h1, _, test_ids = fold_split(f)
        recs = [records[i] for i in test_ids]
        pairs = _pairs(recs, [hub_first[i] for i in test_ids], args.seed + f, args.limit_pairs)
        hop1 = _quiet_fit(src[l_src][h1], hub[l_hub][h1])
        conds = {
            "hop1_only": (apply_procrustes(hop1, src[l_src][test_ids]), l_hub),
            "self_swap_B": (hub[l_hub][test_ids], l_hub),
        }
        if p1_b is not None:
            ls1, lh1 = p1_b
            p1 = _quiet_fit(src[ls1][fit_ids], hub[lh1][fit_ids])
            conds["path1_repro_B"] = (apply_procrustes(p1, src[ls1][test_ids]), lh1)
        per_pair, rates = _score(model, tok, pairs, conds, args)
        b_rows.extend(_pair_rows(f, pairs, recs, per_pair))
        fold_rows[f].update({"n_pairs_b": len(pairs), "rates_b": rates})
        print(f"  fold {f} (hub): pairs={len(pairs)} hop1={rates['hop1_only']['exact'] * 100:.1f}% "
              f"self_B={rates['self_swap_B']['exact'] * 100:.1f}%", flush=True)
    _free(model)

    summary = summarize_direction(c_rows, b_rows)
    summary["key_space_compounding"] = key_space_compounding(fold_rows)
    return {
        "models": {"src": s, "hub": h, "dst": d},
        "layers": {"src": l_src, "hub": l_hub, "dst": l_dst},
        "path1_layers": {"c_side": p1_c, "b_side": p1_b},
        "direct_sweep": {"src_layers": src_grid, "dst_layers": dst_grid, "val_first": sweep.tolist()},
        "hub_sweep": hub_sweep,
        "direct_val_first": float(sweep[bi, bj]),
        "summary": summary,
        "folds": fold_rows,
        "pairs_c": c_rows,
        "pairs_b": b_rows,
    }


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def main() -> None:
    args = parse_args()
    splits = load_splits_json(args.chain_dir / "chain_facts.json")
    sizes = {k: len(splits[k]) for k in SPLITS}
    records = [r for k in SPLITS for r in splits[k]]
    offsets = np.cumsum([0] + [sizes[k] for k in SPLITS])
    idx = {k: np.arange(offsets[i], offsets[i + 1]) for i, k in enumerate(SPLITS)}
    position0 = _position0_fact_ids(records, [args.a_id, args.b_id, args.c_id])
    dropped = set().union(*position0.values())
    idx = drop_fact_rows(idx, records, dropped)
    print(f"Dropped {len(dropped)} position-0 facts: "
          f"{ {m: len(v) for m, v in position0.items()} }; kept "
          f"{ {k: len(v) for k, v in idx.items()} }", flush=True)
    models = {
        "a": {"id": args.a_id, "name": args.a_name},
        "b": {"id": args.b_id, "name": args.b_name},
        "c": {"id": args.c_id, "name": args.c_name},
    }
    keys = {m["name"]: Keys(args.chain_dir / f"keys_{m['name']}.npz", sizes) for m in models.values()}
    path1 = json.loads(args.path1_results.read_text(encoding="utf-8"))

    out: dict[str, Any] = {
        "config": {
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "models": models,
            "grids": {name: k.grid for name, k in keys.items()},
            "n_facts": sizes,
            "dropped_position0": {m: sorted(v) for m, v in position0.items()},
            "n_facts_kept": {k: len(v) for k, v in idx.items()},
        },
        "directions": {},
    }
    for direction in args.directions:
        out["directions"][direction] = _run_direction(
            direction, models, keys, records, idx, path1, args
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n================ Summary (exact prefix) ================")
    for direction, res in out["directions"].items():
        sm, ex = res["summary"], res["summary"]["exact"]
        cells = "  ".join(
            f"{c}={ex[c]['rate'] * 100:.1f}%"
            for c in (
                "direct", "direct_full", "chain", "chain_random_hub", "self_swap",
                "hop1_only", "hop2_only", "self_swap_B",
            )
        )
        print(f"  [{direction}] layers {res['layers']}  {cells}")
        print(f"     R_chain={_fmt(sm['retention_chain_vs_direct'])} "
              f"vs_full={_fmt(sm['retention_chain_vs_direct_full'])} r1={_fmt(sm['r1'])} "
              f"r2={_fmt(sm['r2'])} predicted={_fmt(sm['predicted_chain'])} "
              f"verdict={sm['verdict']} compounding={sm['compounding']}")
        ks = sm["key_space_compounding"]
        print(f"     key space top1: hop1={ks['hop1']['top1_retrieval']:.3f} "
              f"hop2={ks['hop2_only']['top1_retrieval']:.3f} chain={ks['chain']['top1_retrieval']:.3f} "
              f"predicted={ks['predicted_top1']:.3f} -> {ks['compounding']}")
        for c in ("path1_repro", "path1_repro_B"):
            if ex[c]["n"]:
                print(f"     {c}={ex[c]['rate'] * 100:.1f}% (n={ex[c]['n']})")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
