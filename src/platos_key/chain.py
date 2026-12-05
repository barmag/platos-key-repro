"""Model chaining: three-model fact subsets, key slicing, folds, map composition and statistics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from platos_key.dark import wilson_interval
from platos_key.data import FactRecord
from platos_key.holdout import holdout_verdict, paired_bootstrap_diff
from platos_key.procrustes import ProcrustesMap

SPLITS = ("train", "val", "test")
C_CONDITIONS = (
    "direct",
    "direct_full",
    "chain",
    "self_swap",
    "hop2_only",
    "control_random",
    "control_shuffled",
    "chain_shuffled_hop1",
    "chain_random_hub",
    "path1_repro",
)
B_CONDITIONS = ("hop1_only", "self_swap_B", "path1_repro_B")
CONTROLS = ("control_random", "control_shuffled", "chain_shuffled_hop1", "chain_random_hub")


def subset_splits(
    splits: dict[str, list[FactRecord]], keep_fact_ids: set[int]
) -> tuple[dict[str, list[FactRecord]], dict[str, np.ndarray]]:
    """Keep records whose ``fact_id`` is in ``keep_fact_ids``, with their row indices per split."""
    kept: dict[str, list[FactRecord]] = {}
    rows: dict[str, np.ndarray] = {}
    for split in SPLITS:
        idx = [i for i, rec in enumerate(splits[split]) if rec.fact_id in keep_fact_ids]
        kept[split] = [splits[split][i] for i in idx]
        rows[split] = np.array(idx, dtype=np.int64)
    return kept, rows


def slice_keys(npz: Mapping[str, np.ndarray], rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Select ``rows[split]`` from every ``{split}_L{layer}`` array of a step-2 keys file."""
    layers = [int(x) for x in np.asarray(npz["layers"]).ravel()]
    out: dict[str, np.ndarray] = {
        "layers": np.asarray(npz["layers"]),
        "num_layers": np.asarray(npz["num_layers"]),
    }
    for split in SPLITS:
        idx = np.asarray(rows[split], dtype=np.int64)
        for layer in layers:
            arr = np.asarray(npz[f"{split}_L{layer}"])
            if idx.size and (idx.min() < 0 or idx.max() >= arr.shape[0]):
                raise ValueError(
                    f"Split {split!r}: row index out of range for {arr.shape[0]} rows at L{layer}."
                )
            out[f"{split}_L{layer}"] = arr[idx]
    return out


def check_key_alignment(sliced: np.ndarray, fresh: np.ndarray, min_cos: float = 0.999) -> float:
    """Minimum row cosine between sliced and freshly extracted keys; raise if below ``min_cos``."""
    a = np.asarray(sliced, dtype=np.float64)
    b = np.asarray(fresh, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Key shapes differ: {a.shape} vs {b.shape}.")
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = num / np.where(den == 0.0, 1.0, den)
    worst = float(cos.min())
    if worst < min_cos:
        raise ValueError(
            f"Key alignment check failed: min row cosine {worst:.4f} < {min_cos} "
            f"(row {int(cos.argmin())})."
        )
    return worst


def _subject_key(rec: FactRecord) -> str:
    return rec.subject.strip().lower()


def subject_folds(records: Sequence[FactRecord], n_folds: int, seed: int) -> list[np.ndarray]:
    """Split record indices into ``n_folds`` folds with no subject in two folds.

    Unique subjects are sorted, permuted with ``seed`` and dealt round-robin; empty folds are dropped.
    """
    subjects = sorted({_subject_key(r) for r in records})
    order = np.random.default_rng(seed).permutation(len(subjects))
    fold_of = {subjects[j]: rank % n_folds for rank, j in enumerate(order)}
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for i, rec in enumerate(records):
        folds[fold_of[_subject_key(rec)]].append(i)
    return [np.array(f, dtype=np.int64) for f in folds if f]


def subject_halves(records: Sequence[FactRecord], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split record indices into two halves with no subject in both, for disjoint hop fits."""
    halves = subject_folds(records, 2, seed)
    if len(halves) < 2:
        raise ValueError("subject_halves needs records with at least two distinct subjects.")
    return halves[0], halves[1]


def compose_procrustes(first: ProcrustesMap, second: ProcrustesMap) -> ProcrustesMap:
    """Exact single map equal to ``second(first(x))``."""
    return ProcrustesMap(
        mu_a=first.mu_a,
        mu_b=second.mu_b + second.scale * (first.mu_b - second.mu_a) @ second.R.T,
        R=second.R @ first.R,
        scale=first.scale * second.scale,
        n_train=min(first.n_train, second.n_train),
    )


def rate_with_ci(flags: Sequence[bool]) -> dict:
    """Rate, Wilson 95% CI, hits and count for a list of per-pair flags."""
    n = len(flags)
    k = int(sum(bool(f) for f in flags))
    if n == 0:
        nan = float("nan")
        return {"rate": nan, "ci_lo": nan, "ci_hi": nan, "k": 0, "n": 0}
    lo, hi = wilson_interval(k, n)
    return {"rate": k / n, "ci_lo": lo, "ci_hi": hi, "k": k, "n": n}


_VERDICT_LABELS = {
    "carries_over": "composes",
    "partly": "partly_composes",
    "does_not_carry_over": "does_not_compose",
}


def chain_verdict(
    retention: float | None,
    chain_ci: tuple[float, float],
    control_cis: Sequence[tuple[float, float]],
) -> str:
    """Pre-registered rule: composes / partly_composes / does_not_compose."""
    return _VERDICT_LABELS[holdout_verdict(retention, chain_ci, control_cis)]


def compounding_reading(predicted: float, chain_ci: tuple[float, float]) -> str:
    """Where the compounding prediction falls relative to the chain's CI."""
    lo, hi = chain_ci
    if not all(np.isfinite(v) for v in (predicted, lo, hi)):
        return "undefined"
    if predicted < lo:
        return "better_than_compounding"
    if predicted > hi:
        return "worse_than_compounding"
    return "matches_compounding"


def _ratio(num: float, den: float) -> float | None:
    if not np.isfinite(num) or not np.isfinite(den) or den <= 0:
        return None
    return float(num / den)


def _table(rows: Sequence[dict], conditions: Sequence[str], metric: str) -> dict[str, dict]:
    return {
        cond: rate_with_ci([row[metric][cond] for row in rows if cond in row[metric]])
        for cond in conditions
    }


def summarize_direction(c_rows: Sequence[dict], b_rows: Sequence[dict]) -> dict:
    """Rates, retentions, compounding prediction, verdict and chain - direct difference."""
    exact = {**_table(c_rows, C_CONDITIONS, "exact"), **_table(b_rows, B_CONDITIONS, "exact")}
    first = {**_table(c_rows, C_CONDITIONS, "first"), **_table(b_rows, B_CONDITIONS, "first")}
    rate = {cond: exact[cond]["rate"] for cond in exact}

    retention = _ratio(rate["chain"], rate["direct"])
    r1 = _ratio(rate["hop1_only"], rate["self_swap_B"])
    r2 = _ratio(rate["hop2_only"], rate["self_swap"])
    predicted = None if r1 is None or r2 is None else float(rate["self_swap"] * r1 * r2)
    chain_ci = (exact["chain"]["ci_lo"], exact["chain"]["ci_hi"])

    paired_rows = [r for r in c_rows if "chain" in r["exact"] and "direct" in r["exact"]]
    paired = paired_bootstrap_diff(
        np.array([r["exact"]["chain"] for r in paired_rows], dtype=bool),
        np.array([r["exact"]["direct"] for r in paired_rows], dtype=bool),
        seed=0,
    )
    controls = [
        (exact[c]["ci_lo"], exact[c]["ci_hi"]) for c in CONTROLS if exact[c]["n"] > 0
    ]
    return {
        "exact": exact,
        "first": first,
        "retention_chain_vs_direct": retention,
        "retention_chain_vs_direct_full": _ratio(rate["chain"], rate["direct_full"]),
        "retention_direct_vs_self": _ratio(rate["direct"], rate["self_swap"]),
        "r1": r1,
        "r2": r2,
        "predicted_chain": predicted,
        "compounding": compounding_reading(
            float("nan") if predicted is None else predicted, chain_ci
        ),
        "verdict": chain_verdict(retention, chain_ci, controls),
        "paired_diff": paired,
    }


def key_space_compounding(folds: Sequence[dict]) -> dict:
    """Compounding prediction in key space, defined at any hub layer.

    Pools each fold's ``key_space`` cosine and top-1 retrieval for ``hop1`` (hop 1 output vs the
    hub's true keys), ``hop2_only`` and ``chain``, weighted by ``n_test_facts``. The prediction is
    the product of the two hops; it is read against the chain's pooled top-1 Wilson CI.
    """
    weights = np.array([f["n_test_facts"] for f in folds], dtype=np.float64)
    pooled: dict[str, dict[str, float]] = {}
    for name in ("hop1", "hop2_only", "chain"):
        pooled[name] = {
            metric: float(np.average([f["key_space"][name][metric] for f in folds], weights=weights))
            for metric in ("cosine", "top1_retrieval")
        }
    n = int(weights.sum())
    hits = int(round(pooled["chain"]["top1_retrieval"] * n))
    ci = wilson_interval(hits, n)
    predicted = pooled["hop1"]["top1_retrieval"] * pooled["hop2_only"]["top1_retrieval"]
    return {
        **pooled,
        "n_facts": n,
        "predicted_top1": predicted,
        "predicted_cosine": pooled["hop1"]["cosine"] * pooled["hop2_only"]["cosine"],
        "chain_top1_ci": ci,
        "compounding": compounding_reading(predicted, ci),
    }


def drop_fact_rows(
    idx: dict[str, np.ndarray], records: Sequence[FactRecord], drop_fact_ids: set[int]
) -> dict[str, np.ndarray]:
    """Remove from each split's record indices the records whose ``fact_id`` is listed."""
    return {
        split: np.array([i for i in rows if records[i].fact_id not in drop_fact_ids], dtype=np.int64)
        for split, rows in idx.items()
    }
