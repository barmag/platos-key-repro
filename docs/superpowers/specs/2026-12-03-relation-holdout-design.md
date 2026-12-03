# Unseen-relation holdout — Path 1

## Context

Step 3 fits one Procrustes map (rotation + global scale) per direction on about 2,200 facts, then tests it on held-out facts. The split is random **by subject**, so every relation in the test set is also in the training set: if a test pair comes from P103 "mother tongue", the map was fit on about 300 other P103 facts. Good test transfer is therefore consistent with two explanations:

- **A. The map aligns the two models' representations in general.** This is the paper's Platonic claim.
- **B. The map learned an alignment that depends on the relation.** It works for relations it saw and may not work for others.

A random split cannot tell these apart. This experiment fits the map **without** some relations and tests it on them. Swap pairs are always built within one relation (`build_swap_pairs`), so a held-out relation's test pairs never touch a relation the map saw.

**What the data looks like (Path 1, 2,959 shared facts, 30 relations):**
- **Near-twin relations.** P178 "was a product of" (403) and P176 "is developed by" (316) both map product → maker. P103 "mother tongue", P37 "official language", P364 "original language" and P407 "language of" all have language answers. Holding out one relation while its twin stays in training is only a lenient test.
- **Most keys cannot see the relation.** The key is the residual state at the last subject token, and attention is causal. In 23 of 30 relations the subject comes first ("Toyota Tundra is developed by"), so the key holds only the subject. Only P37 and P364 (always), P276 (86%), P103 (69%), P407 (62%), P140, P641, P159 and P36 (32–44%) put text before the subject. For most facts, an unseen relation really means an unseen *kind of subject*.
- **Subjects rarely repeat across relations.** 38 subjects appear under two relations (76 facts).
- **No new extraction is needed.** `keys_donor.npz` / `keys_recipient.npz` hold `{train,val,test}_L{layer}` for every grid layer, in the row order of `shared_facts.json`. Concatenated, they cover all 2,959 facts.
- **Cost.** Step 5 ran exact swap evaluation at about 65 s per 900 pairs on a Gemma-3-12B recipient.

**Decided with the user:**
- Run **both** holdout levels:
  - **Lenient:** leave out relation IDs.
  - **Strict:** leave out a whole subject type.
  - The gap between the two is itself a result.
- Use the Path 1 pair (`google/gemma-3-12b-pt` ↔ `Qwen/Qwen3-8B-Base`), both directions. The script takes the pair as arguments, so the Gemma 4 pairs are reruns.

## Goals, non-goals, anti-goals

- **Goal:** a clean, size-matched answer, per direction and per holdout level, to: *how much transfer does the map keep on relations it never saw, compared with the same test pairs when those relations were in the fit?*
- **Goal:** explain any drop, using a per-relation breakdown, a split by whether the key could see relation text, and diagnostics in key space.
- **Non-goal:** re-sweeping layers per fold. The layers stay fixed at step 3's choice (see Design calls).
- **Non-goal:** dose-response (how many facts of a relation the fit needs). That's a possible follow-up.
- **Non-goal:** dark memories under holdout.
- **Anti-goal:** comparing held-out transfer with step 3's headline numbers. The test sets and fit sizes differ, so a drop could come from either. The only comparison that counts is on **identical test pairs with an identical fit size**.
- **Anti-goal:** deciding after the fact what counts as "carries over". The thresholds are fixed below, before any run.

## Approaches

**Holdout level (decided with the user):**

| | Lenient: relation IDs | Strict: subject types | Both ✅ |
|---|---|---|---|
| What's held out | 5 folds of relation IDs, balanced by fact count | 5 subject-type groups | both schemes, same code |
| Question answered | Does the map need this exact relation? | Does the map work on keys of a kind it never saw? | both, plus whether the map is organized by subject type |
| Weakness | twins and the same subject types stay in training | coarse, and the groups are hand-assigned | about 2× compute (still about 2 h total) |

**How it's built (my call):** a new pipeline step, `scripts/06_relation_holdout.py`, reads the step-2 keys and step-3 results and loads only the recipient model.

Rejected alternatives:
- **A `--holdout` flag on step 3:** it would tangle the sweep script, and step 3 re-sweeps layers, which this experiment doesn't need.
- **Re-extracting keys per fold:** the keys don't depend on the split, so the stored keys are enough.

## Design

### Subject-type groups (strict scheme)

Hand-assigned, by the dominant subject type in each relation (I checked samples for every relation):

| Group | Relations | Facts |
|---|---|---:|
| `person` | P27, P103, P19, P20, P937, P108, P1303, P641, P413, P106, P101, P136, P39, P463, P140 | 1,114 |
| `product` | P178, P176, P127 | 758 |
| `place` | P37, P17, P30, P36, P131, P276 | 529 |
| `work` | P364, P449, P495, P407 | 338 |
| `organization` | P159, P740 | 220 |

These 5 groups are the strict scheme's 5 folds. Known mixes:
- P140 "religion" is mostly people, with some polities.
- P127 "owned by" is mostly products and services.
- P136 includes a few bands.
- Answer types cross groups (languages under `person` and `place`). That's intended: the key encodes the subject, and the answer is read out downstream by the recipient's own weights.

A relation missing from the table (for example P138 in the baseline pair) stays **in training in every fold and is never tested**. The script prints such relations.

### Lenient folds

There are 5 folds over relation IDs, balanced by fact count. Sort the relations by count (descending, ties broken by relation ID) and put each one into the fold with the fewest facts so far (ties go to the lowest fold index). The assignment is deterministic and the same in every repeat. Twins are **not** kept together on purpose. That is what makes this scheme lenient.

### One fold (both schemes)

Let `G` be the fold's held-out relations, and use `subject_key(r) = r.subject.strip().lower()` (as in `split_by_subject`).

1. **H** = facts with a relation in `G`. Split H **by subject, within each relation**, into `H_test` and `H_fit` (seeded). Within a relation with `s` subjects, `H_test` gets `ceil(s/2)` of them, so each relation with two or more subjects contributes to both halves.
2. **O** = facts with a relation not in `G`, minus every fact whose subject appears anywhere in H.
3. **Unseen fit:** `fit_procrustes` on O. Let `n = |O|`.
4. **Seen fit (matched):** `fit_procrustes` on `H_fit ∪ sample(O, n − |H_fit|)`, which has the same `n`. Assert `n > |H_fit|`. Here the held-out relations make up `|H_fit| / n` of the fit, about half their natural share, which is enough to count as "seen".
5. **Test pairs:** `build_swap_pairs(H_test, seed=seed + fold_idx, recipient_first_token_ids=…)`, using the recipient tokenizer of each direction. The **same pairs** are used for every condition.

### Conditions (each fold, each direction)

Every condition swaps at the fixed recipient layer and is evaluated with `evaluate_swaps_exact(..., return_per_pair=True)`. The key array is indexed by `pair.donor_idx` into `H_test`.

| Condition | Key swapped in |
|---|---|
| `rotated_unseen` | donor key mapped by the unseen fit |
| `rotated_seen` | donor key mapped by the matched seen fit |
| `self_swap` | recipient's own key for the donor subject (ceiling; doesn't depend on any fit) |
| `control_random` | `random_orthogonal_map(unseen_fit, seed)` |
| `control_shuffled` | `fit_shuffled_procrustes` on the unseen fit's training rows |

### Layers

The layers are fixed per direction to `best_transfer_layers` in `<artifacts-dir>/results.json`: Gemma-3 L20 → Qwen3 L18, and Qwen3 L30 → Gemma-3 L12. **Caveat:** step 3 chose these on validation facts with every relation in the fit, which slightly favours the seen condition. The leak is coarse (one layer pair out of 169), and the comparison is still paired. The README will state it.

### Key-space diagnostics (no model, per fold)

These are computed on `H_test` for both fits, at the fixed layers:
- **Cosine:** mean cosine between `map(z_donor) − μ_b` and `z_recipient − μ_b`.
- **Top-1 retrieval:** the fraction of `H_test` facts whose true recipient key is the nearest neighbour (by cosine) of their mapped key, among all `H_test` recipient keys.
- **Out-of-span fraction:** the share of each centred `H_test` donor key's squared norm that lies outside the row space of the centred unseen-fit training keys, taken as the mean over facts. Every fit has n < d (about 1,800–2,700 rows against 3,840 or 4,096 dimensions), so the map is only pinned down inside the span of its training keys. This measures how much of a new relation's keys falls outside that span, which is a likely way transfer gets lost.

### Repeats and statistics

- **Repeats.** `--repeats 3` (default), with seeds `seed + 1000·repeat`; each fold derives its own RNG from that seed plus the fold index. They vary the H split, the O subsample, the swap pairs and the random-map seed. Every fact in H is tested in exactly one fold per repeat, so results are **pooled over folds** within a repeat.
- **Headline per (scheme, direction):** the mean over repeats of pooled exact-prefix accuracy for each condition, with the min–max range over repeats. First-token accuracy is reported alongside.
- **Holdout retention:** `R = rotated_unseen / rotated_seen`, pooled. Also reported: `rotated_unseen / self_swap`, comparable to the main table's retention.
- **Paired difference:** `rotated_seen − rotated_unseen` per repeat, with a 95% CI from a paired bootstrap over pairs (2,000 resamples).
- **Wilson 95% CI** for each pooled rate (`wilson_interval` from `dark.py`).
- **Slices** (from per-pair rows): per relation, per fold, and by `key_sees_relation`. A pair has `key_sees_relation` if the donor fact's prompt has text before the subject (`prompt.find(subject.strip()) > 0`).

### Reading the result (fixed in advance)

For each (scheme, direction), using the repeat-mean headline:

| Outcome | Rule |
|---|---|
| **Carries over** | `R ≥ 0.8` |
| **Partly** | `rotated_unseen` above `max(control_random, control_shuffled)` with non-overlapping Wilson CIs, and `R < 0.8` |
| **Doesn't carry over** | otherwise, i.e. `rotated_unseen` is within CI of the stronger control |

The level that best fits the Platonic claim is **strict: carries over**. If lenient carries over and strict doesn't, the map is organized by subject type.

### Sanity checks the run must pass

- `rotated_seen` pooled lands within about 5 points of step 3's `rotated_best` (18.5% Gemma-3 → Qwen3, 40.1% Qwen3 → Gemma-3). The test pairs and fit size differ, so it's only "the same ballpark".
- `self_swap` is in the step 3 range (41.7% / 53.6%).
- The controls are at about 1–4%, as in step 3.
- Concatenated key rows equal the number of fact records per split. Otherwise abort.

## Changes

### `src/platos_key/holdout.py` (new, pure functions)
- `SUBJECT_TYPE_GROUPS: dict[str, tuple[str, ...]]`, the table above.
- `subject_type_folds(records) -> tuple[list[tuple[str, frozenset[str]]], list[str]]` returns `(fold_name, relations)` per non-empty group, plus the unmapped relation IDs.
- `relation_id_folds(records, n_folds=5) -> list[tuple[str, frozenset[str]]]` is the greedy balanced assignment above. Folds are named `"rel_fold_{i}"`.
- `@dataclass HoldoutFold`: `name`, `heldout_relations`, `test_idx`, `unseen_fit_idx`, `seen_fit_idx` (each an `np.ndarray` of indices into the concatenated record list).
- `build_holdout_fold(records, heldout_relations, seed) -> HoldoutFold` covers steps 1–4 of "One fold".
- `key_space_metrics(mapped, true, mu_b) -> dict` returns the mean cosine and top-1 retrieval.
- `out_of_span_fraction(train_src, test_src) -> float`
- `paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot=2000, seed=0) -> dict` returns `{"diff", "lo", "hi"}` for boolean per-pair arrays.
- `key_sees_relation(rec: FactRecord) -> bool`

### `scripts/06_relation_holdout.py` (new)
- **Args:** `--facts-path`, `--artifacts-dir`, `--donor-id`, `--recipient-id`, `--schemes relation_id,subject_type` (default both), `--n-folds 5` (lenient scheme only; the strict scheme always uses its 5 groups), `--repeats 3`, `--batch-size 16`, `--max-new-tokens 5`, `--seed 42`, `--limit-pairs` (optional cap per fold, for smoke runs), `--output` (default `<artifacts-dir>/holdout_results.json`), `--device`.
- **Setup:**
  1. Load the splits and concatenate the records in the order train, val, test.
  2. For both directions, load the donor and recipient keys at the fixed layers and concatenate them the same way. Assert the row counts.
- **Per direction:** load the recipient model **once**. Then loop over schemes, repeats and folds:
  1. Build the fold.
  2. Fit the unseen, seen and shuffled maps (plain `fit_procrustes`, not `fast_svd`, as in step 3's final fits). Build the random map. Suppress the expected rank-deficiency warning.
  3. Compute the key-space diagnostics.
  4. Build the test pairs.
  5. Run the 5 conditions.
  6. Append per-pair rows.

  Then free the model (as in step 3).
- **Writes `holdout_results.json`:**
  - `config`: the args, the layers per direction, the folds per scheme (relations and fact counts), and the unmapped relations.
  - `summary[direction][scheme]`: the headline rates with ranges and Wilson CIs, `R`, `rotated_unseen / self_swap`, the paired-difference CI for each repeat, the verdict from the rule above, and the `key_sees_relation` slice.
  - `folds[direction][scheme]`: a list of rows with repeat, fold, `n_fit`, `|H_fit|`, `n_test_pairs`, the per-condition rates and the key-space diagnostics.
  - `pairs[direction][scheme]`: one row per pair per repeat. Each row has the fold, relation, donor fact ID, recipient fact ID, `key_sees_relation`, and exact / first / generated for each condition.
- It prints a summary table per direction and scheme.

### `notebooks/04_relation_holdout.ipynb` (new; plotly, same style and `PALETTE` as notebooks 02 and 03)
1. **Intro.** The question (A vs. B), the two schemes, the subject-type table, and the runbook.
2. **Headline chart.** Grouped bars of the conditions per direction × scheme, with Wilson error bars, and reference lines at step 3's `rotated_best`.
3. **Retention.** `R` per direction × scheme, with the 0.8 threshold line and the verdicts.
4. **Per relation.** A scatter of `rotated_seen` vs. `rotated_unseen` per relation (lenient scheme), sized by n, with the diagonal. Twins are labelled.
5. **Per subject type.** The same scatter by strict fold.
6. **Can the key see the relation?** Retention split by `key_sees_relation`.
7. **Key space.** Cosine, top-1 retrieval and out-of-span fraction, seen vs. unseen per fold, next to the transfer drop.
8. **Examples.** Pairs that transfer under seen but not unseen, and pairs that transfer under both.

### Docs
- **README:** add an "Unseen-Relation Holdout (Path 1)" section with a results table (direction × scheme: the five conditions, `R`, the verdict), the layer-selection caveat, the runbook command, and a pointer to the notebook.
- **README:** remove the item from "Next Steps".

## Reused as-is
- `fit_procrustes`, `apply_procrustes`, `random_orthogonal_map`, `fit_shuffled_procrustes` (`procrustes.py`)
- `build_swap_pairs`, `load_splits_json`, `FactRecord` (`data.py`)
- `evaluate_swaps_exact` (with `return_per_pair`), `load_model_and_tokenizer`, `target_first_token_id` (`modeling.py`)
- `wilson_interval` (`dark.py`)

## Verification
1. **TDD unit tests** (CPU, no downloads), in a new `tests/test_holdout.py`:
   - The groups cover all 30 Path 1 relations exactly once. An unmapped relation is reported and never held out.
   - The lenient folds partition the relations, fact counts are balanced (the largest fold is at most the smallest plus the largest relation), and the assignment is deterministic.
   - `build_holdout_fold`:
     - `H_test` contains only held-out relations.
     - No subject appears in both the test facts and either fit.
     - The unseen fit has no held-out relation.
     - `|seen| == |unseen|`, and the seen fit contains `H_fit`.
     - Same seed gives the same split. A different seed gives a different split.
   - `key_space_metrics`: identity mapping gives cosine 1 and retrieval 1.
   - `out_of_span_fraction`: 0 for test rows inside the training span, and 1 for test rows orthogonal to it.
   - `paired_bootstrap_diff`: identical inputs give diff 0 with a CI containing 0. A known shift is recovered.
   - `key_sees_relation` on both prompt shapes.
2. `uv run --no-sync pytest -v` and `uv run --no-sync ruff check src scripts tests` both pass.
3. **Smoke test** on the baseline pair (`artifacts/`, gemma-2-2b ↔ Qwen2.5-1.5B) with `--repeats 1 --limit-pairs 32`. Check that the JSON is well-formed, that the controls are low, and that the unmapped relation P138 is reported.
4. **Path 1 run** (`HSA_OVERRIDE_GFX_VERSION=11.0.0`), logged to `artifacts/gemma3-12b_qwen3-8b/holdout_run.log`. It should take about 2 h. The sanity checks above must hold.
5. **Notebook:** execute it headless (`jupyter nbconvert --to notebook --execute --inplace`). It must run cleanly with the charts rendered. Commit it executed.
6. Update the README with the numbers, then commit (with the user's go-ahead).
