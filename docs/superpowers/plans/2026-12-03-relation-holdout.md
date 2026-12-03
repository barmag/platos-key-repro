# Unseen-Relation Holdout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how much Procrustes key transfer survives on relations (lenient) and subject types (strict) absent from the fit, against a size-matched fit on identical test pairs.

**Architecture:** Pure fold-building, diagnostics and statistics go in a new `src/platos_key/holdout.py` (CPU-tested). A new step `scripts/06_relation_holdout.py` reuses the step-2 keys and step-3 layers, loads only the recipient model per direction, and writes `holdout_results.json`. A notebook and a README section report the results.

**Tech Stack:** Python 3, numpy, torch/transformers (ROCm), pytest, ruff, plotly + nbconvert. Run everything with `uv run --no-sync`.

**Spec:** `docs/superpowers/specs/2026-12-03-relation-holdout-design.md`

## Global Constraints

- Run commands with `uv run --no-sync …`. Set `HSA_OVERRIDE_GFX_VERSION=11.0.0` for model runs.
- No new dependencies.
- Subject identity is always `rec.subject.strip().lower()`.
- Record order is `splits["train"] + splits["val"] + splits["test"]`, and key rows are concatenated in the same order.
- Layers come from `results.json[direction]["best_transfer_layers"]`. Directions are `"donor_to_recipient"` (src = donor) and `"recipient_to_donor"` (src = recipient).
- Final fits use `fit_procrustes(...)` without `fast_svd`.
- Exact-prefix accuracy is the headline. First-token accuracy is reported alongside.
- Defaults: `--n-folds 5`, `--repeats 3`, `--seed 42`, `--batch-size 16`, `--max-new-tokens 5`. Repeat seed = `seed + 1000*repeat`. Fold seed = repeat seed + fold index. Bootstrap uses 2,000 resamples.
- Verdict thresholds: `R ≥ 0.8` → `"carries_over"`. Otherwise, if the unseen Wilson CI lower bound is above the stronger control's CI upper bound → `"partly"`. Otherwise → `"does_not_carry_over"`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A held-out relation too small to pair** (P463: 3 facts, P740: 4) yields no swap pairs. The fold still runs, the relation shows `n_pairs = 0`, and nothing divides by zero. *(Task 4 test `test_summarize_condition_handles_zero_pairs`; Task 5 smoke run.)*
2. **`rotated_seen` pooled at 0** would make `R` undefined. In that case `R` is `None` and the verdict falls through to the CI rule, with no crash. *(Task 3 test `test_holdout_verdict_with_undefined_retention`.)*
3. **Keys that don't line up with records:** the npz row count differs from the split size, or the best layer is not in the npz grid. The run aborts with a message naming the split or layer. It never silently misaligns. *(Task 5 test `test_load_aligned_keys_rejects_row_mismatch_and_missing_layer`.)*
4. **A relation that isn't in the subject-type table** (P138 in the baseline pair) is never held out in the strict scheme and stays in every fit. *(Task 1 test `test_subject_type_folds_reports_unmapped_and_never_holds_them_out`.)*
5. **A subject shared across relations** (38 Path 1 subjects) never ends up in both a fit and the test set. *(Task 2 test `test_fold_subjects_disjoint_with_cross_relation_subject`.)*

---

### Task 1: Fold assignment

**Files:**
- Create: `src/platos_key/holdout.py`
- Test: `tests/test_holdout.py`

**Interfaces:**
- Consumes: `FactRecord` (`platos_key.data`).
- Produces:
  - `SUBJECT_TYPE_GROUPS: dict[str, tuple[str, ...]]`
  - `subject_type_folds(records: Sequence[FactRecord]) -> tuple[list[tuple[str, frozenset[str]]], list[str]]`. Returns `(group_name, relation_ids)` for each group present in `records`, in table order, plus the sorted unmapped relation IDs.
  - `relation_id_folds(records: Sequence[FactRecord], n_folds: int = 5) -> list[tuple[str, frozenset[str]]]`. Names are `"rel_fold_{i}"`. Empty folds are dropped.
  - `key_sees_relation(rec: FactRecord) -> bool`

- [ ] **Step 1: Write the failing tests** in `tests/test_holdout.py`. Copy the `_fact(fid, rel, subject, prompt, target)` helper from `tests/test_dark.py`.
  - `test_subject_type_groups_match_spec_table`: the table's groups and relations equal the spec's exactly:
    - `person`: P27 P103 P19 P20 P937 P108 P1303 P641 P413 P106 P101 P136 P39 P463 P140
    - `product`: P178 P176 P127
    - `place`: P37 P17 P30 P36 P131 P276
    - `work`: P364 P449 P495 P407
    - `organization`: P159 P740

    No relation appears in two groups.
  - `test_subject_type_folds_reports_unmapped_and_never_holds_them_out`: the records cover P27, P178 and P138. The result has 2 folds, `person` → {P27} and `product` → {P178}, and unmapped is `["P138"]`. P138 is in no fold.
  - `test_relation_id_folds_partition_and_balance`: 7 relations with counts [50, 40, 30, 20, 10, 5, 5] and `n_folds=3`. The union is all 7, the folds are pairwise disjoint, and `max(fold facts) - min(fold facts) <= 50`. Two calls give equal output.
  - `test_relation_id_folds_greedy_order`: counts A=10, B=8, C=3, D=2 with `n_folds=2` give `[{A, D}, {B, C}]`, i.e. 12 vs 11.
  - `test_key_sees_relation_both_prompt_shapes`: `"Toyota Tundra is developed by"` with subject `"Toyota Tundra"` → False. `"The mother tongue of Danielle Darrieux is"` with subject `" Danielle Darrieux"` → True.

- [ ] **Step 2: Run `uv run --no-sync pytest tests/test_holdout.py -v`.** Expected: FAIL with ImportError.

- [ ] **Step 3: Implement the four names in `src/platos_key/holdout.py`.**
  - Greedy rule for `relation_id_folds`: sort by (−count, relation_id), then place each relation in the fold with the fewest facts (ties → lowest index).
  - `key_sees_relation` is `rec.prompt.find(rec.subject.strip()) > 0`.

- [ ] **Step 4: Run `uv run --no-sync pytest tests/test_holdout.py -v`.** Expected: PASS.

- [ ] **Step 5: Commit** `src/platos_key/holdout.py` and `tests/test_holdout.py` with the message "Add relation and subject-type fold assignment for holdout".

---

### Task 2: One fold's split

**Files:**
- Modify: `src/platos_key/holdout.py`
- Test: `tests/test_holdout.py`

**Interfaces:**
- Consumes: Task 1's fold tuples.
- Produces:
  - `@dataclass(frozen=True) class HoldoutFold` with fields `name: str`, `heldout_relations: frozenset[str]`, `test_idx: np.ndarray`, `seen_heldout_idx: np.ndarray` (= `H_fit`), `unseen_fit_idx: np.ndarray`, `seen_fit_idx: np.ndarray`. All index arrays are sorted `int64` arrays of indices into `records`.
  - `build_holdout_fold(records: Sequence[FactRecord], name: str, heldout_relations: frozenset[str], seed: int) -> HoldoutFold`

- [ ] **Step 1: Write the failing tests.** Use a fixture of 3 relations: R1 and R2 held out, R3 kept. Each has 6 subjects with 1 fact per subject. Add one subject `"Shared"` that appears under both R1 and R3.
  - `test_fold_test_contains_only_heldout_relations`
  - `test_fold_subjects_disjoint_with_cross_relation_subject`: subjects of `test_idx` ∩ subjects of `unseen_fit_idx` = ∅. Same for `seen_fit_idx`. The `"Shared"` fact under R3 is in neither fit.
  - `test_fold_unseen_fit_excludes_heldout_relations`
  - `test_fold_seen_fit_is_size_matched_and_contains_h_fit`: `len(seen_fit_idx) == len(unseen_fit_idx)` and `set(seen_heldout_idx) <= set(seen_fit_idx)`.
  - `test_fold_ceil_half_subjects_go_to_test`: a relation with 5 subjects puts 3 in test and 2 in `H_fit`. A relation with 1 subject puts 1 in test and 0 in `H_fit`.
  - `test_fold_seed_determinism`: the same seed gives equal arrays. Seeds 0 and 1 give different `test_idx`.
  - `test_fold_rejects_unmatchable_size`: `ValueError` when `|O| <= |H_fit|`.

- [ ] **Step 2: Run the tests.** Expected: FAIL.

- [ ] **Step 3: Implement `HoldoutFold` and `build_holdout_fold`** following the spec's "One fold" steps 1–4.
  - Use a single `np.random.default_rng(seed)` for both the per-relation subject permutation (relations in sorted order) and the O subsample.
  - Raise `ValueError` if `len(O) <= len(H_fit)`.

- [ ] **Step 4: Run the tests.** Expected: PASS.

- [ ] **Step 5: Commit** with the message "Add size-matched holdout fold construction".

---

### Task 3: Key-space diagnostics, bootstrap and verdict

**Files:**
- Modify: `src/platos_key/holdout.py`
- Test: `tests/test_holdout.py`

**Interfaces:**
- Produces:
  - `key_space_metrics(mapped: np.ndarray, true: np.ndarray, mu_b: np.ndarray) -> dict[str, float]` with keys `"cosine"` and `"top1_retrieval"`.
  - `out_of_span_fraction(train_src: np.ndarray, test_src: np.ndarray) -> float`
  - `paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]` with keys `"diff"` (= mean(a) − mean(b)), `"lo"` and `"hi"` (2.5 and 97.5 percentiles).
  - `holdout_verdict(retention: float | None, unseen_ci: tuple[float, float], control_cis: Sequence[tuple[float, float]]) -> str`. Returns one of `"carries_over"`, `"partly"` or `"does_not_carry_over"`.

- [ ] **Step 1: Write the failing tests.**
  - `test_key_space_metrics_identity`: `mapped == true` (random 20×8) gives cosine ≈ 1.0 and top1 = 1.0.
  - `test_key_space_metrics_permuted_rows_retrieval_zero`: mapped is true with its rows cyclically shifted by one, so top1 = 0.0.
  - `test_out_of_span_fraction_inside_and_orthogonal`: train rows span e1 and e2 in R^4 (with the train mean at 0). Test rows in span(e1, e2) → ≈ 0.0. Test rows along e3 → ≈ 1.0.
  - `test_paired_bootstrap_identical_inputs`: diff = 0, and lo ≤ 0 ≤ hi.
  - `test_paired_bootstrap_recovers_shift`: a is all True and b is True on 50% of rows (n = 400), giving diff = 0.5 with lo > 0.4.
  - `test_holdout_verdict_rules`:
    - `(0.85, (0.1, 0.2), [(0.0, 0.05)])` → `"carries_over"`
    - `(0.5, (0.1, 0.2), [(0.0, 0.05)])` → `"partly"`
    - `(0.5, (0.03, 0.08), [(0.0, 0.05)])` → `"does_not_carry_over"`
  - `test_holdout_verdict_with_undefined_retention`: `(None, (0.1, 0.2), [(0.0, 0.05)])` → `"partly"`.

- [ ] **Step 2: Run the tests.** Expected: FAIL.

- [ ] **Step 3: Implement the four functions.**
  - Cosine and retrieval are computed on vectors centred by `mu_b`.
  - `out_of_span_fraction`: centre both inputs by the train mean, get an orthonormal row-space basis from SVD of the centred train matrix (keep singular values > `1e-8 · s_max`), and return the mean over test rows of `‖x − Pxᵀ‖² / ‖x‖²`. Skip zero-norm rows.

- [ ] **Step 4: Run the tests.** Expected: PASS.

- [ ] **Step 5: Commit** with the message "Add holdout key-space diagnostics, paired bootstrap and verdict rule".

---

### Task 4: Aggregation over repeats

**Files:**
- Modify: `src/platos_key/holdout.py`
- Test: `tests/test_holdout.py`

**Interfaces:**
- Consumes: `wilson_interval` (`platos_key.dark`), `paired_bootstrap_diff`, `holdout_verdict`.
- Produces:
  - `summarize_condition(per_repeat: Sequence[tuple[int, int]]) -> dict[str, float]` takes `(k, n)` pooled over folds, one per repeat. It returns `{"rate", "min", "max", "ci_lo", "ci_hi", "n_per_repeat"}`, where `rate` is the mean of the per-repeat rates. The CI is `wilson_interval(round(rate * n_mean), n_mean)`, with `n_mean` the mean per-repeat n. This is my call: using the per-repeat sample size keeps the CI honest, because the repeats reuse the same facts. Any repeat with `n = 0` is dropped, and if every repeat has `n = 0` the result is all-NaN rates with `n_per_repeat = 0`.
  - `summarize_scheme(pair_rows: Sequence[dict], conditions: Sequence[str]) -> dict`. Each row has `"repeat"`, `"key_sees_relation"`, and `"exact"` / `"first"` sub-dicts keyed by condition. It returns:
    - `"exact"` and `"first"`: `{condition: summarize_condition(...)}`
    - `"retention_vs_seen"` (R, or None)
    - `"retention_vs_self_swap"`
    - `"paired_diff"`: a list of `paired_bootstrap_diff(seen, unseen, seed=repeat)` per repeat
    - `"verdict"`, from `holdout_verdict` using the `rotated_unseen` CI and the `control_random` and `control_shuffled` CIs
    - `"by_key_sees_relation"`: `{"true": {...}, "false": {...}}`, the same exact-rate summaries on each subset

- [ ] **Step 1: Write the failing tests.**
  - `test_summarize_condition_mean_and_range`: `[(10, 100), (20, 100), (30, 100)]` gives rate 0.2, min 0.1, max 0.3, n_per_repeat 100, and ci_lo < 0.2 < ci_hi.
  - `test_summarize_condition_handles_zero_pairs`: `[(0, 0)]` gives a NaN rate and n_per_repeat 0, without raising.
  - `test_summarize_scheme_retention_and_verdict`: build synthetic rows for 2 repeats × 100 pairs, with `rotated_seen` 40% correct, `rotated_unseen` 36%, `self_swap` 50% and controls 2%. Expect R ≈ 0.9, verdict `"carries_over"`, and 2 entries in `paired_diff`.

- [ ] **Step 2: Run the tests.** Expected: FAIL.

- [ ] **Step 3: Implement `summarize_condition` and `summarize_scheme`.**

- [ ] **Step 4: Run `uv run --no-sync pytest -v` and `uv run --no-sync ruff check src scripts tests`.** Expected: all tests pass and ruff is clean.

- [ ] **Step 5: Commit** with the message "Add holdout aggregation over folds and repeats".

---

### Task 5: Step-6 script and smoke run

**Files:**
- Create: `scripts/06_relation_holdout.py`
- Test: `tests/test_holdout.py` (the loader test only)

**Interfaces:**
- Consumes: everything in Tasks 1–4, plus:
  - `load_splits_json`, `build_swap_pairs`, `FactRecord`
  - `fit_procrustes`, `apply_procrustes`, `random_orthogonal_map`, `fit_shuffled_procrustes`
  - `load_model_and_tokenizer`, `target_first_token_id`, `evaluate_swaps_exact(..., return_per_pair=True)`
- Produces:
  - `load_aligned_keys(npz: Mapping[str, np.ndarray], split_sizes: dict[str, int], layer: int) -> np.ndarray`, in `src/platos_key/holdout.py`. It concatenates `train_L{layer}`, `val_L{layer}` and `test_L{layer}`. It raises `ValueError` naming the layer if a key is missing, or naming the split if a row count is wrong.
  - `artifacts-dir/holdout_results.json`, with the schema in the spec's "Writes `holdout_results.json`" section. The top-level keys are `config`, `summary`, `folds` and `pairs`.

- [ ] **Step 1: Write the failing test** `test_load_aligned_keys_rejects_row_mismatch_and_missing_layer`:
  - With a dict holding `train_L4` (3×2), `val_L4` (1×2) and `test_L4` (2×2) and sizes `{train: 3, val: 1, test: 2}`, the result has shape (6, 2) in order.
  - Sizes `{train: 3, val: 2, test: 2}` raise `ValueError` matching `"val"`.
  - `layer=8` raises a `ValueError` matching `"L8"`.

- [ ] **Step 2: Run it.** Expected: FAIL. Then implement `load_aligned_keys` and run it again. Expected: PASS.

- [ ] **Step 3: Write `scripts/06_relation_holdout.py`.**
  - **Args:** as in the spec (`--schemes` is comma-separated, `--limit-pairs` defaults to None).
  - **Per direction:**
    1. Load the recipient model once.
    2. Compute the recipient first-token IDs for all records.
    3. For each scheme: the folds come from `relation_id_folds` or `subject_type_folds`. Print the unmapped relations once.
    4. For each repeat, and each fold within it:
       - build the fold
       - fit the unseen, seen and shuffled maps on the fit indices (`warnings.catch_warnings()` to silence the rank-deficiency warning), and build the random map from the unseen fit with the fold seed
       - compute `key_space_metrics` and `out_of_span_fraction` on the test indices
       - build the pairs with `build_swap_pairs(test_records, seed=fold_seed, recipient_first_token_ids=...)`, then truncate to `--limit-pairs`
       - run the 5 conditions (`max_examples=0`)
       - append the fold row and the per-pair rows (fact IDs come from `test_records[pair.donor_idx].fact_id`, and the same for the recipient)
    5. `summarize_scheme` per scheme.
    6. Free the model as step 3 does.
  - **Printing:** one table per direction and scheme, with the conditions (exact %), R and the verdict.

- [ ] **Step 4: Smoke-run it on the baseline pair:**

  ```bash
  HSA_OVERRIDE_GFX_VERSION=11.0.0 uv run --no-sync python scripts/06_relation_holdout.py \
    --facts-path artifacts/shared_facts.json --artifacts-dir artifacts \
    --repeats 1 --limit-pairs 32 --output /tmp/claude-1000/s/433893568249/scratchpad/holdout_smoke.json
  ```

  Expected:
  - It completes for both directions and both schemes and prints `unmapped: ['P138']`.
  - The JSON loads, with keys `config`, `summary`, `folds` and `pairs`.
  - Every fold row has `n_test_pairs ≤ 32`.
  - The controls are low (≤ about 10% at n = 32).
  - No traceback.

- [ ] **Step 5: Run `pytest` and `ruff`.** Expected: clean. Then commit the script and the loader with the message "Add step 6: unseen-relation holdout evaluation".

---

### Task 6: Path 1 run

**Files:**
- Output: `artifacts/gemma3-12b_qwen3-8b/holdout_results.json`, `artifacts/gemma3-12b_qwen3-8b/holdout_run.log`

- [ ] **Step 1: Launch the run in the background.** It takes about 2 h.

  ```bash
  export HSA_OVERRIDE_GFX_VERSION=11.0.0
  uv run --no-sync python scripts/06_relation_holdout.py \
    --facts-path artifacts/gemma3-12b_qwen3-8b/shared_facts.json \
    --artifacts-dir artifacts/gemma3-12b_qwen3-8b \
    --donor-id google/gemma-3-12b-pt --recipient-id Qwen/Qwen3-8B-Base \
    > artifacts/gemma3-12b_qwen3-8b/holdout_run.log 2>&1
  ```

- [ ] **Step 2: Check the spec's sanity checks** in the printed summary:
  - `rotated_seen` is within about 5 points of step 3 (18.5% Gemma-3 → Qwen3, 40.1% Qwen3 → Gemma-3).
  - `self_swap` is near 41.7% / 53.6%.
  - The controls are at about 1–4%.
  - No unmapped relations.

  If any check fails, stop and report it before going on. Use superpowers:systematic-debugging.

---

### Task 7: Notebook and README

**Files:**
- Create: `notebooks/04_relation_holdout.ipynb`
- Modify: `README.md`

**Interfaces:**
- Consumes: the `holdout_results.json` schema (Task 5), plus `results.json` for the step-3 reference lines. Follow `notebooks/03_dark_memories.ipynb` for the imports, the `ART` path pattern, `PALETTE` and `COND_LABELS`.

- [ ] **Step 1: Write the notebook.** It has the 8 sections from the spec's notebook list, with plotly charts read only from JSON. Twins are labelled in the per-relation scatter: P178/P176, P103/P37/P364/P407, P27/P17/P495.

- [ ] **Step 2: Execute it** with `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace notebooks/04_relation_holdout.ipynb`. Expected: it exits 0, and every chart cell has output.

- [ ] **Step 3: Update the README.**
  - Add an "Unseen-Relation Holdout (Path 1)" section after Dark Memories. It contains:
    - a table of direction × scheme: `rotated_seen`, `rotated_unseen`, self-swap, random / shuffled, R and the verdict
    - findings bullets drawn from the notebook
    - the layer-selection caveat
    - the runbook command
    - a link to the spec and the notebook
  - Mention the new step in the intro sentence.
  - Remove the item from "Next Steps".

- [ ] **Step 4: Run `pytest` and `ruff`.** Expected: clean. Then ask the user before committing the notebook, the README and the results JSON with the message "Add unseen-relation holdout results, notebook and README section".
