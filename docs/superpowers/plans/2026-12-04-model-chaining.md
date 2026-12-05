# Model Chaining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure whether Procrustes maps compose. Compare a two-hop chain Gemma-2-9B → Qwen3-8B → Gemma-3-12B (and its reverse) with the direct map, on identical test pairs and endpoint layers.

**Architecture:** Pure helpers go in a new `src/platos_key/chain.py`, CPU-tested: fact subsetting, key slicing, subject folds, map composition and statistics. `scripts/07_chain_prepare.py` builds the 3-model fact set and one key file per model. Gemma-2 keys are extracted; Gemma-3 and Qwen3 keys are sliced from Path 1. `scripts/08_chain_eval.py` runs the direct and hub sweeps on validation, then a 5-fold cross-fit test, and writes `chain_results.json`. A notebook and a README section report it.

**Tech Stack:** Python 3, numpy, torch/transformers (ROCm), pytest, ruff, plotly + nbconvert. Run everything with `uv run --no-sync`.

**Spec:** `docs/superpowers/specs/2026-12-04-model-chaining-design.md`

## Global Constraints

- Run commands with `uv run --no-sync …`. Set `HSA_OVERRIDE_GFX_VERSION=11.0.0` for model runs. No new dependencies.
- Models: A = `google/gemma-2-9b` (file name `gemma2`), B = `Qwen/Qwen3-8B-Base` (`qwen3`), C = `google/gemma-3-12b-pt` (`gemma3`). Forward = gemma2 → qwen3 → gemma3; reverse = gemma3 → qwen3 → gemma2. Qwen3 is always the hub.
- Path 1 directory: `artifacts/gemma3-12b_qwen3-8b/`. There, `keys_donor.npz` holds Gemma-3 keys and `keys_recipient.npz` holds Qwen3 keys.
- Output directory: `artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b/`, with `chain_facts.json`, `chain_rows.npz`, `keys_{gemma2,qwen3,gemma3}.npz`, `chain_results.json` and `chain_run.log`.
- Subject identity is `rec.subject.strip().lower()`. Record order is `train + val + test`, and key rows follow it. The cross-fit pool is `train + test`; val is used only for layer selection.
- Gemma-2 key layers: stride 3 → `[0, 3, …, 39, 41]` (use step 2's `_select_layers` rule).
- Sweeps use `fit_procrustes(..., fast_svd=True)` and `evaluate_swaps_fast`. Test fits use `fit_procrustes` without `fast_svd`, and test scoring uses `evaluate_swaps_exact(..., max_examples=0, return_per_pair=True)`.
- Defaults: `--n-folds 5`, `--seed 42`, `--batch-size 16`, `--max-new-tokens 5`. Fold f's pair seed and control seeds are `seed + f`. Bootstrap uses 2,000 resamples with `seed=0`.
- **Disjoint halves (revision after the Task 5 smoke run, see the spec).** Every fit set (train for the sweeps, a fold's fit facts for the test) is split by subject into H1 / H2 with `subject_halves(records, seed)`. Hop 1 and `direct` are fit on H1, hop 2 on H2; `direct_full`, `path1_repro` and `path1_repro_B` on H1 ∪ H2. Halves seed: `seed` for the sweeps, `seed + f` for fold f. `chain_random_hub` replaces the hub keys with `np.random.default_rng(seed + f).standard_normal((n_records, d_hub))` (float32).
- Verdict: `chain / direct ≥ 0.8` → `"composes"`. Otherwise, if the chain's Wilson CI lower bound is above every control's upper bound (`control_random`, `control_shuffled`, `chain_shuffled_hop1`, `chain_random_hub`) → `"partly_composes"`. Otherwise → `"does_not_compose"`.
- Compounding reading: predicted = `self_swap × r1 × r2`, with `r1 = hop1_only / self_swap_B` and `r2 = hop2_only / self_swap`. Predicted below the chain CI → `"better_than_compounding"`; inside it → `"matches_compounding"`; above it → `"worse_than_compounding"`; undefined → `"undefined"`.
- Key-space compounding (added after the second smoke run): `key_space_compounding(fold_rows)` in `chain.py` pools per-fold `key_space` for `hop1` (hop 1 output vs hub true keys, centred by `hop1.mu_b`), `hop2_only` and `chain` by `n_test_facts`; predicted top-1 = hop1 × hop2, read with `compounding_reading` against the chain's top-1 Wilson CI. Stored at `summary["key_space_compounding"]`. Tests: `test_key_space_compounding_pools_by_facts_and_predicts`, `test_key_space_compounding_reads_worse_than_compounding`.
- Position-0 facts (added after the first full run): step 8 drops facts with `find_last_subject_token(prompt, subject, tok) == 0` under any of the three tokenizers, via `drop_fact_rows(idx, records, fact_ids)` in `chain.py` (test `test_drop_fact_rows_removes_listed_facts_per_split`), before layer selection and folds. Config records `dropped_position0` and `n_facts_kept`.
- Progress prints use `flush=True`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Sliced keys that don't line up with the chain facts.** A row index out of range, or a count that differs from the split, raises a `ValueError` naming the split. It never slices silently. *(Task 1 test `test_slice_keys_rejects_out_of_range_rows`.)*
2. **Hop maps fit with different hub means.** The composed map must equal applying the two maps in sequence even when hop 1's output mean differs from hop 2's input mean. *(Task 2 test `test_compose_matches_sequential_with_different_hub_means`.)*
3. **An empty condition or a direct rate of 0.** Rates are NaN with `n = 0`, retention is `None`, and the verdict falls through to the CI rule without a crash. *(Task 3 tests `test_rate_with_ci_empty` and `test_chain_verdict_undefined_retention`.)*
4. **A misaligned slice in the real data.** The re-extraction check aborts step 7 if any of the 16 rows has cosine < 0.999 with its fresh key. *(Task 1 test `test_check_key_alignment_raises_on_low_cosine`; Task 4 run.)*
5. **A fold whose facts produce no swap pairs for some relation.** That relation simply contributes no rows; the run continues. *(Task 5 smoke run with `--limit-pairs`.)*

---

### Task 1: Fact subsetting, key slicing and the alignment check

**Files:**
- Create: `src/platos_key/chain.py`
- Test: `tests/test_chain.py`

**Interfaces:**
- Produces:
  - `subset_splits(splits: dict[str, list[FactRecord]], keep_fact_ids: set[int]) -> tuple[dict[str, list[FactRecord]], dict[str, np.ndarray]]`: kept records per split, order preserved, plus int64 row indices into each original split.
  - `slice_keys(npz: Mapping[str, np.ndarray], rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]`: returns `layers`, `num_layers` and `{split}_L{layer}` = original rows. Raises `ValueError` naming the split if any index is ≥ that split's row count.
  - `check_key_alignment(sliced: np.ndarray, fresh: np.ndarray, min_cos: float = 0.999) -> float`: returns the minimum row cosine, and raises `ValueError` if it is below `min_cos`.

- [ ] **Step 1: Write the failing tests** in `tests/test_chain.py`. Use a `_fact(fid, rel, subject, prompt, target)` helper like `tests/test_holdout.py`.
  - `test_subset_splits_keeps_order_and_rows`: splits `train=[f1,f2,f3]`, `val=[f4]`, `test=[f5,f6]` with keep `{1,3,6}` → `train == [f1, f3]`, `rows["train"] == [0, 2]`, `val == []`, `rows["val"] == []`, `test == [f6]`, `rows["test"] == [1]`. Dtype int64.
  - `test_slice_keys_selects_rows_per_split`: npz with `layers=[0,2]`, `num_layers=3`, `train_L0 = arange(12).reshape(4,3)` and similar → slicing `train` rows `[3,1]` gives rows 3 and 1 in that order for both layers. `layers` and `num_layers` are passed through.
  - `test_slice_keys_rejects_out_of_range_rows`: a row index of 4 on a 4-row split → `ValueError` whose message contains `'train'`.
  - `test_check_key_alignment_raises_on_low_cosine`: identical matrices → returns ≈1.0. A copy with one row negated → `ValueError`.
- [ ] **Step 2: Run** `uv run --no-sync pytest tests/test_chain.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** the three functions in `src/platos_key/chain.py`.
- [ ] **Step 4: Run** the same command. Expected: 4 passed.
- [ ] **Step 5: Commit** `git add src/platos_key/chain.py tests/test_chain.py && git commit -m "Add chain fact subsetting, key slicing and alignment check"`.

---

### Task 2: Subject folds and map composition

**Files:**
- Modify: `src/platos_key/chain.py`
- Test: `tests/test_chain.py`

**Interfaces:**
- Consumes: `ProcrustesMap`, `fit_procrustes` and `apply_procrustes` from `platos_key.procrustes`.
- Produces:
  - `subject_folds(records: Sequence[FactRecord], n_folds: int, seed: int) -> list[np.ndarray]`: sorted int64 index arrays into `records`. Assignment: sort the unique subjects, permute them with `np.random.default_rng(seed)`, and give the subject at position i to fold `i % n_folds`. Empty folds are dropped.
  - `compose_procrustes(first: ProcrustesMap, second: ProcrustesMap) -> ProcrustesMap`: an exact single map for `second(first(x))`, with `mu_a = first.mu_a`, `R = second.R @ first.R`, `scale = first.scale * second.scale`, `mu_b = second.mu_b + second.scale * (first.mu_b - second.mu_a) @ second.R.T` and `n_train = min(...)`.

- [ ] **Step 1: Write the failing tests.**
  - `test_subject_folds_partition_disjoint_and_deterministic`: 23 facts over 9 subjects (some repeated, mixed case and spaces) with `n_folds=5`. Every index appears exactly once; no subject key appears in two folds; the same seed gives identical arrays; a different seed gives a different assignment.
  - `test_compose_matches_sequential_with_different_hub_means`: random `X (40×6)`, `Y (40×8)`, `Z (40×5)`. Fit `m1 = fit(X, Y)` and `m2 = fit(Y + 3.0, Z)`, so the hub means differ. For new points `P (7×6)`, `apply(compose(m1, m2), P)` is allclose (atol 1e-10) to `apply(m2, apply(m1, P))`.
  - `test_compose_with_inverse_is_identity`: a random square orthogonal `Q (6×6)` and `Y = 2.5 * (X - X.mean(0)) @ Q.T + 1.0` with `X (50×6)`. Fit forward `X→Y` and backward `Y→X`; composing them maps new points to themselves (atol 1e-8).
- [ ] **Step 2: Run** `uv run --no-sync pytest tests/test_chain.py -q`. Expected: 3 new failures.
- [ ] **Step 3: Implement** `subject_folds` and `compose_procrustes`.
- [ ] **Step 4: Run** the same command. Expected: 7 passed.
- [ ] **Step 5: Commit** with the message "Add subject folds and Procrustes map composition".

---

### Task 3: Rates, verdict, compounding prediction and direction summary

**Files:**
- Modify: `src/platos_key/chain.py`
- Test: `tests/test_chain.py`

**Interfaces:**
- Consumes: `wilson_interval` from `platos_key.dark`; `paired_bootstrap_diff` and `holdout_verdict` from `platos_key.holdout`.
- Produces:
  - `C_CONDITIONS = ("direct", "chain", "self_swap", "hop2_only", "control_random", "control_shuffled", "chain_shuffled_hop1", "path1_repro")`
  - `B_CONDITIONS = ("hop1_only", "self_swap_B", "path1_repro_B")`
  - `CONTROLS = ("control_random", "control_shuffled", "chain_shuffled_hop1")`
  - `rate_with_ci(flags: Sequence[bool]) -> dict`: keys `rate`, `ci_lo`, `ci_hi`, `k`, `n`. Empty → NaN rates and `n = 0`.
  - `chain_verdict(retention: float | None, chain_ci: tuple[float, float], control_cis: Sequence[tuple[float, float]]) -> str`: wraps `holdout_verdict` and renames its labels to `composes` / `partly_composes` / `does_not_compose`.
  - `compounding_reading(predicted: float, chain_ci: tuple[float, float]) -> str`: values as in Global Constraints.
  - `summarize_direction(c_rows: Sequence[dict], b_rows: Sequence[dict]) -> dict`:
    - Row schema: `{"fold", "relation_id", "donor_fact_id", "recipient_fact_id", "exact": {cond: bool}, "first": {cond: bool}, "generated": {cond: str}}`. A condition missing from a row (e.g. `path1_repro` in reverse) is skipped.
    - Returns:
      - `exact` and `first`: `{cond: rate_with_ci}` over C and B conditions;
      - `retention_chain_vs_direct`, `retention_direct_vs_self`, `r1`, `r2`, `predicted_chain`: floats, or `None` when undefined;
      - `compounding`, `verdict`: strings;
      - `paired_diff`: `paired_bootstrap_diff(a=chain flags, b=direct flags, seed=0)`, as `{"diff", "lo", "hi"}`, so a positive diff means the chain beats direct.

- [ ] **Step 1: Write the failing tests.**
  - `test_rate_with_ci_empty`: `rate_with_ci([])["n"] == 0`, and its `rate` is NaN.
  - `test_rate_with_ci_counts`: `[True, False, True, True]` → `k == 3`, `n == 4`, `rate == 0.75`, and `ci_lo < 0.75 < ci_hi`.
  - `test_chain_verdict_labels`:
    - `chain_verdict(0.85, (0.1, 0.2), [(0.0, 0.05)]) == "composes"`
    - `chain_verdict(0.5, (0.1, 0.2), [(0.0, 0.05)]) == "partly_composes"`
    - `chain_verdict(0.5, (0.03, 0.1), [(0.0, 0.05)]) == "does_not_compose"`
  - `test_chain_verdict_undefined_retention`: `chain_verdict(None, (0.1, 0.2), [(0.0, 0.05)]) == "partly_composes"`.
  - `test_compounding_reading_cases`:
    - `(0.10, (0.15, 0.25)) → "better_than_compounding"`
    - `(0.20, (0.15, 0.25)) → "matches_compounding"`
    - `(0.30, (0.15, 0.25)) → "worse_than_compounding"`
    - `(nan, (0.15, 0.25)) → "undefined"`
  - `test_summarize_direction_end_to_end`: 10 C rows where `direct` is True on 6, `chain` on 3, `self_swap` on 8, `hop2_only` on 4 and every control False. 10 B rows where `hop1_only` is True on 5 and `self_swap_B` on 10. Expect:
    - `retention_chain_vs_direct == 0.5`
    - `r1 == 0.5`, `r2 == 0.5`
    - `predicted_chain == 0.8 * 0.5 * 0.5`
    - `verdict` in `{"partly_composes", "does_not_compose"}`
    - `paired_diff["diff"] == -0.3`
    - `"path1_repro" not in` the conditions with `n > 0` when no row carries it
- [ ] **Step 2: Run** `uv run --no-sync pytest tests/test_chain.py -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement** the constants and functions.
- [ ] **Step 4: Run** `uv run --no-sync pytest -q`. Expected: all pass (76 + 13).
- [ ] **Step 5: Commit** with the message "Add chain statistics, verdict and compounding prediction".

---

### Task 4: Step 7: build the 3-model fact set and keys

**Files:**
- Create: `scripts/07_chain_prepare.py`
- Output: `artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b/{chain_facts.json, chain_rows.npz, keys_gemma2.npz, keys_gemma3.npz, keys_qwen3.npz, prepare.log}`

**Interfaces:**
- Consumes: Task 1's `subset_splits`, `slice_keys` and `check_key_alignment`. Also `load_splits_json`, `save_splits_json` and `filter_alignable` from `data`; `load_model_and_tokenizer`, `check_recalled_mask`, `extract_subject_keys` and `get_decoder_layers` from `modeling`; and step 2's layer rule.
- Produces: the output files above. `chain_rows.npz` holds `train`, `val` and `test` row-index arrays into Path 1's splits.

- [ ] **Step 1: Write the script.**
  - Args: `--path1-dir` (default `artifacts/gemma3-12b_qwen3-8b`), `--new-model-id` (`google/gemma-2-9b`), `--new-name` (`gemma2`), `--layer-stride 3`, `--batch-size 16`, `--check-n 16`, `--check-layer 18`, `--seed 42`, `--output-dir` (default as above), `--device`.
  - Flow:
    1. Load Path 1 splits.
    2. Load Gemma-2-9B and run `filter_alignable` with its tokenizer, then `check_recalled_mask` over all three splits concatenated, to get the kept fact IDs.
    3. `subset_splits` the Path 1 splits.
    4. Extract Gemma-2 keys per split on the stride-3 grid, then free the model.
    5. Slice Path 1's donor npz into `keys_gemma3.npz` and its recipient npz into `keys_qwen3.npz`.
    6. Load Qwen3. Pick `--check-n` random chain facts (seed) and extract their keys at `--check-layer`. Call `check_key_alignment` against the matching sliced rows, and print the minimum cosine.
    7. Print per-split counts (facts, subjects, relations) and the recall rate.
- [ ] **Step 2: Lint** with `uv run --no-sync ruff check scripts/07_chain_prepare.py`. Expected: clean.
- [ ] **Step 3: Run it** in the background:

  ```bash
  export HSA_OVERRIDE_GFX_VERSION=11.0.0
  mkdir -p artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b
  uv run --no-sync python scripts/07_chain_prepare.py > artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b/prepare.log 2>&1
  ```

  Expected:
  - exit 0
  - 2,000–2,600 kept facts
  - the alignment check's minimum cosine ≥ 0.999
  - `keys_gemma2.npz` has 15 layers and row counts that match `chain_facts.json` in every split
- [ ] **Step 4: Commit** the script only (artifacts are git-ignored), with the message "Add step 7: three-model chain fact set and keys".

---

### Task 5: Step 8: chain evaluation script and smoke run

**Files:**
- Create: `scripts/08_chain_eval.py`

**Interfaces:**
- Consumes:
  - Tasks 1–3: `subject_folds`, `compose_procrustes`, `summarize_direction` and the condition constants.
  - From `holdout`: `load_aligned_keys` and `key_space_metrics`.
  - From `procrustes`: `fit_procrustes`, `apply_procrustes`, `fit_shuffled_procrustes` and `random_orthogonal_map`.
  - From `modeling`: `evaluate_swaps_fast`, `evaluate_swaps_exact`, `target_first_token_id` and `load_model_and_tokenizer`.
  - `build_swap_pairs`.
- Produces: `chain_results.json`, with these keys:
  - `config`: args, model IDs, grids and fact counts
  - `directions[dir]`:
    - `layers`: `{"src", "hub", "dst"}`
    - `direct_sweep`: matrix plus src and dst layer lists
    - `hub_sweep`: list of `{"hub_layer", "val_first"}`, plus `direct_val_first` for reference
    - `summary`: `summarize_direction`
    - `folds`: per fold `n_fit`, `n_h1`, `n_h2`, `n_pairs_c`, `n_pairs_b`, rates and `key_space` for `direct` / `direct_full` / `chain` / `chain_random_hub` / `hop2_only`
    - `pairs_c` and `pairs_b`: row schema from Task 3

> **Revision (2026-12-04, approved by the user):** the first smoke run showed a random-noise hub chaining as well as Qwen3 when every map shared fit facts (see the spec's anti-goals). Steps 0a–0c add the disjoint-halves design; Step 1 below is amended by the Global Constraints' "Disjoint halves" line.

- [ ] **Step 0a: Write failing tests in `tests/test_chain.py`.**
  - `test_subject_halves_disjoint_cover_and_deterministic`: on `_folds_records()`, `subject_halves(recs, seed=3)` returns two sorted int64 index arrays that partition `range(len(recs))`, share no subject, are both non-empty, and are identical on a second call.
  - `test_subject_halves_needs_two_subjects`: records with one subject raise `ValueError`.
  - `test_conditions_include_random_hub_and_direct_full`: `"chain_random_hub"` in `C_CONDITIONS` and `CONTROLS`; `"direct_full"` in `C_CONDITIONS`, not in `CONTROLS`.
  - `test_summarize_direction_random_hub_blocks_partly`: c_rows where chain = 3/10, direct = 6/10, other controls all False but `chain_random_hub` = 3/10 → verdict `"does_not_compose"`.
  - Extend `test_summarize_direction_end_to_end` with `direct_full` (i < 7) and assert `s["retention_chain_vs_direct_full"] == pytest.approx(3 / 7)`.
- [ ] **Step 0b: Run them.** Expected: FAIL (import error for `subject_halves`, then the assertions).
- [ ] **Step 0c: Implement in `chain.py`.** `subject_halves(records: Sequence[FactRecord], seed: int) -> tuple[np.ndarray, np.ndarray]` via `subject_folds(records, 2, seed)`, raising `ValueError` if fewer than two subjects. Add the two conditions and the control; add `retention_chain_vs_direct_full` to `summarize_direction`. Run `tests/test_chain.py`, then the full suite. Expected: PASS.

- [ ] **Step 1: Write the script.**
  - Args: `--chain-dir`, `--path1-results` (default `artifacts/gemma3-12b_qwen3-8b/results.json`), the three model IDs and names (defaults from Global Constraints), `--directions forward,reverse`, `--n-folds`, `--seed`, `--batch-size`, `--max-new-tokens`, `--limit-pairs` (caps pairs per fold and val pairs), `--layer-subset` (keep every Nth layer of each sweep grid; default 1), `--output` (default `<chain-dir>/chain_results.json`).
  - Per direction (src, hub, dst):
    1. **Load dst.** Compute first-token IDs for all records.
    2. **Direct sweep:** fit train src L → train dst L′, map val, and score with `evaluate_swaps_fast` on val pairs (`build_swap_pairs(val, seed, dst first ids)`). Take the argmax (L_src, L_dst).
    3. **Hub sweep:** for each hub layer, fit hop 1 (src L_src → hub L) and hop 2 (hub L → dst L_dst) on train, compose them and score on val. Take the argmax L_hub.
    4. **Cross-fit:** the pool is train + test; split it with `subject_folds`. For fold f, fit on the pool minus the fold; then build the fold's pairs and the maps:
       - pairs: `build_swap_pairs(fold records, seed + f, dst first ids)`
       - maps: direct, hop 1, hop 2, chain = compose(hop 1, hop 2), shuffled direct (seed + f), random from direct (seed + f), and `chain_shuffled_hop1` = compose(shuffled hop 1, hop 2)
       - forward only, `path1_repro`: fit Qwen3 L30 → Gemma-3 L12, with layers read from `path1_results["recipient_to_donor"]["best_transfer_layers"]`, apply it to the fold's Qwen3 keys, and swap at L12.

       Score every C condition with `evaluate_swaps_exact`. `hop2_only` applies hop 2 to the hub's true keys at L_hub. `self_swap` uses dst's true keys at L_dst. Compute `key_space_metrics` for direct, chain and hop2_only, using each map's `mu_b`. Print one progress line per fold.
    5. **Free dst and load hub.** For each fold, refit hop 1 (and in reverse `path1_repro_B`: Gemma-3 L20 → Qwen3 L18, from `path1_results["donor_to_recipient"]`). Build pairs with the hub's first-token IDs (`seed + f`) and score `hop1_only`, `self_swap_B` and `path1_repro_B` (reverse only).
    6. `summarize_direction`.

    Write the JSON, then print a summary line per direction: direct, chain, self_swap, the hops, R_chain, predicted vs observed, the verdict and the compounding reading.
- [ ] **Step 2: Lint.** Expected: clean.
- [ ] **Step 3: Smoke run.** Output goes to the scratchpad, not to `artifacts/`:

  ```bash
  uv run --no-sync python scripts/08_chain_eval.py --limit-pairs 24 --layer-subset 4 \
    --output /tmp/claude-1000/s/433893568249/scratchpad/chain_smoke.json
  ```

  Expected:
  - exit 0
  - both directions present
  - each fold has `n_pairs_c > 0` and `n_pairs_b > 0`
  - `path1_repro` only in forward and `path1_repro_B` only in reverse
  - controls ≤ about 15% (small n), and `chain_random_hub` ≤ about 15%
  - `direct_full` ≥ `direct` - a few points (more fit data should not hurt much)
  - the JSON loads and `summary.verdict` is set
- [ ] **Step 4: Commit** with the message "Add step 8: chain vs direct evaluation".

---

### Task 6: Full run

- [ ] **Step 1: Launch in the background**, about 2–3 h:

  ```bash
  export HSA_OVERRIDE_GFX_VERSION=11.0.0
  uv run --no-sync python scripts/08_chain_eval.py > artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b/chain_run.log 2>&1
  ```

- [ ] **Step 2: Check the spec's sanity checks.** If any fails, stop, report it and use superpowers:systematic-debugging.
  - `path1_repro` (forward) is within about 5 points of 40.1%, and `path1_repro_B` (reverse) within about 5 points of 18.5%.
  - `self_swap` for Gemma-3 (forward) is near 53.6%.
  - Controls are at about 1–5%, `chain_random_hub` included.

---

### Task 7: Notebook and README

**Files:**
- Create: `notebooks/05_model_chaining.ipynb`
- Modify: `README.md`

**Interfaces:**
- Consumes: `chain_results.json` (Task 5 schema). Follow `notebooks/04_relation_holdout.ipynb` for imports, the `ART` path pattern (env var `CHAIN_ART`), the palette and the condition labels.

- [ ] **Step 1: Write the notebook.** It has these sections, with plotly charts read only from JSON:
  1. intro and fact counts
  2. headline bars per direction (direct, chain, self-swap, hops, controls), with Wilson error bars
  3. hub-sweep curve with the direct reference line and the chosen L_hub marked
  4. observed vs predicted chain, with the compounding reading
  5. chain − direct paired bootstrap per direction
  6. the generation-as-family comparison: direct retention vs r1 and r2, with Path 1's 44.3% and 74.8% as references
  7. key-space table per fold
  8. examples where chain and direct disagree
- [ ] **Step 2: Execute** it from `notebooks/` with `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace 05_model_chaining.ipynb`. Expected: exit 0, and every code cell has output.
- [ ] **Step 3: Update the README.**
  - Add a "Model Chaining (Gemma-2 → Qwen3 → Gemma-3)" section after the holdout section. It contains:
    - a table per direction: layers, direct, chain, self-swap, hop 1, hop 2, predicted, R_chain, the verdict and the compounding reading
    - findings bullets
    - the runbook for steps 7–8
    - links to the spec and the notebook
  - Add a line to the intro.
  - Remove the chaining item from "Next Steps".
- [ ] **Step 4: Run `pytest` and `ruff check src scripts tests`.** Expected: clean. Then ask the user before committing the notebook and README with the message "Add model-chaining results, notebook and README section".
