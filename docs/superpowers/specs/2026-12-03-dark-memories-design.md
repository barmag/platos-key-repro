# Dark memories (knowledge injection) — Path 1

## Context

The README's next-steps list includes "Dark memories (knowledge injection)". The Plato's Key post (§3) defines dark memories as test facts the **donor recalls on a direct prompt but the recipient misses**, and that the recipient still *stores*. A miss qualifies if the recipient passes at least one of three checks:
1. correct with 3 in-context examples,
2. correct under a paraphrased prompt,
3. ranks the correct answer first among up to 50 same-relation answers.

56% of misses qualify. Swapping the recipient's own subject key for the donor's rotated and scaled key (recipient's own prompt, recipient swap layer) recovers **18%** of them (267/1,463). No control recovers more than 1.1%.

**Decided with the user:**
- Run all three checks on every miss.
- Report recovery **separately** for qualified misses (compare with the paper's 18%) and for misses that fail every check (true injection of facts the recipient probably doesn't store).
- Run on **Path 1 only** (`google/gemma-3-12b-pt` ↔ `Qwen/Qwen3-8B-Base`, both directions; both models are cached). The scripts take the model pair as an argument, so other pairs are just reruns.

**What exists today:**
- `scripts/01_filter_facts.py` computes donor recall over all of CounterFact, then recipient recall on the donor-recalled facts, and **discards the misses**.
- Recipient → donor misses need a full recall pass of the recipient over CounterFact.
- `NeelNanda/counterfact-tracing` (21,919 rows) has **no paraphrases**. The original `azhx/counterfact` (19,728 train + 2,191 test = 21,919) has `paraphrase_prompts` (2 per case) plus `requested_rewrite.{subject, relation_id, target_true.str}` to join on.

## Approach

Two new pipeline steps mirror the existing 01/02/03 scripts and reuse their artifacts (`shared_facts.json`, `keys_*.npz`, `results.json`):
- **Step 04** finds misses in both directions.
- **Step 05** qualifies the misses and runs the swaps.

Rejected alternatives:
- **Bolting flags onto steps 01 and 03:** this would tangle the shared-fact pipeline. Step 01 would also need its recipient pass restructured.
- **One monolithic script:** long, mixed phases that can't be restarted cleanly.

### Design calls (mine; paper is silent unless noted)
- **Dark pool.** Any CounterFact fact the source model recalls and the destination model misses (same `check_recalled_mask` as step 01). Its tokens must be alignable in both tokenizers. Its subject must be **disjoint from shared train ∪ val** (lowercased and stripped, as in `split_by_subject`). The pool is capped at `--max-dark` (default 2000) per direction with a seeded sample, to bound cost. The paper only used its test split; we use all non-fit subjects for more statistical power.
- **Layers.** Fixed to each direction's `best_transfer_layers` in `results.json`: Gemma-3 L20 → Qwen3 L18, and Qwen3 L30 → Gemma-3 L12. The Procrustes map is fit on the shared-train keys already in `keys_*.npz`. Nothing is tuned on dark facts.
- **Few-shot check.** 3 examples written `prompt + target_true`, joined with `\n`. They are drawn (seeded) from **shared-train** facts of the same relation, with a different subject and a **different answer** (to stop copying). The check fails if fewer than 3 such examples exist.
- **Paraphrase check.** Passes if either paraphrase is recalled (same greedy exact-prefix check). Paraphrases come from `azhx/counterfact`, joined on (subject.strip, relation_id, target_true.strip). Unmatched facts count as a failed check, and the number unmatched is reported.
- **Rank check.** Candidates are the correct answer plus up to 49 other distinct `target_true` strings from the same relation across CounterFact (seeded). Each is scored by the **sum of answer-token log-probs** given the prompt. The prompt and answer are tokenized separately and their ids concatenated. The fact passes if the correct answer is rank 1. The full **rank** of the correct answer is stored for every fact, so the notebook can plot recovery against how close the recipient came to the answer.
- **Swap conditions** (each fact's own prompt, swap at the last subject token at `l_dst`):

  | Condition | Key swapped in |
  |---|---|
  | `rotated` | donor key mapped with `fit_procrustes` (rotation + scale) |
  | `recipient_own_key` | recipient's own captured key, which equals no swap; sanity check, should be ≈0 |
  | `control_random` | `random_orthogonal_map` |
  | `control_shuffled` | `fit_shuffled_procrustes` |
  | `control_wrong_subject` | rotated donor key of another dark fact with the same relation and a different answer/first token; guards against "the relation's majority answer" explaining a hit |

- **Metrics.**
  - Exact-prefix accuracy is the headline; first-token accuracy is also reported.
  - Each condition is reported over qualified / unqualified / all, with Wilson 95% CIs.
  - Also reported: the qualification rate overall and per check, and per-fact rows for later slicing.

## Changes

### `src/platos_key/data.py`
- Move `_filter_alignable` from `scripts/01_filter_facts.py` here as `filter_alignable(records, tokenizer)`. Step 01 imports it; its behaviour is unchanged.
- `load_counterfact_paraphrases() -> dict[tuple[str, str, str], list[str]]` loads `azhx/counterfact` (train + test).
- `save_dark_facts_json` / `load_dark_facts_json` store `{direction: [FactRecord]}` plus a `paraphrases` map keyed by `fact_id`.

### `src/platos_key/dark.py` (new, pure functions)
- `select_dark_candidates(records, src_mask, dst_mask, exclude_subjects, max_n, seed)`
- `build_fewshot_records(dark, shared_train, n_shots=3, seed)` returns `list[FactRecord | None]`. Each record has the few-shot prompt and the same target, so it feeds `check_recalled_mask` directly.
- `sample_answer_candidates(fact, answers_by_relation, n=50, seed)` returns a list with the correct answer at index 0.
- `wrong_subject_partner(records, first_token_ids, seed)` returns a partner index, or -1.
- `wilson_interval(k, n, z=1.96)`

### `src/platos_key/modeling.py`
- `score_continuations(model, prefix_ids, cont_ids_list, batch_size)` returns the summed log-prob for each continuation. It works on token ids and is padding-safe, so it is testable without a tokenizer.
- `rank_correct_answer(model, tokenizer, records, candidates_per_record, batch_size)` returns the 1-based rank of the correct answer (index 0) for each record.
- `evaluate_swaps_exact(..., return_per_pair: bool = False)`: when true, it adds `per_pair: [{"exact", "first", "generated"}]`. The default leaves step 03 output unchanged.
- `swap_next_token_topk(model, tokenizer, prompt, subject, key, layer, k=5)` returns the top-k next tokens and their probabilities with `key` swapped in at the last subject token. It reuses `make_residual_swap_hook` and is used by the notebook demo.

### `scripts/04_find_dark_facts.py` (new)
- **Args:** `--facts-path` (shared), `--donor-id`, `--recipient-id`, `--max-dark`, `--batch-size`, `--seed`, `--output`. The output defaults to `<artifacts-dir>/dark_facts.json`.
- **Steps:**
  1. Load CounterFact and the paraphrases.
  2. Keep facts alignable in both tokenizers.
  3. Load the donor and compute its recall mask. Unload it, then do the same for the recipient (2 loads).
  4. Build the candidates for both directions and save them.
- **Printed summary:** recall counts, the both-recalled count (a sanity check against the 2,959 shared facts), the candidates per direction, and the paraphrase join coverage.

### `scripts/05_eval_dark_memories.py` (new)
- **Args:** `--artifacts-dir`, `--facts-path`, `--dark-facts-path`, `--donor-id`, `--recipient-id`, `--batch-size`, `--max-new-tokens 5`, `--n-shots 3`, `--n-rank-candidates 50`, `--seed`.
- **Directions:** the same as step 03.
- **Per direction:**
  1. Load the source model and extract its keys at `l_src` with `extract_subject_keys`. Unload it.
  2. Load the destination model and extract its own keys at `l_dst`.
  3. Run the three qualification checks: few-shot and paraphrase via `check_recalled_mask`, then `rank_correct_answer`.
  4. Fit the maps and controls as in `03_sweep_and_eval.py`.
  5. Build self-pairs (`SwapPair` with `donor_idx == recipient_idx`) and run `evaluate_swaps_exact` with `return_per_pair=True`. The wrong-subject control is run on the subset that has a partner.
- **Writes:**
  - `dark_results.json`: aggregates with CIs, plus one row per fact (id, relation, subject, prompt, target, each check, rank of the correct answer, and, per condition, exact / first-token / generated text).
  - `dark_keys.npz`: per direction, the fact ids, the `l_dst` layer, the swap keys for each condition (rotated, own, random, shuffled) and the wrong-subject partner index. It lets the notebook demo run with only the recipient model loaded.
- Then it prints a summary table and sample recoveries.

### `notebooks/03_dark_memories.ipynb` (new; plotly, same style and `PALETTE` as notebook 02)
1. **Intro.** What a dark memory is, the paper's numbers, and the runbook for steps 04 and 05.
2. **Funnel per direction.** CounterFact → source recalls → destination misses → subject-disjoint → capped → qualified → recovered.
3. **Qualification.** The pass rate for each check, and the count for each combination of checks.
4. **Headline chart.** Exact-prefix recovery for each condition, grouped into qualified / unqualified / all, with Wilson CI error bars. It has reference lines at the paper's 18% and ≤1.1%, and the shared-test `rotated_best` from `results.json` for context.
5. **Recovery by closeness.** Recovery against the rank of the correct answer among 50 (near-misses vs. facts the recipient doesn't know), and recovery per relation with n shown, which exposes majority-answer effects.
6. **Example tables.** Recovered qualified facts, recovered unqualified facts (true injection candidates), and failures. These always render from the JSON.
7. **Live demo**, opt-in via `RUN_LIVE_DEMO = False` at the top of the section:
   - It loads only the recipient for the chosen direction, plus `dark_keys.npz`.
   - An `ipywidgets` UI offers: direction; a group filter (qualified/unqualified × recovered/not); a fact dropdown showing "subject — prompt → answer"; and a Run button.
   - It shows the greedy continuation with the own key, the rotated donor key, the wrong-subject key and the random rotation, plus a plotly bar chart of the top-5 next-token probabilities for own vs. rotated.
   - A plain `demo(fact_id)` function works without widgets.
- **Dependency:** add `ipywidgets` to `pyproject.toml` (it isn't installed yet), then `uv lock` and `uv sync --extra rocm --extra dev`.

### Docs
- **README:** add a "Dark Memories (Path 1)" section:
  - Results table: direction, n misses, % qualified (with each check), recovery on qualified / unqualified / all, and the 4 controls.
  - The paper's comparators: 56%, 18%, ≤1.1%.
  - Runbook commands.
- **"Next Steps":** move dark memories out of this list.
- **Design note:** on approval, save this design as `docs/superpowers/specs/2026-12-03-dark-memories-design.md`.

## Reused as-is
- `check_recalled_mask`, `extract_subject_keys`, `evaluate_swaps_exact`, `load_model_and_tokenizer`, `target_first_token_id` (`modeling.py`)
- `fit_procrustes`, `apply_procrustes`, `random_orthogonal_map`, `fit_shuffled_procrustes` (`procrustes.py`)
- `load_counterfact`, `find_last_subject_token`, `load_splits_json`, `SwapPair` (`data.py`)

## Verification
1. **TDD unit tests** (CPU, no downloads), in a new `tests/test_dark.py`:
   - candidate selection: `src ∧ ¬dst`, case-insensitive subject exclusion, deterministic cap
   - few-shot builder: same relation; excludes the same subject and the same answer; returns None when examples are short; deterministic
   - answer sampler: correct answer first, unique, ≤ n
   - wrong-subject partner: same relation, different answer and first token, never itself
   - Wilson CI: known values
   - `score_continuations` on a tiny random `from_config` model: batched and padded scores match unbatched scores
2. `uv run --no-sync pytest -v` and `uv run --no-sync ruff check src scripts tests` both pass.
3. **Smoke test:** run step 04 on `gemma-2-2b ↔ Qwen2.5-1.5B` (baseline artifacts in `artifacts/`) with `--max-dark 64`, then step 05. Check that `recipient_own_key` comes out at about 0%, the JSON is well-formed, and the results split by qualification.
4. **Path 1 runs** (`HSA_OVERRIDE_GFX_VERSION=11.0.0`), logged to `artifacts/gemma3-12b_qwen3-8b/run.log`:
   - **Step 04 recall sanity:** the both-recalled set should be nearly the same as the 2,959 shared facts, allowing for bf16 batch-shape noise. Report the overlap.
   - **Step 05 sanity:** `recipient_own_key` should be ≈0%, and the controls should be ≲ a few %. `rotated` is compared with the paper's 18% on the qualified set.
5. **Notebook:**
   - Execute it headless with the demo off: `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace notebooks/03_dark_memories.ipynb`. It must run cleanly, with charts rendered.
   - Then turn the demo on, run it once for each direction, and check that a known recovered fact reproduces its recorded generation for the own key and the rotated key. Commit the notebook executed with the demo off, as notebooks 01/02 are.
6. Update the README with the numbers and a pointer to the notebook, then commit (with the user's go-ahead).
