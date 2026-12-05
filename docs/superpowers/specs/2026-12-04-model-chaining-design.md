# Model chaining — Gemma-2-9B → Qwen3-8B → Gemma-3-12B

## Context

Every experiment so far fits one Procrustes map (rotation + global scale) between two models. If the models' factual keys share one geometry, as the Platonic reading of Plato's Key claims, maps should **compose**: a key mapped A → B with one map and then B → C with another should work in C about as well as a key sent A → C directly. If each map only fits the quirks of its own pair, errors pile up along the chain, and the chained key does worse than the direct one, or no better than a control.

**Question (chosen by the user as the headline):** *Do Procrustes maps compose?* Concretely, how much of the direct A → C transfer does the two-step chain A → B → C keep, on the same test pairs?

**The three models (decided with the user):**
- **A / C:** `google/gemma-2-9b` and `google/gemma-3-12b-pt`. Two Gemma generations stand in for two families. Unlike Gemma-3 → Gemma-4, which share a tokenizer and have identical shapes, these two differ in tokenizer (only 51 of 256k token IDs match), depth and width (42 × 3584 vs 48 × 3840) and training data.
- **B (hub):** `Qwen/Qwen3-8B-Base`, a different family from both.
- Both directions are run: **forward** Gemma-2 → Qwen3 → Gemma-3, and **reverse** Gemma-3 → Qwen3 → Gemma-2.

**What already exists:**
- Path 1 (`artifacts/gemma3-12b_qwen3-8b/`): 2,959 facts recalled by Gemma-3 and Qwen3, split by subject into train / val / test (2,213 / 296 / 450). Keys at Gemma-3 layers 0, 4, …, 44, 47 and Qwen3 layers 0, 3, …, 33, 35, in the row order of `shared_facts.json`.
- Path 1 results: Gemma-3 → Qwen3 18.5% rotated / 41.7% self-swap; Qwen3 → Gemma-3 40.1% / 53.6% (exact prefix, test).
- `google/gemma-2-9b` weights: downloaded on 2026-12-04.
- Reusable code: `fit_procrustes` / `apply_procrustes` (maps between different widths work: `R` is `(d_b, d_a)`), `evaluate_swaps_fast` (first-token accuracy, used for sweeps), `evaluate_swaps_exact` (exact prefix, per pair), `build_swap_pairs`, `check_recalled_mask`, `filter_alignable`, `extract_subject_keys`, and from `holdout.py`: `key_space_metrics`, `paired_bootstrap_diff`, `wilson_interval` (via `dark.py`).

**Secondary question, answered by the same run:** does a new Gemma generation behave like a new family? The direct Gemma-2 ↔ Gemma-3 map's retention (rotated / self-swap) is compared with the cross-family pairs: Gemma-2 ↔ Qwen3 from this run, and Gemma-3 ↔ Qwen3 (44–75%) from Path 1.

## Goals, non-goals, anti-goals

- **Goal:** per direction, chain vs direct transfer on identical test pairs, with the endpoints held fixed, so that the only difference is the route through Qwen3.
- **Goal:** test a prediction fixed in advance: if errors compound, the chain keeps about (hop-1 retention × hop-2 retention) of self-swap.
- **Goal:** enough test pairs for the chain − direct difference to be resolved to about ±2 points.
- **Non-goal:** chains longer than three models, other hubs, or other families. The scripts take model IDs as arguments, so those are reruns.
- **Non-goal:** fitting a map on facts the models don't recall (the fit-size idea raised earlier).
- **Anti-goal:** giving the chain more layer tuning than the direct map. A chain that wins only because it was tuned over more layer combinations says nothing about composition.
- **Anti-goal:** a chain that works by relaying fact identity rather than by composing two maps. With fewer fit facts (~2,000) than key dimensions (3,584–4,096), two maps fit on the **same** facts compose into the direct map whatever the hub holds: in the step 8 smoke run a hub of random Gaussian noise chained as well as Qwen3 (top-1 retrieval 0.643 vs direct 0.667). So the two hops are fit on **disjoint** facts, and a random-hub chain is a control.
- **Anti-goal:** more fit data for the direct map than for each hop. The headline `direct` is fit on as many facts as each hop.

## Approaches considered

1. **Reuse the pairwise best layers.** Qwen3 sits at L30, its best sending layer from Path 1, and the first hop is forced to target it. Cheapest, but the first hop lands on a layer chosen for sending, not receiving.
2. **Same endpoints as the direct map; sweep only the hub layer. (Chosen.)** The direct A → C sweep picks (L_A, L_C). The chain uses the same L_A and L_C and tries each Qwen3 grid layer L_B on validation. Chain and direct differ only in the detour.
3. **Sweep all three layers for the chain.** About 2,200 combinations against 195 for the direct map; a good chain result could be extra tuning.

## Design

### Facts (step 7)

1. Start from Path 1's `shared_facts.json` (recalled by Gemma-3 and Qwen3).
2. Keep the facts that pass `filter_alignable` with the Gemma-2 tokenizer and that Gemma-2-9B recalls (`check_recalled_mask`, same settings as step 1).
3. **Keep Path 1's split assignment** for every kept fact (no re-split). Subjects stay disjoint across train / val / test.
4. Write `chain_facts.json` (same format as `shared_facts.json`) plus, per split, the row index of each kept fact in Path 1's split, so Path 1 keys can be sliced.

Expected size: about 2,000–2,500 facts. The 3-way overlap of Path 1 and the Gemma-4 pair was 2,647 of 2,959.

### Keys (step 7)

- **Gemma-2-9B:** extract keys for the chain facts with `extract_subject_keys`, layer stride 3: L0, 3, …, 39, 41 (15 layers).
- **Gemma-3 and Qwen3:** slice Path 1's `keys_donor.npz` / `keys_recipient.npz` by the saved row indices. No re-extraction.
- Write one npz per model (`keys_gemma2.npz`, `keys_qwen3.npz`, `keys_gemma3.npz`) in the existing format: `layers`, `num_layers`, `{train,val,test}_L{layer}`, rows in `chain_facts.json` order.
- **Check:** for 16 random chain facts, re-extract the Qwen3 key at one layer and compare it with the sliced row (max abs diff below bf16 noise). This catches a misaligned slice.

### Position-0 facts (revision after the first full run, approved by the user)

Step 8 drops every fact whose last subject token is at position 0 of the prompt under any of the three tokenizers (`find_last_subject_token(...) == 0`). Qwen3 adds no BOS token, so for a single-token subject at the start of the prompt its key is the attention-sink state: norms about 60× the median at L12–L24. In the first full run 10 such facts dominated the Frobenius-norm scale of whichever half held them: fold 4's hop 2 half had none, its scale came out 3.5× larger, and the chain's outputs were 4× too long (chain 16% / 15% against 25–39% in other folds). The rule drops exactly those 10 facts (Gemma-2 and Gemma-3 tokenizers: none). The dropped IDs are recorded in `chain_results.json`.

### Disjoint halves (revision after the smoke run)

Any fit set (train for layer selection; a fold's fit facts for the test) is split **by subject** into two halves, H1 and H2, with a fixed seed (`subject_halves`). Hop 1 (A → B) is fit on H1, hop 2 (B → C) on H2, and the headline direct map (A → C) on H1, so every map in the comparison sees the same number of facts and hop 2 never sees the facts hop 1 was fit on. This is also the realistic use of a hub: each spoke is fit on its own data. `direct_full`, fit on H1 ∪ H2, is reported as an extra reference line.

### Layer selection (step 8, on validation, maps fit on train halves)

Per direction (A → C via B):
1. **Direct sweep:** fit A L_a → C L_c on train H1 for every grid pair. Score on val pairs swapped into C with `evaluate_swaps_fast`, as step 3 does. Pick (L_A, L_C) by argmax.
2. **Hub sweep:** for each Qwen3 grid layer L_b, fit hop 1 (A L_A → B L_b) on train H1 and hop 2 (B L_b → C L_C) on train H2. Map val keys through both, swap into C at L_C, and score with `evaluate_swaps_fast`. Pick L_B by argmax.
3. Save both sweep matrices for the notebook.

### Test: 5-fold cross-fit by subject (step 8)

The pool is **train ∪ test** of the chain facts; val is used only for layer selection. Its subjects are split into 5 folds with a fixed seed. For each fold, the other four folds' facts are the fit set, split into halves H1 / H2 as above, and the fold's facts are tested. Every pool fact is tested exactly once; each half-fit is about 40% of the pool (≈980 facts).

Conditions, swapped into C at L_C, exact prefix with `evaluate_swaps_exact(..., return_per_pair=True)`, on the same pairs (`build_swap_pairs` on the fold's facts with C's first-token IDs):

| Condition | Key put into C |
|---|---|
| `direct` | A L_A → C L_C map, fit on H1 |
| `direct_full` | A L_A → C L_C map, fit on H1 ∪ H2 (reference only) |
| `chain` | hop 2 (B L_B → C L_C, fit on H2) ∘ hop 1 (A L_A → B L_B, fit on H1) |
| `self_swap` | C's own key at L_C |
| `hop2_only` | hop 2 applied to B's **true** key at L_B: the second hop alone |
| `control_random` | random orthogonal map shaped like `direct` |
| `control_shuffled` | direct map fit on shuffled H1 pairs |
| `chain_shuffled_hop1` | hop 2 ∘ (hop 1 fit on shuffled H1 pairs): does the chain need a real first hop? |
| `chain_random_hub` | the chain with Qwen3's keys replaced by random Gaussian vectors of Qwen3's width (fixed seed per fold), hops fit on H1 / H2 as usual: does the chain need a real hub? |
| `path1_repro` | forward only: Qwen3 L30 → Gemma-3 L12 map fit on H1 ∪ H2, applied to Qwen3's true keys, swapped into Gemma-3 at L12 (Path 1's layers and fit size) |

**Hop 1 alone** needs B loaded. With B as recipient, on pairs built with B's first-token IDs from the same fold facts:
- `hop1_only`: hop 1 (fit on H1) key swapped into B at L_B;
- `self_swap_B`: B's own key at L_B;
- `path1_repro_B` (reverse only): Gemma-3 L20 → Qwen3 L18 map fit on H1 ∪ H2, applied to Gemma-3's true keys, swapped into Qwen3 at L18 (Path 1's layers).

### Statistics and the pre-registered reading

- Rates per condition pooled over folds, with Wilson 95% CIs.
- **Chain retention** R_chain = chain / direct (both at half fit size). Paired bootstrap (2,000 resamples) on chain − direct over the same pairs. chain / direct_full is reported alongside.
- **Verdict (fixed now):**
  - R_chain ≥ 0.8 → **composes**;
  - otherwise, chain's CI lower bound above every control's upper bound (`control_random`, `control_shuffled`, `chain_shuffled_hop1`, `chain_random_hub`) → **partly composes**;
  - otherwise → **does not compose**.
- **Compounding prediction (fixed now):** r1 = hop1_only / self_swap_B, r2 = hop2_only / self_swap; predicted chain rate = self_swap × r1 × r2. If the prediction lies below the chain's Wilson CI → **better than compounding**; inside it → **matches compounding**; above it → **worse than compounding**.
- **Compounding in key space (added after the smoke run, approved by the user):** the behavioural r1 is undefined when the hub layer is one where the hub cannot use a swapped key (the smoke run's reverse direction picked Qwen3 L35, where even `self_swap_B` is 0%). So the prediction is also made in key space, which is defined at any layer: per fold, top-1 retrieval of hop 1's output among the hub's true test keys, of `hop2_only` and of `chain` among C's; pooled over folds weighted by test facts; predicted chain top-1 = hop 1 × hop 2, read against the chain's pooled top-1 Wilson CI with the same three labels. The product of cosines is reported alongside, without a reading.
- **Secondary (generation as family):** direct retention (direct / self_swap) for Gemma-2 ↔ Gemma-3, next to hop retentions r1, r2 for the cross-family hops.
- **Key space:** for `direct`, `direct_full`, `chain`, `chain_random_hub` and `hop2_only` per fold, `key_space_metrics` (cosine and top-1 retrieval against C's true test keys).

### Sanity checks (stop and debug if one fails)

- `path1_repro` (Qwen3 → Gemma-3) and `path1_repro_B` (Gemma-3 → Qwen3) are within about 5 points of Path 1's 40.1% / 18.5%. They use Path 1's layers and full fit size on the chain facts and folds, so a larger gap means the subsetting, slicing or folds are wrong.
- `self_swap` for Gemma-3 is near Path 1's 53.6%; for Qwen3, near 41.7% at L18 (other layers can differ).
- Controls at about 1–5%, `chain_random_hub` included.
- The key-slice re-extraction check passes.
- A unit test confirms that `chain` equals applying the two fitted maps in sequence, and that composing a map with its exact inverse returns the input.

## Files

- `src/platos_key/chain.py` (new): fact subsetting with row indices, key slicing, subject folds for cross-fitting, subject halves for disjoint hop fits, composition helper, prediction and verdict, summary.
- `tests/test_chain.py` (new).
- `scripts/07_chain_prepare.py` (new): Gemma-2 recall filter, Gemma-2 key extraction, slicing of Path 1 keys, the re-extraction check. Output dir `artifacts/chain_gemma2-9b_qwen3-8b_gemma3-12b/`.
- `scripts/08_chain_eval.py` (new): both directions, sweeps, cross-fit test, hop-1 evaluation. Writes `chain_results.json`: config, layers, sweep matrices, per-condition rates and CIs, verdicts, per-fold rows, per-pair rows. Per-fold progress lines are printed with `flush=True`. A `--limit-pairs` flag caps pairs per fold and a `--layer-subset` flag thins the sweep grids, for a quick smoke run before the full run.
- `notebooks/05_model_chaining.ipynb` (new): headline bars per direction, hub-sweep curve with the direct reference line, observed vs predicted chain, chain − direct bootstrap, the generation-as-family comparison, key-space table, examples where chain and direct disagree.
- `README.md`: a "Model Chaining" section after the holdout section (table, findings, runbook), a line in the intro, and the item removed from Next Steps.

## Cost

- Step 7: Gemma-2-9B recall over about 2,960 facts plus 15-layer extraction: well under an hour.
- Step 8: per direction, a 15 × 13 direct sweep and a 13-layer hub sweep on val with the fast metric, then exact evaluation of 9 conditions on about 1,900 pairs in C and 2 conditions in B. Estimated 2–3 h total, run in the background.

## Left to the builder

- Fold seed, bootstrap seed, batch sizes (follow step 3 and step 6).
- Exact chart styling (follow `notebooks/04_relation_holdout.ipynb`).
- How `chain_results.json` nests its per-pair rows, as long as the notebook reads everything from it.
