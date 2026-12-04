# platos-key-repro

Minimal reproduction of [Plato's Key (Hazy Research, 2026-11-25)](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key): closed-form orthogonal Procrustes rotation + global scale for cross-model factual key transfer across `google/gemma-2-2b` ↔ `Qwen/Qwen2.5-1.5B` (baseline PoC), `google/gemma-3-12b-pt` ↔ `Qwen/Qwen3-8B-Base` (Path 1 scaled run), and three Gemma 4 architectures (`gemma-4-12B` dense, `gemma-4-E4B` PLE + KV sharing, `gemma-4-26B-A4B` MoE) ↔ `Qwen/Qwen3-8B-Base` (Path 2), alongside self-swap ceiling, random/shuffled controls, and mutual nearest-neighbor (mKNN) layer selection. A [dark-memory experiment](#dark-memories-path-1) on the Path 1 pair tests whether a rotated key makes the recipient recall facts it misses on its own. An [unseen-relation holdout](#unseen-relation-holdout-path-1) tests whether the map transfers relations it was not fit on.

## Results Summary (Held-Out Test Exact Prefix Accuracy)

| Model Pair / Direction | `n_train` | `n_test` | Best Transfer Layers | Self-Swap | Rotated Key | Retention | mKNN Layer | Random / Shuffled |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `gemma-2-2b` → `Qwen2.5-1.5B` | 1,855 | 350 | L18 (73.1%) → L12 (46.4%) | 40.0% | 23.7% | 59.3% | 0.0% | 1.7% / 1.7% |
| `Qwen2.5-1.5B` → `gemma-2-2b` | 1,855 | 350 | L26 (96.4%) → L6 (26.9%) | 46.0% | 38.0% | 82.6% | 0.0% | 2.9% / 2.3% |
| `gemma-3-12b-pt` → `Qwen3-8B-Base` | 2,213 | 444 | L20 (43.8%) → L18 (52.8%) | 41.7% | 18.5% | 44.3% | 0.0% | 2.9% / 3.2% |
| `Qwen3-8B-Base` → `gemma-3-12b-pt` | 2,213 | 444 | L30 (86.1%) → L12 (27.1%) | **53.6%** | **40.1%** | **74.8%** | 0.0% | 1.8% / 2.5% |
| `gemma-4-12B` → `Qwen3-8B-Base` | 2,274 | 459 | L32 (68.8%) → L15 (44.4%) | 46.0% | 17.6% | 38.4% | 0.4% | 2.4% / 1.3% |
| `Qwen3-8B-Base` → `gemma-4-12B` | 2,274 | 459 | L30 (86.1%) → L24 (52.1%) | 52.3% | 33.3% | 63.7% | 0.0% | 2.4% / 3.5% |
| `gemma-4-E4B` → `Qwen3-8B-Base` | 2,288 | 451 | L36 (88.1%) → L3 (11.1%) | 13.5% | 8.6% | 63.9% | 0.0% | 0.4% / 0.0% |
| `Qwen3-8B-Base` → `gemma-4-E4B`† | 2,288 | 451 | L30 (86.1%) → L15 (38.1%) | 23.7% | 23.7% | **100.0%** | 0.0% | 0.2% / 0.9% |
| `gemma-4-26B-A4B` → `Qwen3-8B-Base` | 2,382 | 469 | L15 (53.3%) → L15 (44.4%) | 41.2% | 14.1% | 34.2% | 0.2% | 3.0% / 2.8% |
| `Qwen3-8B-Base` → `gemma-4-26B-A4B`‡ | 2,382 | 469 | L30 (86.1%) → L12 (43.3%) | 42.4% | 25.8% | 60.8% | 0.0% | 2.8% / 3.6% |

*(Paper medians across 20 pairs: Self-Swap 55%, Rotated Key 41%, Retention ~73%, mKNN 4.5%.)*

† E4B recipient: zeroing the per-layer-embedding (PLE) input at the swapped position lowers transfer (self-swap 21.7%, rotated 16.6%). Every recipient layer ≥ 23 transfers 0% because of KV sharing; see [Path 2 Findings](#path-2-findings--gemma-4).

‡ MoE recipient: mean top-8 expert-set Jaccard with self-swap routing is 0.545 for the rotated key, against 0.431 for no swap and 0.303 / 0.355 for random / shuffled rotations.

Path 1 and Path 2 use hook-captured *pre-norm* decoder-layer outputs as keys, which is exactly what the swap overwrites. The original Path 1 run used `hidden_states[l+1]`, which is identical except at the final layer, where it is post-final-norm. Path 1 has since been re-extracted with hooks. Keys at every non-final layer came out bit-identical, so the best transfer layers and all test metrics above are unchanged; only the final-layer cells of the sweep moved. The one effect is on mKNN layer selection. Post-norm keys had inflated Gemma-3-12B L47's mKNN score with Qwen3 L33 (0.661, vs 0.454 with pre-norm keys), so the selected pair moves from L47 ↔ L33 to L44 ↔ L33 (0.506). Transfer at the mKNN-selected layers is still 0.0% in both directions. The baseline `gemma-2-2b` ↔ `Qwen2.5-1.5B` run still uses `hidden_states[l+1]` keys, but none of its selected layers is a final layer, and no Gemma 4 run selected one either.

## Setup (AMD Strix Halo / ROCm)

```bash
uv sync --extra rocm --extra dev
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

For CPU-only systems:

```bash
uv sync --extra cpu --extra dev
```

**Why `transformers>=5.10,<5.17`:** Gemma 4 (`gemma4`, `gemma4_unified`) needs `transformers` 5.x, but the ROCm wheel proven on Strix Halo is `torch==2.5.1+rocm6.2`. Releases from 5.20 on require `torch>=2.6`. Releases 5.17–5.19 still *declare* `torch>=2.5`, but they call `torch.accelerator` (added in torch 2.6) from core loading code and fail at import. 5.16.x is the newest release that works with torch 2.5.1.

## Pipeline Runbook

Use `uv run --no-sync` after syncing so `uv` keeps the installed `rocm` (or `cpu`) PyTorch wheel instead of re-syncing without extras:

### Baseline PoC (`google/gemma-2-2b` ↔ `Qwen/Qwen2.5-1.5B`)

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0

# 1. Download/load CounterFact and keep ~3,000 facts recalled by both models
uv run --no-sync python scripts/01_filter_facts.py

# 2. Extract last-subject-token residual hidden states across layers
uv run --no-sync python scripts/02_extract_keys.py

# 3. Run bidirectional Procrustes + mKNN layer sweeps and exact test evaluations
uv run --no-sync python scripts/03_sweep_and_eval.py

# 4. Visualize results and example flips
uv run --no-sync jupyter lab notebooks/01_platos_key_poc.ipynb
```

### Path 1 Scaled Run (`google/gemma-3-12b-pt` ↔ `Qwen/Qwen3-8B-Base`)

Writes to an isolated directory (`artifacts/gemma3-12b_qwen3-8b/`) using a balanced `13×13` layer grid (stride 4 on 48-layer Gemma-3-12B, stride 3 on 36-layer Qwen3-8B-Base):

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export HF_HUB_ENABLE_HF_TRANSFER=1

# 1. Filter shared recalled facts (n_shared=2,959 -> train=2,213, val=296, test=450)
uv run --no-sync python scripts/01_filter_facts.py \
  --donor-id google/gemma-3-12b-pt \
  --recipient-id Qwen/Qwen3-8B-Base \
  --max-shared 6000 \
  --batch-size 16 \
  --output artifacts/gemma3-12b_qwen3-8b/shared_facts.json

# 2. Extract layer keys across balanced 13x13 depth grid
uv run --no-sync python scripts/02_extract_keys.py \
  --facts-path artifacts/gemma3-12b_qwen3-8b/shared_facts.json \
  --donor-id google/gemma-3-12b-pt \
  --recipient-id Qwen/Qwen3-8B-Base \
  --donor-layer-stride 4 \
  --recipient-layer-stride 3 \
  --batch-size 16 \
  --output-dir artifacts/gemma3-12b_qwen3-8b

# 3. Run bidirectional Procrustes + mKNN sweeps and held-out test evaluations
uv run --no-sync python scripts/03_sweep_and_eval.py \
  --facts-path artifacts/gemma3-12b_qwen3-8b/shared_facts.json \
  --artifacts-dir artifacts/gemma3-12b_qwen3-8b \
  --donor-id google/gemma-3-12b-pt \
  --recipient-id Qwen/Qwen3-8B-Base \
  --batch-size 16
```

### Path 2 Gemma 4 Runs (`google/gemma-4-{12B,E4B,26B-A4B}` ↔ `Qwen/Qwen3-8B-Base`)

These use the same three commands as Path 1, each into its own directory. Only the donor ID, the output directory and the Gemma 4 layer stride change (the Qwen3-8B-Base stride stays at 3 → 13 layers):

| Donor (`--donor-id`) | Output dir | `--donor-layer-stride` | Gemma 4 layers swept |
|---|---|---:|---|
| `google/gemma-4-12B` | `artifacts/gemma4-12b_qwen3-8b` | 4 | 13 of 48 (same grid as Path 1) |
| `google/gemma-4-E4B` | `artifacts/gemma4-e4b_qwen3-8b` | 3 | 15 of 42 (L21 is live, L24 is in the KV-shared dead zone) |
| `google/gemma-4-26B-A4B` | `artifacts/gemma4-26b-a4b_qwen3-8b` | 3 | 11 of 30 |

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
DONOR=google/gemma-4-E4B; OUT=artifacts/gemma4-e4b_qwen3-8b; STRIDE=3

uv run --no-sync python scripts/01_filter_facts.py --donor-id $DONOR --recipient-id Qwen/Qwen3-8B-Base \
  --max-shared 6000 --batch-size 16 --output $OUT/shared_facts.json
uv run --no-sync python scripts/02_extract_keys.py --facts-path $OUT/shared_facts.json \
  --donor-id $DONOR --recipient-id Qwen/Qwen3-8B-Base \
  --donor-layer-stride $STRIDE --recipient-layer-stride 3 --batch-size 16 --output-dir $OUT
uv run --no-sync python scripts/03_sweep_and_eval.py --facts-path $OUT/shared_facts.json \
  --artifacts-dir $OUT --donor-id $DONOR --recipient-id Qwen/Qwen3-8B-Base --batch-size 16

uv run --no-sync jupyter lab notebooks/02_gemma4_path2.ipynb
```

Step 3 detects recipient architecture features automatically, and `results.json` records them under `recipient_arch`:
- **KV sharing** (`kv_dead_from_layer`): the first recipient layer whose output swap no later token can see.
- **PLE** (`has_ple`): adds the conditions `rotated_best_ple_masked` and `self_swap_ple_masked`.
- **MoE** (`has_moe`): adds `routing_jaccard_vs_self_swap`.

### Dark Memories (steps 4–5, after steps 1–3 for a pair)

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
OUT=artifacts/gemma3-12b_qwen3-8b

# 4. Full recall pass of both models over CounterFact; keep facts one recalls and the other
#    misses, with subjects unseen in the Procrustes fit (capped at --max-dark per direction)
uv run --no-sync python scripts/04_find_dark_facts.py --facts-path $OUT/shared_facts.json \
  --donor-id google/gemma-3-12b-pt --recipient-id Qwen/Qwen3-8B-Base --max-dark 2000

# 5. Qualification checks (few-shot / paraphrase / rank) and own-prompt swaps at the step-3 layers
uv run --no-sync python scripts/05_eval_dark_memories.py --artifacts-dir $OUT \
  --donor-id google/gemma-3-12b-pt --recipient-id Qwen/Qwen3-8B-Base

uv run --no-sync jupyter lab notebooks/03_dark_memories.ipynb
```

Step 4 writes `dark_facts.json`. Step 5 writes `dark_results.json` (aggregates and one row per fact) and `dark_keys.npz` (the swap keys, used by the notebook's live demo). Paraphrases come from the original CounterFact release (`azhx/counterfact`).

## Path 2 Findings — Gemma 4

All three pairs use `Qwen/Qwen3-8B-Base` as partner, the same as Path 1, so Gemma-3 → Gemma-4 differences are not confounded by a partner change. Details and plots are in `notebooks/02_gemma4_path2.ipynb`.

### Dense control: `gemma-4-12B` behaves like Gemma-3-12B, slightly weaker
- The qualitative picture is the same as Path 1. Transfer *into* Gemma is much stronger than transfer *out of* it (33.3% vs 17.6% rotated). mKNN-selected layers give ≈0%, and random/shuffled controls stay at 1–3.5%.
- Retention is somewhat lower than Gemma-3-12B in the strong direction (63.7% vs 74.8%; Qwen3 → Gemma). The best recipient layer moves deeper, from 27% depth (Gemma-3-12B) to 52%.

### PLE (`gemma-4-E4B`): the bottleneck is cross-layer KV sharing, not PLE re-injection
- **KV-sharing dead zone.** E4B layers 24–41 reuse the K/V stored by layers 22–23, and that K/V is computed from each store layer's *input*. A residual swap at the output of any layer ≥ 23 is therefore invisible to every later token. Validation transfer into E4B is exactly **0.0% at every recipient layer from L24 to L41**. A tiny random Gemma 4 in `tests/test_gemma4_arch.py` reproduces this with bit-identical logits. Any layer sweep over E2B/E4B recipients has to account for this, or it will read the dead zone as "resistance".
- **PLE does not resist the swap.** At the best live recipient layer (L15, 38% depth), zeroing `per_layer_input` at the swapped position in all later layers never raises transfer. Self-swap goes 23.7% → 21.7% (within noise), and the rotated key goes 23.7% → 16.6%. If anything, the rotated key *relies on* the PLE signal.
- **Low ceiling, perfect retention.** E4B's self-swap ceiling is low (23.7%, vs 52.3% for gemma-4-12B and 46.0% for gemma-2-2b). Within that ceiling, the rotated Qwen3 key matches self-swap exactly (**100% retention**). Usable recipient layers are confined to roughly L12–L21.
- **Weak donor.** E4B → Qwen3 reaches only 8.6% rotated (best validation cell ≈10.5%). The best donor layer, L36, lies in E4B's own dead zone, where nothing downstream reads the subject position. One plausible reason late-layer E4B subject states make poor keys (untested).

### MoE (`gemma-4-26B-A4B`)
- **Transfer survives routing.** Qwen3 → 26B-A4B retains 60.8% of self-swap (25.8% vs 42.4%), in line with the dense gemma-4-12B (63.7%). The reverse direction (14.1% rotated, 34.2% retention) also mirrors the dense pattern. Routing through 128 experts does not break the rotated key.
- **The rotated key partly routes like the native key.** We compare top-8 expert sets at the swapped subject position over the 17 MoE layers after the swap (L13–L29) against the recipient's own key for the donor subject (self-swap). Mean Jaccard is 0.545 for the rotated key, about 5.6 of 8 experts shared. That is above the recipient's original subject (no swap, 0.431, about 4.8 of 8) and well above random (0.303) or shuffled (0.355) rotations. Routing is only partly subject-specific, since a different subject already shares about 4.8 experts. Within that margin, the Procrustes key moves routing toward the donor subject's native experts, while off-manifold keys from the random/shuffled maps route away from both.
- **Sharp depth cliff.** Validation transfer into 26B-A4B peaks at L12–L15 (26.3% / 22.9%), then collapses to ≤2.2% from L18 (60% depth) onward.

### Not yet run
- `google/gemma-4-31B` (~62 GB `bfloat16`): a dense-scaling point beyond 12B.
- `google/gemma-4-E2B`: same PLE + KV-sharing design, with the dead zone from L14 (40% depth). It should shrink the usable window further.

## Dark Memories (Path 1)

Plato's Key §3 calls a fact a *dark memory* when the donor recalls it, the recipient misses it, and the recipient still stores it. A miss qualifies if the recipient passes at least one of three checks: it answers after 3 solved same-relation examples, it answers either CounterFact paraphrase, or it ranks the correct answer first among up to 50 same-relation answers. The swap replaces the recipient's own last-subject-token state, on its own prompt, with the donor's rotated key, at the layers step 3 picked on shared validation facts. The paper reports that 56% of misses qualify, that the rotated key recovers 18% of them, and that no control recovers more than 1.1%. We also report misses that fail every check (*unqualified*): recovering those would mean transferring a fact the recipient shows no sign of storing. Design: [`docs/superpowers/specs/2026-12-03-dark-memories-design.md`](docs/superpowers/specs/2026-12-03-dark-memories-design.md). Charts, examples and a live demo: `notebooks/03_dark_memories.ipynb`.

| Direction (swap layers) | Misses | Qualified (few-shot / paraphrase / rank) | Rotated: qualified | Rotated: unqualified | Own key (no swap) | Random / Shuffled / Wrong-subject |
|---|---:|---|---:|---:|---:|---:|
| `Qwen3-8B-Base` → `gemma-3-12b-pt` (L30 → L12) | 912 | 96.3% (75.7 / 50.4 / 91.1) | **23.5%** (206/878) | 26.5% (9/34) | 1.3% | 12.5% / 10.7% / 8.8% |
| `gemma-3-12b-pt` → `Qwen3-8B-Base` (L20 → L18) | 1,636 | 82.4% (60.5 / 34.8 / 75.0) | **11.9%** (160/1,348) | **9.7%** (28/288) | 0.6% | 4.8% / 5.1% / 4.5% |

*(Exact-prefix accuracy. Controls are over all misses. Wilson 95% intervals are in `dark_results.json` and the notebook. Misses are every CounterFact fact the donor recalls and the recipient misses, minus subjects in the shared train/val splits. Both directions came in under the 2,000 cap.)*

- **The rotated key recovers misses in both directions, above every control.** The asymmetry matches the main experiment: transfer into Gemma-3 is stronger. Qwen3 → Gemma-3 recovers 23.5% of qualified dark memories, above the paper's 18%. Gemma-3 → Qwen3 recovers 11.9%. In both directions, dark-memory recovery over all misses is about 60% of the same rotation's shared-test transfer (23.6% vs 40.1%; 11.5% vs 18.5%).
- **The controls are not near zero, unlike the paper's ≤1.1%.** In both directions, random, shuffled and wrong-subject keys recover between 4.5% and 12.5% of all misses. The recipient keeps its own prompt, so disturbing its last subject token can tip a near-miss over. For example, "In Nykarleby, the language spoken is" gives Finnish with the own key, but Swedish with the rotated, random *and* wrong-subject keys, and Qwen3 ranks Swedish second. Answers written inside the subject name ("BMW 326, produced by", 34% of Qwen3 → Gemma-3 misses) don't explain this: the controls are just as high on the other facts. So the comparison that matters is rotated *minus* controls. Over all misses, the rotated key beats the strongest control by 6.4 points in Gemma-3 → Qwen3 (11.5% vs 5.1%) and by 11.1 points in Qwen3 → Gemma-3 (23.6% vs 12.5%).
- **Evidence of real injection, in Gemma-3 → Qwen3.** For the 288 misses where Qwen3 fails all three checks, the rotated key recovers 9.7% (CI 6.8–13.7%). Every control recovers 1.7%, and the own key 0%. The rotated key still recovers about 10% where Qwen3 ranks the correct answer only 4th–10th among same-relation answers (controls 1.1%). In those cases the recipient's own top answer is a different, wrong one, and the rotated key replaces it: Dresden → Munich (Theobald Boehm), New York → Amsterdam (Jacob Boreel), Belgium → France (Guy Mollet). Qwen3 → Gemma-3 has only 34 unqualified misses (26.5%, CI 14.6–43.1%), too few to conclude anything.
- **Our qualification rate (82% / 96%) is much higher than the paper's 56%.** The strict exact-prefix recall check counts phrasing failures as misses ("the German company BMW", "the Philippines"), and the few-shot and rank checks then qualify them. The rank check is also easy for small relations: 168 misses in Gemma-3 → Qwen3 and 87 in Qwen3 → Gemma-3 have fewer than 10 candidate answers. The unqualified group is therefore small and conservative.
- **The recall check reproduces step 1.** Rerunning it over all of CounterFact gives 2,959 facts both models recall, which include 2,955 of the 2,959 step-1 shared facts. The own-key baseline (0.6% / 1.3%) shows how often the generation path disagrees with the recall check on borderline facts.

## Unseen-Relation Holdout (Path 1)

Does one Procrustes map serve every relation, or does it only work on the relations it was fit on? Each fold holds some relations out of the fit and compares two maps on the same test pairs from those relations:

- the *unseen* fit has none of their facts;
- the *seen* fit is the same size and includes facts on half of their subjects.

No test subject appears in either fit. R = unseen / seen measures how much of the transfer survives without having seen the relation. There are two schemes:

- **Lenient:** 5 folds of whole relation IDs, balanced by fact count. Near-twin relations (P178/P176 maker, P103/P37/P364/P407 language, P27/P17/P495 country) can still land in different folds.
- **Strict:** each fold holds out one subject type (person, product, place, work, organization), so every relation about that kind of subject is unseen together.

Each scheme runs 3 times with different subject splits. The verdict rule was fixed before the run: R ≥ 0.8 → *carries over*; otherwise, if unseen beats every control (Wilson CIs don't overlap) → *partly*; otherwise *does not carry over*. Design: [`docs/superpowers/specs/2026-12-03-relation-holdout-design.md`](docs/superpowers/specs/2026-12-03-relation-holdout-design.md). Charts, per-relation breakdown and examples: `notebooks/04_relation_holdout.ipynb`.

| Direction (layers) | Scheme | Rotated (seen) | Rotated (unseen) | Self-swap | Random / Shuffled | R (per repeat) | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| `gemma-3-12b-pt` → `Qwen3-8B-Base` (L20 → L18) | lenient (relation ID) | 19.3% | 17.3% | 42.6% | 2.3% / 2.3% | **0.89** (0.87–0.92) | carries over |
| `gemma-3-12b-pt` → `Qwen3-8B-Base` (L20 → L18) | strict (subject type) | 18.5% | 12.6% | 41.3% | 2.1% / 1.9% | 0.68 (0.68–0.69) | partly |
| `Qwen3-8B-Base` → `gemma-3-12b-pt` (L30 → L12) | lenient (relation ID) | 41.9% | 33.8% | 53.2% | 1.8% / 2.0% | **0.81** (0.77–0.84) | carries over (borderline) |
| `Qwen3-8B-Base` → `gemma-3-12b-pt` (L30 → L12) | strict (subject type) | 42.2% | 26.4% | 54.6% | 1.7% / 1.9% | 0.63 (0.60–0.66) | partly |

*(Exact-prefix accuracy, mean of 3 repeats. Each repeat tests ≈1,480 pairs, one per test fact: about half the subjects of every relation, across the folds. Wilson 95% intervals are ±1.7–2.5 points; see the notebook.)*

- **The map is mostly general, not relation-specific.** A map that never saw a relation still transfers it far above every control (12.6–33.8% vs ≤2.3%) in all four cells. When only the relation ID is held out, it keeps 81–89% of the seen map's transfer. Seen beats unseen in every repeat of every cell, though (paired bootstrap, every 95% CI above 0): fitting on a relation always helps a little.
- **Holding out a whole subject type costs much more.** R drops to 0.63–0.68. The two schemes differ in what the fit still has: under the lenient scheme a held-out relation usually has a near-twin, or at least the same kind of subject, still in the fit. Under the strict scheme nothing about that kind of subject is. The key-space diagnostics agree. The fit has fewer keys than dimensions, so the map is pinned down only inside the span of its training keys. For Qwen3 source keys, the share of a test key's squared norm outside that span is 8–9% for the seen fits, 13% for the lenient unseen fit, and 17% for the strict one (up to 26% for products). Gemma-3 keys stay at 2–4% throughout. The largest single drop is for products in Qwen3 → Gemma-3: 6.8% unseen vs 32.1% seen.
- **The direction matters as in the main experiment.** Qwen3 → Gemma-3 has more to lose and loses more (seen − unseen 7–10 points lenient, 14–17 strict). Gemma-3 → Qwen3 loses 2 and 6 points. That direction's transfer is weak even with the seen map: the unseen map's output is word-for-word the random control's on 52% of its pairs, so there is little transfer to lose.
- **Keys that cannot see the relation are hit hardest.** In 23 of 30 relations the subject comes first ("X was developed by"), so the key at the last subject token cannot see the relation. Those pairs (≈70% of the test set) transfer about half as well, seen or unseen. In Qwen3 → Gemma-3 lenient, for example, unseen transfer is 26.5% on them vs 51.0% on the rest, though self-swap is also lower on them (48.7% vs 63.8%). The strict holdout costs them the most: in Qwen3 → Gemma-3 their transfer drops from 36.2% seen to 17.0% unseen, while relation-first pairs drop from 55.9% to 48.0%.
- **Caveat: the layers were not re-selected.** Every fold uses the step-3 layer pair, and step 3 chose it with all relations in the fit. A truly zero-shot pipeline would also pick layers without the held-out relations. The seen fits reproduce step 3 (19.3/18.5% vs 18.5%; 41.9/42.2% vs 40.1%), so the size-matched fits are not weaker than the original.

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
OUT=artifacts/gemma3-12b_qwen3-8b
# 6. Relation holdout at the step-3 layers (~2.7 h on Strix Halo; writes $OUT/holdout_results.json)
uv run --no-sync python scripts/06_relation_holdout.py \
  --facts-path $OUT/shared_facts.json --artifacts-dir $OUT \
  --donor-id google/gemma-3-12b-pt --recipient-id Qwen/Qwen3-8B-Base
uv run --no-sync jupyter lab notebooks/04_relation_holdout.ipynb
```

## Next Steps

### Additional Follow-Up Experiments
- **3-model chaining ($A \to B \to C$):** Test transitive composition of Procrustes maps across three model families (e.g., `Qwen3` → `Gemma-3` → `Llama-3.1`/`Mistral`/`CohereLabs/tiny-aya-base`).
- **Base ↔ Instruct & quantization ablations:** Test whether SFT/RLHF or 4-bit quantization preserves the Platonic key geometry.

## Tests & Lint

```bash
uv run --no-sync pytest -v
uv run --no-sync ruff check src scripts tests
```
