# platos-key-repro

Minimal reproduction of [Plato's Key (Hazy Research, 2026-11-25)](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key): closed-form orthogonal Procrustes rotation + global scale for cross-model factual key transfer across `google/gemma-2-2b` ↔ `Qwen/Qwen2.5-1.5B` (baseline PoC), `google/gemma-3-12b-pt` ↔ `Qwen/Qwen3-8B-Base` (Path 1 scaled run), and three Gemma 4 architectures (`gemma-4-12B` dense, `gemma-4-E4B` PLE + KV sharing, `gemma-4-26B-A4B` MoE) ↔ `Qwen/Qwen3-8B-Base` (Path 2), alongside self-swap ceiling, random/shuffled controls, and mutual nearest-neighbor (mKNN) layer selection.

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

## Next Steps

### Additional Follow-Up Experiments
- **Unseen-relation (zero-shot) holdout:** Hold out entire `relation_id` groups from Procrustes fitting to verify that the learned rotation is relation-agnostic rather than relation-specific.
- **"Dark memories" (knowledge injection):** Fit Procrustes on shared recalled facts, then evaluate on facts recalled by the donor but missed by the recipient.
- **3-model chaining ($A \to B \to C$):** Test transitive composition of Procrustes maps across three model families (e.g., `Qwen3` → `Gemma-3` → `Llama-3.1`/`Mistral`/`CohereLabs/tiny-aya-base`).
- **Base ↔ Instruct & quantization ablations:** Test whether SFT/RLHF or 4-bit quantization preserves the Platonic key geometry.

## Tests & Lint

```bash
uv run --no-sync pytest -v
uv run --no-sync ruff check src scripts tests
```
