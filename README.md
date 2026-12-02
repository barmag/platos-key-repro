# platos-key-repro

Minimal reproduction of [Plato's Key (Hazy Research, 2026-11-25)](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key): closed-form orthogonal Procrustes rotation + global scale for cross-model factual key transfer across `google/gemma-2-2b` ↔ `Qwen/Qwen2.5-1.5B` (baseline PoC) and `google/gemma-3-12b-pt` ↔ `Qwen/Qwen3-8B-Base` (Path 1 scaled run), alongside self-swap ceiling, random/shuffled controls, and mutual nearest-neighbor (mKNN) layer selection.

## Results Summary (Held-Out Test Exact Prefix Accuracy)

| Model Pair / Direction | `n_train` | `n_test` | Best Transfer Layers | Self-Swap | Rotated Key | Retention | mKNN Layer | Random / Shuffled |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `gemma-2-2b` → `Qwen2.5-1.5B` | 1,855 | 350 | L18 (73.1%) → L12 (46.4%) | 40.0% | 23.7% | 59.3% | 0.0% | 1.7% / 1.7% |
| `Qwen2.5-1.5B` → `gemma-2-2b` | 1,855 | 350 | L26 (96.4%) → L6 (26.9%) | 46.0% | 38.0% | 82.6% | 0.0% | 2.9% / 2.3% |
| `gemma-3-12b-pt` → `Qwen3-8B-Base` | 2,213 | 444 | L20 (43.8%) → L18 (52.8%) | 41.7% | 18.5% | 44.3% | 0.0% | 2.9% / 3.2% |
| `Qwen3-8B-Base` → `gemma-3-12b-pt` | 2,213 | 444 | L30 (86.1%) → L12 (27.1%) | **53.6%** | **40.1%** | **74.8%** | 0.0% | 1.8% / 2.5% |

*(Paper medians across 20 pairs: Self-Swap 55%, Rotated Key 41%, Retention ~73%, mKNN 4.5%.)*

## Setup (AMD Strix Halo / ROCm)

```bash
uv sync --extra rocm --extra dev
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

For CPU-only systems:

```bash
uv sync --extra cpu --extra dev
```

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

## Next Steps — Path 2: Gemma 4 & Extensions

### Gemma 4 Architectural Experiments
- **Per-Layer Embeddings (PLE) test (`google/gemma-4-E2B` / `google/gemma-4-E4B`):** Edge Gemma 4 variants inject auxiliary per-layer token embeddings into every decoder layer. Test whether PLE resists single-layer residual swaps when used as a **recipient** (because later layers keep re-injecting the original subject token) while still transferring cleanly as a **donor**.
- **Dense ↔ Sparse MoE test (`google/gemma-4-26B-A4B`, ~52 GB `bfloat16`, 4B active):** Test whether a Procrustes-rotated dense donor key routes to the appropriate experts in an MoE recipient, and vice versa.
- **Next-gen dense scaling (`google/gemma-4-12B`, ~24 GB `bfloat16`; `google/gemma-4-31B`, ~62 GB `bfloat16`):** Clean dense-to-dense comparison without PLE or MoE routing confounds.

### Engineering Prerequisites for Path 2
- **Upgrade `transformers`:** Bump `transformers` from `<5` (currently `4.57.6` in `pyproject.toml`) to `>=5.10` and verify compatibility with `torch==2.5.1+rocm6.2` (or newer ROCm PyTorch wheels).
- **Multimodal model loading:** `get_decoder_layers()` and `get_hidden_size()` in `src/platos_key/modeling.py` already resolve nested `language_model.layers` and `config.text_config.hidden_size`. If `AutoModelForCausalLM` does not map `gemma4` configs in `transformers>=5.10`, update `load_model_and_tokenizer()` to fall back to `AutoModelForImageTextToText` / `AutoModelForMultimodalLM`.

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
