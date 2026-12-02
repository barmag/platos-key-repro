# platos-key-repro

Minimal proof-of-concept reproduction of [Plato's Key (Hazy Research, 2026-11-25)](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key): closed-form orthogonal Procrustes rotation + global scale for cross-model factual key transfer between `google/gemma-2-2b` and `Qwen/Qwen2.5-1.5B`, alongside self-swap ceiling, random/shuffled controls, and mutual nearest-neighbor (mKNN) layer selection.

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

## Tests & Lint

```bash
uv run --no-sync pytest -v
uv run --no-sync ruff check src scripts tests
```
