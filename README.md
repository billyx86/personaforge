# personaforge

`personaforge` is a CLI-first, single-GPU local-LLM personality pipeline for dense Qwen3 models (`Qwen3ForCausalLM`). Given a Hugging Face model ID and a plain-text file of character lines, it runs seven resumable, atomic stages — `validate → synth → train → merge → export → eval → card` — to produce merged weights, quantized GGUF artifacts (`f16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`), an f16-as-oracle quantization scorecard, and an auto-generated `MODEL_CARD.md`.

> **Status:** Stages 1–5 (`validate`, `synth`, `train`, `merge`, `export`) are **real and implemented** with atomic writes, manifest resume/hash-invalidation, and per-stage telemetry. Stages 6–7 (`eval`, `card`) remain **honest stubs** that print `not implemented` and exit non-zero until implemented.

## Quickstart

```bash
# 1. Activate the prepared environment and install CLI in editable mode
source ~/venvs/unsloth/bin/activate
pip install -e . --no-deps

# 2. Verify llama.cpp tooling (used in export/eval stages)
ls ~/llama.cpp/convert_hf_to_gguf.py ~/llama.cpp/build/bin/llama-quantize

# 3. Validate config (fetches config.json only via HF Hub, no weight download) & inspect dry-run plan
personaforge validate --config configs/sherlock_qwen3_8b.yaml
personaforge run --config configs/smoke_qwen3_0.6b.yaml --dry-run

# 4. Run stages 1–5 (validate → synth → train → merge → export)
personaforge run --config configs/smoke_qwen3_0.6b.yaml --gpu 0 --to export

# 5. Resume from an intermediate stage or inspect run state
personaforge run --config configs/smoke_qwen3_0.6b.yaml --from merge --to export --resume
personaforge status runs/smoke-qwen3-0.6b
```

## Pipeline Layout

```text
HF model_id + character lines (.txt)
   │
   ▼
[1 validate] ─► [2 synth] ─► [3 train] ─► [4 merge] ─► [5 export] ─► [6 eval (stub)] ─► [7 card (stub)]
   │               │            │            │             │               │                 │
   ▼               ▼            ▼            ▼             ▼               ▼                 ▼
config.resolved  data/*.jsonl  adapter/    merged/    gguf/*.gguf     eval/*.json       MODEL_CARD.md
data/validated   eval/holdout
```

All run state is tracked atomically in `runs/<name>/manifest.json` (SHA-256 input hashes, outputs, durations, and telemetry), with per-stage logs in `runs/<name>/logs/<stage>.log`.

## Explicit Non-Goals (v1)

- No web UI
- No multi-GPU / DDP training (single GPU via `CUDA_VISIBLE_DEVICES`)
- No Ollama `Modelfile` export
- No SillyTavern character card generator
- No mandatory `llama-imatrix` calibration
- No multimodal / VLM / MoE arm in v1 (`modality: "text"`, dense `Qwen3ForCausalLM` only)

## Honesty & Caveats

- **Stages 6–7 (`eval`, `card`) are still honest stubs:** running past `export` fails loudly with `not implemented` and non-zero exit code.
- **Psychometrics ≠ psychological validity:** IPIP-50 scores measure response stability relative to the `f16` oracle under quantization, not true personality validity.
- **f16-as-oracle scope:** Quantization KLD, flip rate, and style cosine measure degradation relative to the fine-tuned `f16` model, not absolute character quality.
- **Small-corpus limits:** The committed 30-line fixture (`tests/fixtures/mini_holmes_30.txt`) is explicitly **synthetic** for CI/smoke testing and is not expected to produce converged character loss; even ~300 lines can overfit and must be reported honestly in `MODEL_CARD.md`.
- **Reproducibility:** Package pins (`requirements.lock`) and the `~/llama.cpp` git SHA are recorded per run in `manifest.json` and `MODEL_CARD.md`.
