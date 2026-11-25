# personaforge

`personaforge` is a CLI-first, single-GPU local-LLM personality pipeline for dense Qwen3 models (`Qwen3ForCausalLM`). Given a Hugging Face model ID and a plain-text file of character lines, it runs seven resumable, atomic stages — `validate → synth → train → merge → export → eval → card` — to produce merged weights, quantized GGUF artifacts (`f16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`), an f16-as-oracle quantization scorecard, and an auto-generated `MODEL_CARD.md`.

> **Status:** Scaffold milestone. Stage 1 (`validate`) and the CLI/config/manifest plumbing are live; stages 2–7 (`synth`, `train`, `merge`, `export`, `eval`, `card`) are honest stubs that report `not implemented` and exit non-zero until implemented.

## Quickstart

```bash
# 1. Activate the prepared environment and install CLI in editable mode
source ~/venvs/unsloth/bin/activate
pip install -e . --no-deps

# 2. Verify llama.cpp tooling (used in synth/export/eval stages)
ls ~/llama.cpp/convert_hf_to_gguf.py ~/llama.cpp/build/bin/llama-quantize

# 3. Validate config and inspect a dry-run execution plan
personaforge validate --config configs/sherlock_qwen3_8b.yaml
personaforge run --config configs/sherlock_qwen3_8b.yaml --dry-run

# 4. Run or resume a pipeline and inspect run state
personaforge run --config configs/sherlock_qwen3_8b.yaml --gpu 0
personaforge run --config configs/sherlock_qwen3_8b.yaml --from merge --to card
personaforge status runs/sherlock-qwen3-8b
```

## Pipeline Layout (Placeholder)

```text
HF model_id + character lines (.txt)
   │
   ▼
[1 validate] ─► [2 synth] ─► [3 train] ─► [4 merge] ─► [5 export] ─► [6 eval] ─► [7 card]
   │               │            │            │             │            │           │
   ▼               ▼            ▼            ▼             ▼            ▼           ▼
config.resolved  data/*.jsonl  adapter/    merged/    gguf/*.gguf  eval/*.json  MODEL_CARD.md
```

All run state is tracked atomically in `runs/<name>/manifest.json` (SHA-256 input hashes, outputs, durations, and telemetry).

## Explicit Non-Goals (v1)

- No web UI
- No multi-GPU / DDP training (single GPU via `CUDA_VISIBLE_DEVICES`)
- No Ollama `Modelfile` export
- No SillyTavern character card generator
- No mandatory `llama-imatrix` calibration
- No multimodal / VLM / MoE arm in v1 (`modality: "text"`, dense `Qwen3ForCausalLM` only)

## Honesty & Caveats

- **Psychometrics ≠ psychological validity:** IPIP-50 scores measure response stability relative to the `f16` oracle under quantization, not true personality validity.
- **f16-as-oracle scope:** Quantization KLD, flip rate, and style cosine measure degradation relative to the fine-tuned `f16` model, not absolute character quality.
- **Small-corpus limits:** The committed 30-line fixture (`tests/fixtures/mini_holmes_30.txt`) is explicitly **synthetic** for CI/smoke testing and is not expected to produce converged character loss; even ~300 lines can overfit and must be reported honestly in `MODEL_CARD.md`.
- **Reproducibility:** Package pins (`requirements.lock`) and the `~/llama.cpp` git SHA are recorded per run in `manifest.json` and `MODEL_CARD.md`.
