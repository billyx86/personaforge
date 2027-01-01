# personaforge — Roadmap

Honest deferral list, not a promise. Ordered roughly by priority.

## v1.1 — Sherlock demo on real hardware (DONE 2026-11-25)

- **Full 8B Sherlock run**: completed on `Qwen/Qwen3-8B` (GPU 0), all 7 stages, ~32 min, peak 8.9 GB VRAM. Four GGUFs + real scorecard in `runs/sherlock-qwen3-8b/` (gitignored). Latest full-pipeline numbers: Q4_K_M KLD 0.0480, style cos 0.731, IPIP flip 4%, bleed 30%; base→f16 personality shift: 28% IPIP flips, style cos 0.619.
- **Eval VRAM starvation — FIXED**: the pipeline now re-execs (`os.execvpe`) a fresh process at the eval boundary, so llama.cpp sees pristine VRAM (verified: 19,851 MiB free vs 12,491 MiB in-process; eval 888 s on full GPU). Belt-and-braces: llama.cpp runs with `--fit on` instead of a forced `-ngl 99`, so a future memory squeeze degrades to partial offload instead of an OOM abort.
- **GPU/4-bit unsloth path verification**: verified on GPU 0 (train ran `backend=cuda`).

## v2 — Multimodal arm

- **Multimodal support** (Qwen3.5-4B *if* the VLM path proves viable; Gemma 4 variants; anything VLM): new model-arch branch, vision-aware merge/export (`convert_hf_to_gguf.py --mmproj`), VLM fixtures, mm-captioned evals. The text-only seam (`modality: "text"` + validate-stage arch check) is designed for this to be additive, not a re-architecture.

## v2 — Apple Silicon / MLX backend

**Done: MLX backend for `synth` / `train` / `merge`** (`--backend mlx`, `pip install -e ".[mlx]"`, code in `personaforge/stages/mlx_backend.py`). `mlx-lm` handles reverse-prompt generation, LoRA/QLoRA training and a full-precision fuse. GGUF export and eval still go through llama.cpp (Metal), so the scorecard means the same thing on every backend.

**Still future:** an MLX-native quantize/eval runner (MLX quants scored against an MLX bf16 oracle) to avoid the `llama.cpp` conversion step on Apple silicon.

## v2 — v1 deferrals

- **Ollama `Modelfile` generator — DONE (#23)**: Stage 5 (`export`) emits an atomic `gguf/Modelfile` alongside the exported GGUFs (`personaforge/stages/modelfile.py`), targeting the smallest exported quant (e.g. `Q4_K_M`, with `bf16`/`f16` fallback) and embedding `config.system_prompt` verbatim so the trained character is one `ollama create <name> -f runs/<name>/gguf/Modelfile` away.
- **SillyTavern character-card stub** — generate a character-card stub (JSON + PNG placeholder) from the trained character.
- **Optional LLM-judge secondary scorer** — current scorecard is fully deterministic (KLD, IPIP Likert, style, bleed); an LLM-as-judge can be added as a secondary column without affecting the deterministic core.

## Held for later / not promising

- A hosted server or web UI — explicitly a non-goal of v1.
- Ablation matrix or multi-seed runs — the v1 pipeline prioritizes a single deterministic, reproducible run; multi-seed variance sweeps are left for later.
- Hardened "real personality" claims — 5-step/LoRA demos don't build deep character depth; only a real corpus + real model size + real training does.

## Honest state of the default config

The committed `configs/smoke_qwen3_0.6b.yaml` (0.6B, 30-line synthetic fixture, 5 steps) is a pipeline smoke test, not a character demo. The full character demo is `configs/sherlock_qwen3_8b.yaml` + `examples/sherlock_300.txt` (~302 authentic public-domain Holmes lines), completed 2026-11-25 on a single RTX 3080 (see [docs/demo-model-card.md](docs/demo-model-card.md)).
