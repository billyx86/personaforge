# personaforge — Roadmap

Honest deferral list, not a promise. Ordered roughly by priority.

## v1.1 — Sherlock demo on real hardware (DONE 2026-11-25)

- **Full 8B Sherlock run**: completed on `Qwen/Qwen3-8B` (GPU 0), all 7 stages, ~26 min, peak 8.9 GB VRAM. Four GGUFs + real scorecard in `runs/sherlock-qwen3-8b/` (gitignored). Headline numbers: Q4_K_M KLD 0.0506, style cos 0.76, IPIP flip 8%.
- **Fix still needed**: eval's first attempt OOM'd because the parent process still held training VRAM before spawning `llama-perplexity` (the fresh-process re-run passed). Add explicit VRAM release (`torch.cuda.empty_cache()` + delete model refs) before eval subprocesses.
- **GPU/4-bit unsloth path verification**: verified on GPU 0 (train ran `backend=cuda`).

## v2 — Multimodal arm

- **Multimodal support** (Qwen3.5-4B *if* the VLM path proves viable; Gemma 4 variants; anything VLM): new model-arch branch, vision-aware merge/export (`convert_hf_to_gguf.py --mmproj`), VLM fixtures, mm-captioned evals. The text-only seam (`modality: "text"` + validate-stage arch check) is designed for this to be additive, not a re-architecture.

## v2 — Apple Silicon / MLX backend

**Future plan: MLX support.** Currently the pipeline is unsloth + transformers (CUDA) + `llama.cpp` (CUDA), NVIDIA-only. Migrating to MLX (Apple Silicon) is a distinct backend, not a flag: `mlx-lm` for training, separate merge/export, separate eval path. Kept as a separate module and branch; not part of the v1 Qwen3 demo. Billy owns `mlx_parallm` + `mlx-batched-kv-cache`, so this is a natural v2 showcase alongside personaforge.

## v2 — v1 deferrals

- **Ollama `Modelfile` generator** — emit a ready-to-run Modelfile alongside the GGUFs (v1 shipped without one).
- **SillyTavern character-card stub** — generate a character-card stub (JSON + PNG placeholder) from the trained character.
- **Optional LLM-judge secondary scorer** — current scorecard is fully deterministic (KLD, IPIP Likert, style, bleed); an LLM-as-judge can be added as a secondary column without affecting the deterministic core.

## Held for later / not promising

- A hosted server or web UI — explicitly a non-goal of v1.
- Ablation matrix or multi-seed runs — the pipeline is deterministic and honest; adding variance belongs after the 8B demo works.
- Hardened "real personality" claims — 5-step/LoRA demos don't build deep character depth; only a real corpus + real model size + real training does.

## Honest state of the default config

The committed `configs/smoke_qwen3_0.6b.yaml` (0.6B, 30-line synthetic fixture, 5 steps, CPU) is a pipeline smoke, not a character demo. The real demo is `configs/sherlock_qwen3_8b.yaml` + `examples/sherlock_300.txt` (~302 authentic public-domain Holmes lines) — blocked on GPU availability, not on code.
