# Changelog

All notable changes to `personaforge` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **CI workflow SHA pinning (#25):** pinned `actions/checkout` and `actions/setup-python` in `.github/workflows/ci.yml` to immutable commit SHAs matching `.github/workflows/release.yml`.
- **README development & testing docs (#26):** added a `Development & Testing` section documenting `[dev]` installation, `pytest`, `ruff`, `mypy`, and release tag/changelog expectations.

### Planned (v2)

- Multimodal VLM support, an MLX-native quantize/eval runner (avoiding the `llama.cpp` conversion step on Apple Silicon), and deferred v1 items (Ollama `Modelfile` export, SillyTavern character-card stub, optional LLM-judge scorer) — see [ROADMAP.md](ROADMAP.md).

## [0.1.0] - 2026-12-24

### Added

- **v0.1.0 seven-stage personality pipeline** (`validate → synth → train → merge → export → eval → card`) for dense Qwen3 models (`Qwen3ForCausalLM`), exposed through the `personaforge` Typer CLI (`run`, `validate`, `status`).
- **Atomic writes and manifest-backed resume**: all artifacts are written atomically and tracked in `runs/<name>/manifest.json` with SHA-256 input-hash invalidation, per-stage telemetry, and safe `--resume` / `--force` / `--dry-run` execution.
- **Deterministic `f16`-as-oracle quantization scorecard**: evaluates exported GGUFs (`f16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`) via `llama.cpp` (`llama-server` and `llama-perplexity`, re-execed at the `eval` boundary for pristine VRAM) for KLD vs `f16`, IPIP-50 Likert flip rate, style cosine similarity, echo-aware OOD bleed rate, optional base-model comparison, and verbatim qualitative diffs.
- **Auto-generated model cards**: renders `MODEL_CARD.md` with run telemetry, training generalization metrics, quantization scorecard, qualitative diffs, and git/package provenance.
- **Multi-backend execution (`--backend {auto,cuda,mlx,cpu}`)**: supports CUDA (`unsloth` QLoRA/LoRA), Apple Silicon MLX (`mlx-lm` for `synth`, `train`, and `merge`), and headless CPU fallback (`transformers` + `peft`), with `llama.cpp` handling GGUF export and evaluation across backends.
- **Committed smoke config and Sherlock 8B demo (2026-11-25)**: includes `configs/smoke_qwen3_0.6b.yaml` (`Qwen/Qwen3-0.6B`, 30 synthetic lines, 5 steps) for end-to-end pipeline verification, and `configs/sherlock_qwen3_8b.yaml` + `examples/sherlock_300.txt` (302 public-domain Holmes lines), completed on `Qwen/Qwen3-8B` on a single RTX 3080 — see the generated model card snapshot at [docs/demo-model-card.md](docs/demo-model-card.md).

