# personaforge

[![CI](https://github.com/billyx86/personaforge/actions/workflows/ci.yml/badge.svg)](https://github.com/billyx86/personaforge/actions/workflows/ci.yml)

`personaforge` is a CLI-first, single-GPU local-LLM personality pipeline for dense Qwen3 models (`Qwen3ForCausalLM`). Given a Hugging Face model ID and a plain-text file of character lines, it runs seven resumable, atomic stages — `validate → synth → train → merge → export → eval → card` — to produce merged weights, quantized GGUF artifacts (`f16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`), an f16-as-oracle quantization scorecard, and an auto-generated `MODEL_CARD.md`.

> **Status:** All **7 stages (`validate`, `synth`, `train`, `merge`, `export`, `eval`, `card`) are live and implemented** with atomic writes, manifest resume/hash-invalidation, deterministic `f16`-as-oracle evaluation, and auto-generated model cards. Note: the committed smoke config (`configs/smoke_qwen3_0.6b.yaml`) runs `Qwen/Qwen3-0.6B` on 30 synthetic lines for 5 steps to validate the pipeline end-to-end — it is **not** a production character personality model.
>
> **Demo result (2026-11-25):** the full Sherlock pipeline completed on `Qwen/Qwen3-8B` + 302 authentic public-domain Holmes lines — all 7 stages, ~32 min on one RTX 3080 (peak 8.9 GB VRAM), four GGUFs (f16 15.3 GB down to Q4_K_M 4.7 GB), a real quantization scorecard, and a base-model comparison.
>
> - **Quantization drift (f16-as-oracle):** at Q4_K_M, KLD 0.0480, style cosine 0.731, IPIP flip 4%, bleed 30%.
> - **Fine-tuned vs base model:** style cosine 0.619 (base vs f16), IPIP flip 28% (14/50 items), bleed 16.7% for both. Fine-tuning moved the model meaningfully away from base-assistant voice; the base model is marginally closer to the gold lines in embedding space (0.653 vs 0.589) — an honest reminder that style cosine measures similarity, not character quality.
> - Full generated card: [docs/demo-model-card.md](docs/demo-model-card.md) (snapshot; `runs/` remains gitignored).

## Roadmap

See [ROADMAP.md](ROADMAP.md) — v1.1 Sherlock 8B demo completed (2026-11-25, public-domain corpus included), plus v2 plans for multimodal support and an Apple Silicon / MLX backend.

## Quickstart

```bash
# 1. Create and activate a Python 3.11+ virtual environment, then install the CLI
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
# For full training/inference stages (requires CUDA + PyTorch/Unsloth stack):
# pip install -e ".[train]"   # or: pip install -r requirements.lock
# On Apple silicon (macOS arm64) instead:
# pip install -e ".[mlx]"

# 2. Verify llama.cpp tooling (used in export and eval stages; configure via `llama_cpp_dir` in YAML)
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
ls "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
   "$LLAMA_CPP_DIR/build/bin/llama-quantize" \
   "$LLAMA_CPP_DIR/build/bin/llama-perplexity" \
   "$LLAMA_CPP_DIR/build/bin/llama-server"

# 3. Validate config (fetches config.json only via HF Hub, no weight download) & inspect dry-run plan
personaforge validate --config configs/smoke_qwen3_0.6b.yaml
personaforge run --config configs/smoke_qwen3_0.6b.yaml --dry-run

# 4. Run the full 7-stage smoke pipeline (auto-selects CUDA if >= 4 GiB free VRAM, else CPU)
personaforge run --config configs/smoke_qwen3_0.6b.yaml --gpu 0 --force

# 5. Resume from an intermediate stage or inspect run state
personaforge run --config configs/smoke_qwen3_0.6b.yaml --from eval --resume
personaforge status runs/smoke-qwen3-0.6b
```

> **Environment note:** The CLI and unit test suite (`pytest -q`) only require the lightweight runtime dependencies installed by `pip install -e .` (plus `pytest`). Running the full 7-stage pipeline (`synth`, `train`, `merge`, `export`, `eval`) requires the optional `[train]` ML stack (exact Python 3.13 reference pins are in `requirements.lock`) and a local `llama.cpp` build pointed to by `llama_cpp_dir` in your YAML config (defaults to `~/llama.cpp`). If you already maintain a prepared PyTorch/Unsloth virtual environment, activate it and run `pip install -e . --no-deps`.

## Development & Testing

Install the package with the pinned dev tools (`pytest`, `ruff`, `mypy`):

```bash
pip install -e ".[dev]"
# or: pip install -e . && pip install pytest ruff mypy
```

Run the test suite, linter, and type checker before opening a PR:

```bash
pytest -q
ruff check .
mypy personaforge
```

**Release note:** `.github/workflows/release.yml` verifies that any pushed `vX.Y.Z` tag matches `pyproject.toml`, and `CHANGELOG.md` `[Unreleased]` is expected to cite the PR before a tag is pushed (see [scripts/extract_release_notes.py](scripts/extract_release_notes.py)).

## CPU Mode

`personaforge` supports headless CPU-only execution via `--backend {auto,cuda,mlx,cpu}` (and `backend:` in YAML, defaulting to `auto`):

- **Auto detection (`--backend auto`, default):** Probes CUDA availability and free VRAM via `torch.cuda.mem_get_info(gpu_id)`. If CUDA is available with **≥ 4096 MiB (4 GiB)** free VRAM, stages run on GPU (`unsloth` QLoRA/LoRA + `llama.cpp` GPU offload). Otherwise it uses MLX if running on Apple silicon with the `[mlx]` extra installed, and falls back cleanly to CPU in system RAM otherwise.
- **Explicit CPU (`--backend cpu`):** Skips CUDA probing completely and runs `synth` (`transformers` float32, `device_map=None`), `train` (`transformers` float32 + `peft` LoRA via `SFTTrainer`, no `bitsandbytes`), `merge` (`peft.merge_and_unload` on CPU), `export` (`llama.cpp` subprocess), and `eval` (`llama-server` / `llama-perplexity` with `-ngl 0`, plus CPU `BAAI/bge-small-en-v1.5` embeddings).
- **0.6B smoke on RAM:** Run the full 7-stage `Qwen/Qwen3-0.6B` smoke pipeline on CPU with:
  ```bash
  personaforge run --config configs/smoke_qwen3_0.6b.yaml --force --backend auto
  # or force CPU explicitly:
  personaforge run --config configs/smoke_qwen3_0.6b.yaml --force --backend cpu
  ```
- **Honest caveats:** CPU mode is intended for pipeline verification and small (`0.6B`) smoke runs on RAM-only or GPU-busy hosts (expect ~20–90 minutes end-to-end depending on CPU cores). Training `Qwen/Qwen3-8B` on CPU in float32 is impractical in both wall-clock time and RAM footprint; use a CUDA GPU (`--backend cuda` or `--backend auto` with free VRAM) for 8B runs.
- **Full 8B demo (GPU):** `examples/sherlock_300.txt` (~302 real spoken lines from public-domain Doyle sources, strictly Holmes) + `configs/sherlock_qwen3_8b.yaml` is the full demo (completed 2026-11-25; see [docs/demo-model-card.md](docs/demo-model-card.md)). Run it on a CUDA GPU: `personaforge run --config configs/sherlock_qwen3_8b.yaml --gpu 0`.

## Apple Silicon (MLX)

On an Apple-silicon Mac, `pip install -e ".[mlx]"` and run with `--backend mlx` (or `auto`):

- **`synth`:** reverse prompts are generated in-process with `mlx_lm` on the full-precision base model (Metal).
- **`train`:** `mlx_lm` LoRA on the same seven projection modules as the CUDA path, with PEFT-equivalent scaling (`scale = lora_alpha / lora_r`). `load_in_4bit: true` quantizes the frozen base to 4-bit (group size 64) in memory, i.e. QLoRA. Loss is masked to assistant responses (same as unsloth's `train_on_responses_only`); AdamW with 5% linear warmup then cosine decay. `max_steps`/`grad_accum` count optimizer steps, as in HF. The adapter is saved in MLX format (`adapters.safetensors` + `adapter_config.json`).
- **`merge`:** the adapter is fused into a **full-precision** reload of the base (not the 4-bit training copy) and saved as HF-layout safetensors. An MLX adapter can only be merged with `--backend mlx`; a PEFT adapter from a CUDA/CPU run is merged on CPU.
- **`export` / `eval`:** unchanged. Both use llama.cpp, which runs on Metal (`--fit on`). Build llama.cpp at `llama_cpp_dir` as usual. Eval's `bge-small` embeddings still use PyTorch on CPU, so the `[mlx]` extra includes `torch`.
- **Honest caveats:** MLX QLoRA quantization (affine 4-bit) is not bitsandbytes NF4, and the optimizer/kernels differ from unsloth's, so an MLX run is a different training run from a CUDA run on the same config. Loss curves and scorecards are comparable in kind, not bit-for-bit. Metal peak memory is reported in the `peak_vram_mib` fields (unified memory). The `[mlx]` extra needs `transformers>=5.7` (required by `mlx-lm` 0.32), unlike the `[train]` pin of 5.5.0.

## Smoke-Run Outputs

After running `configs/smoke_qwen3_0.6b.yaml` (`Qwen/Qwen3-0.6B` + `tests/fixtures/mini_holmes_30.txt`, `max_steps=5`, `f16` + `Q4_K_M`, `eval.smoke_subset=true`), inspect the generated run artifacts (ignored by git under `runs/`):

- Model card: `runs/smoke-qwen3-0.6b/MODEL_CARD.md`
- Quantization scorecard: `runs/smoke-qwen3-0.6b/eval/scorecard.json`
- 3 unedited `f16`-vs-`Q4_K_M` qualitative diffs: `runs/smoke-qwen3-0.6b/eval/qualitative_diff.json`
- Run manifest & per-stage telemetry: `runs/smoke-qwen3-0.6b/manifest.json`
- Exported GGUF weights & Ollama Modelfile: `runs/smoke-qwen3-0.6b/gguf/` (includes `gguf/Modelfile`, targeting the smallest exported quant; load directly with `ollama create <name> -f runs/<name>/gguf/Modelfile`)

## Pipeline Layout

```text
HF model_id + character lines (.txt)
   │
   ▼
[1 validate] ─► [2 synth] ─► [3 train] ─► [4 merge] ─► [5 export] ─► [6 eval] ─► [7 card]
   │               │            │            │             │             │           │
   ▼               ▼            ▼            ▼             ▼             ▼           ▼
config.resolved  data/*.jsonl  adapter/    merged/    gguf/*.gguf   eval/*.json  MODEL_CARD.md
data/validated   eval/holdout                         gguf/Modelfile
```

All run state is tracked atomically in `runs/<name>/manifest.json` (SHA-256 input hashes, outputs, durations, and telemetry), with per-stage logs in `runs/<name>/logs/<stage>.log`.

## Design Notes (v1)

- **In-process reverse-prompt generation in `synth`:** Rather than querying a separate `llama-server` during `synth`, v1 runs reverse-prompt generation **in-process** on the base model (`unsloth.FastLanguageModel` on CUDA, `mlx_lm` on Apple silicon, `transformers.AutoModelForCausalLM` on CPU fallback). This reuses the active Python environment and single-GPU allocation directly without requiring an extra pre-exported base-model GGUF or a persistent background server during data synthesis, while preserving verbatim character lines, candidate rejection filters, and ChatML `enable_thinking=False` packing. Stage 6 (`eval`) uses `<llama_cpp_dir>/build/bin/llama-server` and `llama-perplexity` sequentially per exported GGUF.
- **Explicit `llama.cpp` export & Ollama `Modelfile`:** Stage 5 (`export`) calls `<llama_cpp_dir>/convert_hf_to_gguf.py` and `llama-quantize` directly rather than `unsloth`'s `save_pretrained_gguf`, then atomically writes `gguf/Modelfile` pointing at the smallest exported quant (e.g. `Q4_K_M`, falling back to `bf16`/`f16`) with `config.system_prompt` embedded verbatim so you can import the trained character in one command (`ollama create <name> -f runs/<name>/gguf/Modelfile`).
- **Optional base-model comparison in `eval`:** Setting `eval.compare_base: true` (opt-in, off by default; optionally specifying `eval.base_gguf_path`) probes the raw base-model `f16` GGUF alongside the fine-tuned model on the same deterministic prompts and records fine-tuned-vs-base style cosine, IPIP flip rate, base OOD bleed rate, and 3 verbatim qualitative pairs in `scorecard.json` and `MODEL_CARD.md`.
- **Pristine VRAM for `eval`:** eval runs in a fork at the stage boundary so llama.cpp gets pristine VRAM (7 GB held by earlier stages otherwise).
- **Version-pin philosophy:** Exact Python dependencies are pinned in `requirements.lock`, and both the `personaforge` git SHA and `llama.cpp` git SHA are recorded in every `manifest.json` and `MODEL_CARD.md`.

## Honesty & Caveats

- **Pipeline verified ≠ production 0.6B personality:** All 7 stages are real implementations with real measurements, not stubs. However, `Qwen/Qwen3-0.6B` trained for 5 steps on 30 synthetic lines is strictly a pipeline smoke test, not a production character model.
- **Psychometrics ≠ psychological validity:** IPIP-50 Likert self-report scores measure response stability relative to the `f16` oracle under quantization, not genuine personality validity.
- **`f16`-as-oracle scope:** Quantization KLD, IPIP flip rate, and `f16` style cosine measure degradation relative to the fine-tuned `f16` model, not absolute character quality.
- **Small-corpus limits & base-model bias:** Small character corpora easily overfit (flagged via `eval_loss > train_loss` in `MODEL_CARD.md`), and synthetic reverse-prompts inherit phrasing and refusal priors from the base model.

## Releases

Pushing a `vX.Y.Z` tag (e.g. `v0.1.0`, strict `vMAJOR.MINOR.PATCH` semver) triggers `.github/workflows/release.yml`, which:

1. **Verifies the tag against `pyproject.toml`**: before building, the workflow checks that `$GITHUB_REF_NAME` has a `v` prefix followed by strict `MAJOR.MINOR.PATCH` semver and matches `project.version` in [pyproject.toml](pyproject.toml). Mismatched or malformed tags fail loudly without publishing.
2. **Builds and publishes all distribution artifacts**: runs `python -m build` and uploads both the wheel (`.whl`) and source distribution (`.tar.gz`) via `dist/*` to a GitHub Release with notes extracted from [CHANGELOG.md](CHANGELOG.md) by [scripts/extract_release_notes.py](scripts/extract_release_notes.py). Ensure a non-empty `## [X.Y.Z]` section exists in [CHANGELOG.md](CHANGELOG.md) before pushing the tag.

**Distribution trust decision (v0.1.0):** Releases are published to **GitHub Releases only** (no PyPI upload or PyPI Trusted Publishing yet). For `v0.1.0`, keeping distribution scoped to GitHub Releases avoids claiming a PyPI package namespace and setting up external OIDC publishing while the CLI and pipeline are still stabilizing, while still providing versioned wheel and sdist artifacts directly from tagged commits. To enable PyPI Trusted Publishing later: register the repository and `.github/workflows/release.yml` as a Trusted Publisher on PyPI, grant `id-token: write` to a dedicated publish job/environment, and add a SHA-pinned `pypa/gh-action-pypi-publish` step uploading `dist/*`.

## License

MIT — see [LICENSE](LICENSE).
