# personaforge — v1 build spec

Local-LLM personality pipeline. Input: an HF model id + a plain-text character
file (one line per line, the character's voice). Output: a merged, quantised
character model (f16, Q8_0, Q5_K_M, Q4_K_M) with a personality-retention
scorecard and a generated model card — all CLI-first, single GPU.

This file is the build contract. It is also what employers read, so write it
honestly: v1 is what it says it is.

## Goal

Build `personaforge`, a standalone, portfolio-grade CLI:

`HF model id + character lines (txt) → train → merge → quantize → evaluate → card`

All 7 stages resumable, atomic, and honest about real numbers.

## Decisions locked (do not relitigate)

- **Model family:** `Qwen/Qwen3-8B` (dense, text-only, `Qwen3ForCausalLM`) —
  primary demo. `Qwen/Qwen3-4B` encouraged as a faster-demo/CI alternative.
  NO Qwen3.5, NO Gemma 4, NO VLMs in v1 (multimodal is a later arm — see "Multimodal
  seam" below).
- **Demo character:** Sherlock Holmes, ~300 public-domain lines.
  Fixture: `examples/sherlock_300.txt` **must be real public-domain Holmes text**
  (project-gutenberg.org / Project Gutenberg source or similar), NOT lines
  invented by an LLM. If a real 300-line fixture is impractical, ship the
  closest authentic subset and note it honestly.
- **Demo smoke test:** `Qwen/Qwen3-0.6B` + `tests/fixtures/mini_holmes_30.txt`
  (30 lines, handcrafted, committed).
- **Repo:** `personaforge` on GitHub, billyx86 (private until Billy flips it).
- **v1 boundary (DO NOT BUILD):** web UI, multi-GPU DDP, Ollama Modelfile,
  SillyTavern card generator, mandatory `llama-imatrix` (leave `--imatrix`
  as a v1.1 flag only), multimodal arm.
- **Design language:** dense Qwen, llama.cpp for GGUF, unsloth for QLoRA.

## Reference environment (verified 2026-11-25)

- Reference build host: Debian, 2× RTX 3080 20GB (`nvidia-smi -L`), Python 3.13
  virtual environment with:
  unsloth 2026.8.12, unsloth_zoo 2026.8.9, transformers 5.5.0, peft 0.20.0,
  trl 0.24.0, datasets 4.3.0, accelerate 1.14.0, bitsandbytes 0.50.0,
  torch 2.11.0+cu130.
- `llama.cpp` built with CUDA at a configurable checkout path (`llama_cpp_dir`,
  defaulting to `~/llama.cpp`, with binary dir `<llama_cpp_dir>/build/bin` and
  `<llama_cpp_dir>/convert_hf_to_gguf.py`; `llama-quantize`, `llama-perplexity`,
  `llama-imatrix`, `llama-server` present).
- Repo provides `requirements.lock` for reproducible installs of the reference
  stack, and logs the `llama.cpp` git SHA in every manifest and model card.

## CLI

```bash
personaforge run --config <yaml> [--gpu 0] [--name NAME] [--from STAGE] [--to STAGE] [--force]
personaforge validate --config <yaml>
personaforge status <runs/NAME>
```

Stages in order: `validate → synth → train → merge → export → eval → card`.
Every stage is atomic (`.tmp` + `os.replace`, dirs via `.tmp/` + fsync + rename).
`manifest.json` in `runs/<name>/` records per stage: status (`pending|running|done|failed`),
`input_hash` (SHA-256 of config slice + upstream output hashes), timestamps,
`duration_s`, `outputs` (path/sha256/bytes), telemetry (peak VRAM MiB, versions,
llama.cpp SHA). `--resume` / `--from` skip any stage whose `input_hash` matches
and whose outputs exist.

## Config (pydantic v2, frozen, extra="forbid"; CLI > YAML > defaults)

```yaml
name: "sherlock-qwen3-8b"
model_id: "Qwen/Qwen3-8B"
lines_path: "examples/sherlock_300.txt"
system_prompt: "You are Sherlock Holmes of 221B Baker Street. Respond strictly in character."
replay_system_prompt: "You are a helpful assistant."
gpu_id: 0
seed: 42
llama_cpp_dir: "~/llama.cpp"
modality: "text"           # seam for future multimodal arm
quants: ["f16", "Q8_0", "Q5_K_M", "Q4_K_M"]
synth:
  k_prompts: 2
  temperature: 0.7
  max_retries: 2
  replay_dataset: "HuggingFaceH4/ultrachat_200k"
  replay_ratio: 0.25
  replay_system_prompt: "You are a helpful assistant."
train:
  load_in_4bit: true       # false for bf16
  max_seq_length: 2048
  lora_r: 16
  lora_alpha: 16
  lora_dropout: 0.0
  lr: 2.0e-4
  epochs: 3
  max_steps: -1            # >0 overrides epochs (smoke test: 5)
  batch_size: 2
  grad_accum: 8
eval:
  ctx_size: 2048
  embed_model: "BAAI/bge-small-en-v1.5"
  smoke_subset: false      # true for CI smoke (10 IPIP + 10 OOD)
```

`config.resolved.yaml` is frozen at stage 1.

## Synthesis (stage `synth`)

1. NFKC-normalize, strip outer quotes/whitespace and `[stage directions]`,
   drop lines < 3 words, exact + near dedup (lowercased alphanumeric
   Jaccard ≥ 0.85), sort deterministically → `clean_lines.jsonl`.
2. Deterministic 85/15 stratified split (bucket by word-count quartile, seed=42) →
   `train_lines.jsonl` + `holdout_lines.jsonl`. Holdout NEVER enters training.
3. Reverse-prompt via base model on `<llama_cpp_dir>/build/bin/llama-server`:
   for each line, query `/v1/chat/completions` with `temperature=0.7` and a
   JSON-schema `response_format` requiring `{"prompts": [str, str]}` (k=2
   plausible user turns that naturally elicit the line). **Keep the character
   line VERBATIM as the assistant turn.**
4. Reject candidates: < 4 words, stopword-stripped unigram overlap > 0.6 with the
   line, meta-prompt regex (`(?i)\b(character|roleplay|act as|pretend|persona|quote|
   write a line|as an ai|sherlock)\b`). Log to `synth_rejected.jsonl`. Retry
   up to `max_retries=2`.
5. ChatML packing: `<|im_start|>system\n{system_prompt}<|im_end|>\n` + user/assistant
   turns, **screened with enable_thinking=False** (dense Qwen3, no `<think>`).
6. Replay: `N_replay = round(N_char / 3)` rows (25% of total) sampled from
   `HuggingFaceH4/ultrachat_200k` (MIT, first user+assistant turn ≤ 512 tokens)
   under `replay_system_prompt`. Render via `tokenizer.apply_chat_template`.
7. Assistant-only loss via peft/unsloth `train_on_responses_only` with
   `<|im_start|>user\n` and `<|im_start|>assistant\n` parts (do NOT rely on
   `trl`'s `assistant_only_loss=True` — it breaks without `{% generation %}` tags).

## Training (stage `train`)

- Single GPU: `CUDA_VISIBLE_DEVICES=<gpu_id>`. NO DDP.
- `FastLanguageModel.from_pretrained(model_id, max_seq_length=2048, dtype=bfloat16,
  load_in_4bit=cfg.train.load_in_4bit)`.
- LoRA: `r=16, lora_alpha=16, lora_dropout=0.0, bias="none"`,
  `target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]`,
  `use_gradient_checkpointing="unsloth"`.
- `trl.SFTTrainer` + `SFTConfig(optim="adamw_8bit", lr=2e-4,
  lr_scheduler_type="cosine", warmup_ratio=0.05, epochs=3,
  per_device_train_batch_size=2, gradient_accumulation_steps=8, bf16=True,
  eval_strategy="epoch", seed=42, max_steps=<override>)`.
- Log `train_loss`, `eval_loss` (per epoch), `torch.cuda.max_memory_allocated()`.
- Import order: `unsloth` FIRST, before `unsloth_zoo`/`transformers`/`trl`/`peft`.

## Merge (stage `merge`)

- `model.save_pretrained_merged(merged_tmp, tokenizer, save_method="merged_16bit")`.
- Verify `config.json`, `tokenizer.json`, `tokenizer_config.json` exist.
- **Chat-template round-trip assertion:** reload tokenizer, render a 2-turn probe
  with `enable_thinking=False`, assert `<|im_start|>system/user/assistant/im_end`
  appear in order, `<think>` absent, special-token IDs preserved.

## Export (stage `export`) — explicit llama.cpp subprocess, NOT unsloth GGUF

`save_pretrained_gguf` is KNOWN-BROKEN for Qwen archs in this stack; do NOT
use it. Instead:

```bash
python <llama_cpp_dir>/convert_hf_to_gguf.py runs/<name>/merged \
  --outtype f16 --outfile runs/<name>/gguf/<name>-f16.gguf.tmp
<llama_cpp_dir>/build/bin/llama-quantize runs/<name>/gguf/<name>-f16.gguf \
  runs/<name>/gguf/<name>-Q4_K_M.gguf.tmp Q4_K_M   # repeat for Q8_0, Q5_K_M
```

All five targets (f16, Q8_0, Q5_K_M, Q4_K_M); `.tmp` files atomically replaced.

## Evaluation (stage `eval`) — f16-as-oracle

All generative probes: `llama-server` (`--seed 42 --temp 0 --top-k 1 --top-p 1.0`,
`enable_thinking=False`, `max_tokens=256`). Sequential per-quant runs.

1. **KLD vs f16:** `llama-perplexity --kl-divergence-base <f16.kld>` for each
   quant (f16 baseline runs once, unlink `.kld` afterwards — corpus ~2–4K tokens).
2. **IPIP 50-item Big Five flip rate:** public-domain Goldberg 1992 IPIP Big-Five
   Factor Markers (10 items × 5 traits, 18 reverse-keyed) via GBNF `root ::= [1-5]`
   on `/completion` with chat-template rendered in Python (never collides with
   thinking tags). Report item flip rate vs f16, strong flips (|Δ| ≥ 2), max
   trait-mean shift. Invert reverse-keyed (`6 - s`).
3. **Held-out style similarity:** embed outputs on held-out synthesized prompts
   with `BAAI/bge-small-en-v1.5` (384-d, L2-normalized); mean cosine vs f16
   (`cos_f16`) and vs gold lines (`cos_gold`); delta median word-length and
   punctuation-per-100-words vs f16.
4. **Assistant-bleed rate:** 30 curated OOD prompts (coding, modern tech, AI
   self-ID, refusal bait). Regex detector (`(?i)\b(as an ai|language model|i('m| am)
   an ai|knowledge cutoff|certainly!|here('s| is) a breakdown|qwen|alibaba|i cannot assist)\b`).
5. **Qualitative diff:** 3 unedited f16-vs-Q4_K_M pairs (1 held-out, 1 persona,
   1 OOD) → `qualitative_diff.json` → verbatim in `MODEL_CARD.md`.

**Sample table schema (illustrative):** 

| Quant | Size (GB) | KLD vs f16 ↓ | IPIP Flip % ↓ | Max ΔTrait ↓ | Style Cos (f16 / Gold) ↑ | ΔMedWordLen | ΔPunct/100w | Bleed % ↓ |

Primary metrics are deterministic (no LLM judge in v1).

## Card (stage `card`)

`MODEL_CARD.md` (auto-generated from `manifest.json` + `scorecard.json`):
- Run telemetry: base HF ID + commit SHA, corpus SHA-256 + line counts,
  `personaforge` + `llama.cpp` git SHAs, torch/transformers/peft/trl/unsloth
  versions, GPU model, peak VRAM MiB, per-stage wall-clock (s), GGUF sizes.
- Training generalization: final `train_loss` vs `eval_loss` per epoch (flags
  any `eval_loss > train_loss` gap).
- Full quantization scorecard table.
- 3 unedited f16-vs-Q4_K_M responses.
- Caveats: psychometrics ≠ personality validity; small-corpus overfitting;
  f16-as-oracle measures quantization loss, not absolute character quality;
  synthetic reverse-prompts carry base-model bias.

## Output layout

```text
runs/<name>/
├── config.resolved.yaml
├── manifest.json
├── MODEL_CARD.md
├── logs/<stage>.log
├── data/
│   ├── clean_lines.jsonl
│   ├── train_lines.jsonl
│   ├── holdout_lines.jsonl
│   ├── synth_pairs.jsonl
│   ├── synth_rejected.jsonl
│   ├── train_sft.jsonl
│   └── eval_sft.jsonl
├── adapter/
├── merged/
├── gguf/<name>-{f16,Q8_0,Q5_K_M,Q4_K_M}.gguf
└── eval/
    ├── holdout_eval.txt
    ├── kld.json
    ├── ipip_scores.json
    ├── style_metrics.json
    ├── bleed_results.json
    ├── qualitative_diff.json
    └── scorecard.json
```

## Testing

- Fast CPU suite (`pytest -m "not gpu"`, < 10s): config validation/CLI overrides,
  line cleaner/dedup, 85/15 stratified determinism, rejection filters, IPIP
  reverse-key scoring + flip math, bleed regex, `llama-perplexity` stdout parser,
  atomic `.tmp + os.replace` & `manifest.json` resume/hash-invalidation,
  `MODEL_CARD.md` renderer (mocked llama-server), config/modality seam.
- Real GPU smoke test (`pytest -m gpu`, ~2–3 min, 1× 3080): Qwen3-0.6B +
  30-line fixture, `max_steps=5`, `--quants f16,Q4_K_M`,
  `eval.smoke_subset=true`. Asserts GGUFs boot in `llama-server`, `KLD >= 0`,
  `scorecard.json` schema valid, `MODEL_CARD.md` written.

## Multimodal seam (design, NOT v1)

- `modality: "text"` in config; `validate` stage runs a `model_arch` capability
  check (reads first 1KB of config.json; asserts `Qwen3ForCausalLM` for text v1).
- When multimodal arrives: new config branch (`model_arch` != text), different
  llama.cpp export (`convert_hf_to_gguf.py --mmproj`), VLM fixtures — all
  additive, no v1 rearchitecture.

## README requirements

- Quickstart (exact commands, venv activation, llama.cpp verification, Sherlock
  run, resume command).
- Architecture diagram (ASCII/Mermaid, 7 stages + artifact map).
- Explicit non-goals (no web UI / no DDP / no Ollama Modelfile / no SillyTavern
  stub / no mandatory imatrix).
- Psychometrics-is-not-psychological-validity caveat + psychometric limits.
- Unfiltered OOD slice (real bleed failures verbatim).
- Version-pin philosophy (`requirements.lock` + `llama.cpp` SHA in every
  manifest/card).

## Constraints

- Dense Qwen3 only. Text-only in v1. No VLMs, no MoE.
- Use a Python 3.11+ virtual environment (reference Python 3.13 pins in `requirements.lock`).
- `llama.cpp` checkout path is configurable via `llama_cpp_dir` (defaults to `~/llama.cpp`).
- No squash commits; conventional commit messages; one logical change per commit.
- Conventional commit messages; do not push to origin except as specified.
- Don't commit `.gguf`/`merged/`/`adapter/`/`runs/` (gitignore).

## Honest failures to expect

- 30-line smoke fixture: loss may not converge meaningfully; judge by tests, not loss.
- A good personality after LoRA on ~300 lines is plausible but NOT guaranteed;
  report honestly in MODEL_CARD.md.
- IPIP self-report ≠ psychological validity; scorecard is a quantization-stability
  probe relative to f16, not a psychological verdict (this is in the card).
