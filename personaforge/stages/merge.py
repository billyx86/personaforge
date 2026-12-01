"""Stage 4 (`merge`): 16-bit LoRA merge and chat-template round-trip verification."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from personaforge.device import (
    mlx_peak_memory_mib,
    peak_rss_mib,
    release_cuda_memory,
    release_mlx_memory,
    resolve_backend,
)
from personaforge.io import atomic_dir_replace
from personaforge.manifest import OutputArtifact
from personaforge.stages.mlx_backend import is_mlx_adapter
from personaforge.stages.stub import StageContext, StageResult

REQUIRED_MERGED_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
REQUIRED_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
)


def _append_log(log_path: Path | None, message: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n")
        fh.flush()


def verify_merged_artifacts(merged_dir: Path | str) -> list[str]:
    """Assert required HF config and tokenizer files exist and are non-empty."""
    root = Path(merged_dir)
    missing: list[str] = []
    empty: list[str] = []
    for filename in REQUIRED_MERGED_FILES:
        fpath = root / filename
        if not fpath.is_file():
            missing.append(filename)
        elif fpath.stat().st_size == 0:
            empty.append(filename)

    if missing or empty:
        parts = []
        if missing:
            parts.append(f"missing={missing}")
        if empty:
            parts.append(f"empty={empty}")
        raise FileNotFoundError(
            f"Merged model directory {root} failed artifact verification ({', '.join(parts)})"
        )
    return list(REQUIRED_MERGED_FILES)


def capture_special_token_ids(tokenizer: Any) -> dict[str, int]:
    """Capture ChatML special token IDs from a tokenizer for round-trip preservation checks."""
    captured: dict[str, int] = {}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for tok in REQUIRED_SPECIAL_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if not isinstance(tid, int) or tid < 0 or (unk_id is not None and tid == unk_id):
            raise ValueError(
                f"Tokenizer does not map required special token {tok!r} to a valid ID (got {tid!r})"
            )
        captured[tok] = tid
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        captured["eos_token_id"] = eos_id
    return captured


def assert_chat_template_roundtrip(
    tokenizer: Any,
    system_prompt: str,
    *,
    reference_special_tokens: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Render a 2-turn ChatML probe with ``enable_thinking=False`` and verify invariants.

    Asserts:
    1. ``<|im_start|>system/user/assistant`` and ``<|im_end|>`` markers appear in strict order.
    2. ``<think>`` and ``</think>`` are absent.
    3. Special-token IDs (``<|im_start|>``, ``<|im_end|>``, ``eos_token_id``) are valid and
       match ``reference_special_tokens`` when supplied.
    """
    probe_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Good evening. What do you observe on my boots?"},
        {"role": "assistant", "content": "Red clay on your boot heel. You walked from Hampstead."},
        {"role": "user", "content": "And what do you make of the telegram?"},
    ]

    try:
        rendered = tokenizer.apply_chat_template(
            probe_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            probe_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    if not isinstance(rendered, str) or not rendered.strip():
        raise AssertionError("Chat-template round-trip rendered empty output")

    # Qwen3's official Jinja template closes an empty thinking block
    # (`<|im_start|>assistant\n<think>\n\n</think>\n\n`) when enable_thinking=False
    # specifically to suppress chain-of-thought. Accept that exact trailing empty
    # suppression block while failing on any other <think> / </think> occurrence.
    qwen3_empty_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    screened = (
        rendered[: -len("<think>\n\n</think>\n\n")]
        if rendered.endswith(qwen3_empty_suffix)
        else rendered
    )
    if "<think>" in screened or "</think>" in screened:
        raise AssertionError(
            "Chat-template round-trip leaked <think> tags despite enable_thinking=False"
        )

    expected_sequence = [
        "<|im_start|>system\n",
        system_prompt,
        "<|im_end|>",
        "<|im_start|>user\n",
        "Good evening. What do you observe on my boots?",
        "<|im_end|>",
        "<|im_start|>assistant\n",
        "Red clay on your boot heel. You walked from Hampstead.",
        "<|im_end|>",
        "<|im_start|>user\n",
        "And what do you make of the telegram?",
        "<|im_end|>",
        "<|im_start|>assistant\n",
    ]
    cursor = 0
    for marker in expected_sequence:
        pos = rendered.find(marker, cursor)
        if pos == -1:
            raise AssertionError(
                f"Chat-template round-trip failed: expected marker {marker!r} "
                f"after offset {cursor} in rendered template:\n{rendered!r}"
            )
        cursor = pos + len(marker)

    current_ids = capture_special_token_ids(tokenizer)
    if reference_special_tokens is not None:
        mismatches = {
            tok: (ref_id, current_ids.get(tok))
            for tok, ref_id in reference_special_tokens.items()
            if current_ids.get(tok) != ref_id
        }
        if mismatches:
            raise AssertionError(
                f"Special-token IDs drifted across merge: {mismatches}"
            )

    return {
        "ok": True,
        "rendered_chars": len(rendered),
        "special_token_ids": current_ids,
        "thinking_tags_absent": True,
    }


def run_merge(ctx: StageContext) -> StageResult:
    """Execute Stage 4 (`merge`): merge adapter to 16-bit HF dir and verify round-trip."""
    cfg = ctx.config
    adapter_dir = ctx.run_dir / "adapter"
    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            f"Adapter directory not found at {adapter_dir}; run stage 'train' first."
        )

    backend_info = resolve_backend(
        explicit=ctx.backend or cfg.backend,
        gpu_id=cfg.gpu_id,
        log_path=ctx.log_path,
    )
    chosen_backend = backend_info["backend"]
    mlx_adapter = is_mlx_adapter(adapter_dir)
    if mlx_adapter and chosen_backend != "mlx":
        raise RuntimeError(
            f"Adapter at {adapter_dir} was trained with the MLX backend and can only be merged with "
            f"backend='mlx' (resolved {chosen_backend!r}); re-run with --backend mlx or retrain."
        )
    if chosen_backend == "mlx" and not mlx_adapter:
        # PEFT adapter (trained on CUDA/CPU) on a Mac: merge via the transformers+peft CPU path.
        _append_log(ctx.log_path, "[merge] PEFT-format adapter with backend=mlx; merging on CPU")
        chosen_backend = "cpu"
    use_cuda = chosen_backend == "cuda"
    use_mlx = chosen_backend == "mlx"
    _append_log(
        ctx.log_path,
        f"[merge] resolved backend={chosen_backend} "
        f"(free_mib={backend_info['free_mib']}, reason={backend_info['reason']})",
    )

    merged_tmp_dir = ctx.run_dir / "merged.tmp"
    if merged_tmp_dir.exists():
        shutil.rmtree(merged_tmp_dir)

    model = None
    base_model = None
    peft_model = None
    tokenizer = None
    reloaded_tokenizer = None
    torch_mod = None
    save_method = "merged_16bit"

    try:
        if use_mlx:
            from transformers import AutoTokenizer

            from personaforge.stages.mlx_backend import fuse_lora_mlx

            # Reference IDs come from the tokenizer saved with the adapter at train time.
            ref_special_ids = capture_special_token_ids(AutoTokenizer.from_pretrained(str(adapter_dir)))
            fuse_info = fuse_lora_mlx(
                model_id=cfg.model_id,
                adapter_dir=adapter_dir,
                out_dir=merged_tmp_dir,
                log_path=ctx.log_path,
            )
            save_method = f"mlx_fuse_{fuse_info['dtype'].replace('mlx.core.', '')}"
        elif use_cuda:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)

            # Import unsloth FIRST before transformers/torch.
            import unsloth  # noqa: F401
            from unsloth import FastLanguageModel

            _append_log(
                ctx.log_path,
                f"[merge] loading adapter via unsloth from {adapter_dir} (gpu={cfg.gpu_id}, "
                f"max_seq_length={cfg.train.max_seq_length})",
            )

            import torch
            from transformers import AutoTokenizer

            torch_mod = torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(adapter_dir),
                max_seq_length=cfg.train.max_seq_length,
                dtype=torch.bfloat16,
                load_in_4bit=cfg.train.load_in_4bit,
            )
            ref_special_ids = capture_special_token_ids(tokenizer)

            _append_log(ctx.log_path, f"[merge] saving merged_16bit to {merged_tmp_dir}")
            model.save_pretrained_merged(
                str(merged_tmp_dir),
                tokenizer,
                save_method="merged_16bit",
            )
        else:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch_mod = torch
            save_method = "peft_merge_and_unload_cpu_fp16"
            _append_log(
                ctx.log_path,
                f"[merge] merging adapter on CPU via transformers + peft.merge_and_unload "
                f"(base={cfg.model_id}, adapter={adapter_dir})",
            )
            tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
            ref_special_ids = capture_special_token_ids(tokenizer)

            base_model = AutoModelForCausalLM.from_pretrained(
                cfg.model_id,
                torch_dtype=torch.float32,
                device_map=None,
            )
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            model = peft_model.merge_and_unload()
            model = model.to(torch.float16)

            merged_tmp_dir.mkdir(parents=True, exist_ok=True)
            _append_log(ctx.log_path, f"[merge] saving CPU merged fp16 weights to {merged_tmp_dir}")
            model.save_pretrained(str(merged_tmp_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_tmp_dir))

        verify_merged_artifacts(merged_tmp_dir)
        # Do NOT pass fix_mistral_regex=True: transformers 5.5.0 crashes with
        # AttributeError on this tokenizer; the warning is benign until upstream fixes the flag.
        reloaded_tokenizer = AutoTokenizer.from_pretrained(str(merged_tmp_dir))
        template_check = assert_chat_template_roundtrip(
            reloaded_tokenizer,
            cfg.system_prompt,
            reference_special_tokens=ref_special_ids,
        )

        peak_vram_mib: float | None = (
            round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if (use_cuda and torch_mod is not None and torch_mod.cuda.is_available())
            else (mlx_peak_memory_mib() if use_mlx else None)
        )
        peak_ram_mib = peak_rss_mib()

        merged_final_dir = atomic_dir_replace(merged_tmp_dir, ctx.run_dir / "merged")
        _append_log(
            ctx.log_path,
            f"[merge] DONE backend={chosen_backend} merged_dir={merged_final_dir} "
            f"peak_vram_mib={peak_vram_mib} peak_ram_mib={peak_ram_mib} "
            f"special_token_ids={template_check['special_token_ids']}",
        )
    except BaseException:
        if merged_tmp_dir.exists():
            shutil.rmtree(merged_tmp_dir, ignore_errors=True)
        raise
    finally:
        model = None
        peft_model = None
        base_model = None
        tokenizer = None
        reloaded_tokenizer = None
        torch_mod = None
        if use_mlx:
            release_mlx_memory(log_path=ctx.log_path)
        else:
            release_cuda_memory(log_path=ctx.log_path)

    merged_files = sorted(p for p in merged_final_dir.rglob("*") if p.is_file())
    outputs = [OutputArtifact.from_path(p, base_dir=ctx.run_dir) for p in merged_files]
    return StageResult(
        outputs=outputs,
        telemetry={
            "backend": chosen_backend,
            "save_method": save_method,
            "peak_vram_mib": peak_vram_mib,
            "peak_ram_mib": peak_ram_mib,
            "verified_files": list(REQUIRED_MERGED_FILES),
            "chat_template_check": template_check,
            "file_count": len(outputs),
        },
    )
