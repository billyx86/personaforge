"""Stage 3 (`train`): single-GPU unsloth QLoRA, Apple-silicon MLX (Q)LoRA, or CPU transformers+PEFT LoRA SFT."""

from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
from pathlib import Path
from typing import Any

from personaforge.device import peak_rss_mib, release_cuda_memory, release_mlx_memory, resolve_backend
from personaforge.io import atomic_dir_replace, atomic_write_json
from personaforge.manifest import OutputArtifact
from personaforge.stages.stub import StageContext, StageResult

LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"


def _append_log(log_path: Path | None, message: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n")
        fh.flush()


def _collect_package_versions() -> dict[str, str | None]:
    pkgs = (
        "torch",
        "transformers",
        "peft",
        "trl",
        "datasets",
        "bitsandbytes",
        "unsloth",
        "unsloth_zoo",
        "mlx",
        "mlx-lm",
    )
    versions: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _extract_epoch_history(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize train/eval loss progression by epoch from Trainer ``log_history``."""
    summary: list[dict[str, Any]] = []
    for entry in log_history:
        if "loss" in entry or "eval_loss" in entry or "train_loss" in entry:
            rec: dict[str, Any] = {}
            for key in ("epoch", "step", "loss", "train_loss", "eval_loss", "learning_rate"):
                if key in entry:
                    rec[key] = entry[key]
            summary.append(rec)
    return summary


def _load_sft_jsonl(path: Path) -> Any:
    """Load SFT JSONL into a ``datasets.Dataset`` containing the ``text`` field."""
    from datasets import Dataset

    rows: list[dict[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if "text" in obj and isinstance(obj["text"], str):
            rows.append({"text": obj["text"]})
    return Dataset.from_list(rows)


def _peak_ram_mib() -> float:
    """Return process peak resident set size in MiB (platform-aware ``ru_maxrss`` units)."""
    return peak_rss_mib()


def _run_train_mlx(ctx: StageContext, backend_info: dict[str, Any]) -> StageResult:
    """MLX (Apple silicon) training path: mlx_lm LoRA/QLoRA → MLX-format adapter dir."""
    from personaforge.stages.mlx_backend import train_lora_mlx

    cfg = ctx.config
    data_dir = ctx.run_dir / "data"
    adapter_tmp_dir = ctx.run_dir / "adapter.tmp"
    if adapter_tmp_dir.exists():
        shutil.rmtree(adapter_tmp_dir)
    _append_log(
        ctx.log_path,
        f"[train] starting MLX {'QLoRA' if cfg.train.load_in_4bit else 'LoRA'} on Apple silicon "
        f"model={cfg.model_id} epochs={cfg.train.epochs} max_steps={cfg.train.max_steps}",
    )
    try:
        metrics = train_lora_mlx(
            model_id=cfg.model_id,
            train_sft_path=data_dir / "train_sft.jsonl",
            eval_sft_path=data_dir / "eval_sft.jsonl",
            adapter_out_dir=adapter_tmp_dir,
            lora_r=cfg.train.lora_r,
            lora_alpha=cfg.train.lora_alpha,
            lora_dropout=cfg.train.lora_dropout,
            lr=cfg.train.lr,
            epochs=cfg.train.epochs,
            max_steps=cfg.train.max_steps,
            batch_size=cfg.train.batch_size,
            grad_accum=cfg.train.grad_accum,
            max_seq_length=cfg.train.max_seq_length,
            load_in_4bit=cfg.train.load_in_4bit,
            seed=cfg.seed,
            log_path=ctx.log_path,
        )
        peak_ram_mib = _peak_ram_mib()
        epoch_history = _extract_epoch_history(metrics["history"])
        _append_log(
            ctx.log_path,
            f"[train] finished backend=mlx global_step={metrics['global_step']} "
            f"train_loss={metrics['train_loss']:.6f} eval_loss={metrics['eval_loss']} "
            f"peak_unified_mib={metrics['peak_unified_mib']} peak_ram_mib={peak_ram_mib}",
        )
        atomic_write_json(
            adapter_tmp_dir / "train_metrics.json",
            {
                "backend": "mlx",
                "train_loss": metrics["train_loss"],
                "eval_loss": metrics["eval_loss"],
                "global_step": metrics["global_step"],
                # Apple silicon has unified memory; report MLX peak as the "VRAM" figure.
                "peak_vram_bytes": int(metrics["peak_unified_mib"] * 1024 * 1024),
                "peak_vram_mib": metrics["peak_unified_mib"],
                "peak_ram_mib": peak_ram_mib,
                "gpu_name": "Apple silicon (MLX/Metal)",
                "epoch_history": epoch_history,
            },
        )
        adapter_final_dir = atomic_dir_replace(adapter_tmp_dir, ctx.run_dir / "adapter")
    except BaseException:
        if adapter_tmp_dir.exists():
            shutil.rmtree(adapter_tmp_dir, ignore_errors=True)
        raise
    finally:
        release_mlx_memory(log_path=ctx.log_path)

    adapter_files = sorted(p for p in adapter_final_dir.rglob("*") if p.is_file())
    outputs = [OutputArtifact.from_path(p, base_dir=ctx.run_dir) for p in adapter_files]
    return StageResult(
        outputs=outputs,
        telemetry={
            "backend": "mlx",
            "backend_reason": backend_info["reason"],
            "gpu_id": cfg.gpu_id,
            "gpu_name": "Apple silicon (MLX/Metal)",
            "peak_vram_bytes": int(metrics["peak_unified_mib"] * 1024 * 1024),
            "peak_vram_mib": metrics["peak_unified_mib"],
            "peak_ram_mib": peak_ram_mib,
            "train_loss": metrics["train_loss"],
            "eval_loss": metrics["eval_loss"],
            "global_step": metrics["global_step"],
            "micro_iters": metrics["micro_iters"],
            "train_seconds": metrics["train_seconds"],
            "train_rows": metrics["train_rows"],
            "eval_rows": metrics["eval_rows"],
            "epoch_history": epoch_history,
            "versions": _collect_package_versions(),
        },
    )


def run_train(ctx: StageContext) -> StageResult:
    """Execute Stage 3 (`train`): unsloth QLoRA on CUDA, mlx_lm (Q)LoRA on MLX, or PEFT LoRA on CPU."""
    cfg = ctx.config
    data_dir = ctx.run_dir / "data"
    train_sft_path = data_dir / "train_sft.jsonl"
    eval_sft_path = data_dir / "eval_sft.jsonl"

    if not train_sft_path.is_file():
        raise FileNotFoundError(
            f"Missing training dataset {train_sft_path}; run stage 'synth' first."
        )

    backend_info = resolve_backend(
        explicit=ctx.backend or cfg.backend,
        gpu_id=cfg.gpu_id,
        log_path=ctx.log_path,
    )
    chosen_backend = backend_info["backend"]
    _append_log(
        ctx.log_path,
        f"[train] resolved backend={chosen_backend} "
        f"(free_mib={backend_info['free_mib']}, reason={backend_info['reason']})",
    )

    if chosen_backend == "mlx":
        return _run_train_mlx(ctx, backend_info)

    use_cuda = chosen_backend == "cuda"
    train_on_responses_only = None

    trainer_tmp_dir = ctx.run_dir / "_train_scratch.tmp"
    adapter_tmp_dir = ctx.run_dir / "adapter.tmp"

    model = None
    tokenizer = None
    trainer = None
    train_ds = None
    eval_ds = None
    train_output = None
    global_step = 0
    train_rows = 0
    eval_rows = 0
    gpu_name: str | None = None

    try:
        if use_cuda:
            # Single GPU only (NO DDP); set before importing unsloth/torch.
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)

            # Import unsloth FIRST before transformers/trl/peft so its patches apply cleanly.
            import unsloth  # noqa: F401
            from unsloth import FastLanguageModel
            from unsloth.chat_templates import train_on_responses_only as _unsloth_toro

            train_on_responses_only = _unsloth_toro

            import torch
            from trl import SFTConfig, SFTTrainer

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "Stage 'train' selected backend='cuda', but torch.cuda.is_available() is False."
                )

            torch.cuda.reset_peak_memory_stats()
            gpu_name = torch.cuda.get_device_name(0)

            _append_log(
                ctx.log_path,
                f"[train] starting single-GPU QLoRA on gpu={cfg.gpu_id} ({gpu_name}) "
                f"model={cfg.model_id} load_in_4bit={cfg.train.load_in_4bit} "
                f"epochs={cfg.train.epochs} max_steps={cfg.train.max_steps}",
            )

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=cfg.model_id,
                max_seq_length=cfg.train.max_seq_length,
                dtype=torch.bfloat16,
                load_in_4bit=cfg.train.load_in_4bit,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg.train.lora_r,
                target_modules=list(LORA_TARGET_MODULES),
                lora_alpha=cfg.train.lora_alpha,
                lora_dropout=cfg.train.lora_dropout,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=cfg.seed,
                max_seq_length=cfg.train.max_seq_length,
            )
        else:
            # Pure CPU path: plain transformers float32 + PEFT LoRA, no unsloth, no bitsandbytes.
            import torch
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from trl import SFTConfig, SFTTrainer

            gpu_name = "CPU"
            cpu_batch_size = min(cfg.train.batch_size, 1)
            cpu_grad_accum = min(cfg.train.grad_accum, 2)
            _append_log(
                ctx.log_path,
                f"[train] starting CPU LoRA (transformers float32 + peft, no bitsandbytes) "
                f"model={cfg.model_id} epochs={cfg.train.epochs} max_steps={cfg.train.max_steps} "
                f"batch_size={cpu_batch_size} grad_accum={cpu_grad_accum}",
            )

            tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                cfg.model_id,
                torch_dtype=torch.float32,
                device_map=None,
            )
            if hasattr(model, "config") and hasattr(model.config, "use_cache"):
                model.config.use_cache = False

            lora_config = LoraConfig(
                r=cfg.train.lora_r,
                lora_alpha=cfg.train.lora_alpha,
                lora_dropout=cfg.train.lora_dropout,
                bias="none",
                target_modules=list(LORA_TARGET_MODULES),
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)

        train_ds = _load_sft_jsonl(train_sft_path)
        train_rows = len(train_ds)
        if eval_sft_path.is_file() and eval_sft_path.stat().st_size > 0:
            loaded_eval = _load_sft_jsonl(eval_sft_path)
            if len(loaded_eval) > 0:
                eval_ds = loaded_eval
                eval_rows = len(eval_ds)

        if trainer_tmp_dir.exists():
            shutil.rmtree(trainer_tmp_dir)
        trainer_tmp_dir.mkdir(parents=True, exist_ok=True)

        if adapter_tmp_dir.exists():
            shutil.rmtree(adapter_tmp_dir)

        if use_cuda:
            sft_args = SFTConfig(
                output_dir=str(trainer_tmp_dir),
                optim="adamw_8bit",
                learning_rate=cfg.train.lr,
                lr_scheduler_type="cosine",
                warmup_ratio=0.05,
                num_train_epochs=cfg.train.epochs,
                max_steps=cfg.train.max_steps,
                per_device_train_batch_size=cfg.train.batch_size,
                gradient_accumulation_steps=cfg.train.grad_accum,
                bf16=True,
                fp16=False,
                eval_strategy="epoch" if eval_ds is not None else "no",
                save_strategy="no",
                logging_steps=1,
                report_to="none",
                seed=cfg.seed,
                dataset_text_field="text",
                max_length=cfg.train.max_seq_length,
                packing=False,
            )
        else:
            sft_args = SFTConfig(
                output_dir=str(trainer_tmp_dir),
                optim="adamw_torch",
                learning_rate=cfg.train.lr,
                lr_scheduler_type="cosine",
                warmup_ratio=0.05,
                num_train_epochs=cfg.train.epochs,
                max_steps=cfg.train.max_steps,
                per_device_train_batch_size=min(cfg.train.batch_size, 1),
                gradient_accumulation_steps=min(cfg.train.grad_accum, 2),
                bf16=False,
                fp16=False,
                use_cpu=True,
                dataloader_pin_memory=False,
                eval_strategy="epoch" if (eval_ds is not None and cfg.train.max_steps <= 0) else "no",
                save_strategy="no",
                logging_steps=1,
                report_to="none",
                seed=cfg.seed,
                dataset_text_field="text",
                max_length=cfg.train.max_seq_length,
                packing=False,
            )

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            args=sft_args,
        )
        if use_cuda and train_on_responses_only is not None:
            trainer = train_on_responses_only(
                trainer,
                instruction_part=INSTRUCTION_PART,
                response_part=RESPONSE_PART,
            )

        train_output = trainer.train()
        log_history = list(trainer.state.log_history)
        global_step = int(trainer.state.global_step)

        eval_losses = [e["eval_loss"] for e in log_history if "eval_loss" in e]
        final_eval_loss: float | None = float(eval_losses[-1]) if eval_losses else None
        if eval_ds is not None and final_eval_loss is None:
            eval_metrics = trainer.evaluate()
            if "eval_loss" in eval_metrics:
                final_eval_loss = float(eval_metrics["eval_loss"])
                log_history.append(
                    {
                        "epoch": trainer.state.epoch,
                        "step": global_step,
                        "eval_loss": final_eval_loss,
                    }
                )

        peak_vram_bytes: int | None
        peak_vram_mib: float | None
        if use_cuda:
            vram_bytes = int(torch.cuda.max_memory_allocated())
            peak_vram_bytes = vram_bytes
            peak_vram_mib = round(vram_bytes / (1024 * 1024), 2)
        else:
            peak_vram_bytes = None
            peak_vram_mib = None
        peak_ram_mib = _peak_ram_mib()
        final_train_loss = float(train_output.training_loss)
        epoch_history = _extract_epoch_history(log_history)

        _append_log(
            ctx.log_path,
            f"[train] finished backend={chosen_backend} global_step={global_step} "
            f"train_loss={final_train_loss:.6f} eval_loss={final_eval_loss} "
            f"peak_vram_mib={peak_vram_mib} peak_ram_mib={peak_ram_mib}",
        )
        for rec in epoch_history:
            _append_log(ctx.log_path, f"[train] metric {rec}")

        adapter_tmp_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_tmp_dir))
        tokenizer.save_pretrained(str(adapter_tmp_dir))
        atomic_write_json(
            adapter_tmp_dir / "train_metrics.json",
            {
                "backend": chosen_backend,
                "train_loss": final_train_loss,
                "eval_loss": final_eval_loss,
                "global_step": global_step,
                "peak_vram_bytes": peak_vram_bytes,
                "peak_vram_mib": peak_vram_mib,
                "peak_ram_mib": peak_ram_mib,
                "gpu_name": gpu_name,
                "epoch_history": epoch_history,
            },
        )

        adapter_final_dir = atomic_dir_replace(adapter_tmp_dir, ctx.run_dir / "adapter")
    except BaseException:
        if adapter_tmp_dir.exists():
            shutil.rmtree(adapter_tmp_dir, ignore_errors=True)
        raise
    finally:
        if trainer_tmp_dir.exists():
            shutil.rmtree(trainer_tmp_dir, ignore_errors=True)
        trainer = None
        model = None
        tokenizer = None
        train_ds = None
        eval_ds = None
        train_output = None
        release_cuda_memory(log_path=ctx.log_path)

    adapter_files = sorted(p for p in adapter_final_dir.rglob("*") if p.is_file())
    outputs = [OutputArtifact.from_path(p, base_dir=ctx.run_dir) for p in adapter_files]
    return StageResult(
        outputs=outputs,
        telemetry={
            "backend": chosen_backend,
            "gpu_id": cfg.gpu_id,
            "gpu_name": gpu_name,
            "peak_vram_bytes": peak_vram_bytes,
            "peak_vram_mib": peak_vram_mib,
            "peak_ram_mib": peak_ram_mib,
            "train_loss": final_train_loss,
            "eval_loss": final_eval_loss,
            "global_step": global_step,
            "train_rows": train_rows,
            "eval_rows": eval_rows,
            "epoch_history": epoch_history,
            "versions": _collect_package_versions(),
        },
    )
