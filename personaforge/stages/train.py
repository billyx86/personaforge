"""Stage 3 (`train`): single-GPU QLoRA/LoRA fine-tuning via unsloth + TRL SFTTrainer."""

from __future__ import annotations

import gc
import importlib.metadata
import os
import shutil
from pathlib import Path
from typing import Any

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
    pkgs = ("torch", "transformers", "peft", "trl", "datasets", "bitsandbytes", "unsloth", "unsloth_zoo")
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


def run_train(ctx: StageContext) -> StageResult:
    """Execute Stage 3 (`train`): single-GPU unsloth QLoRA SFT with assistant-only loss."""
    cfg = ctx.config
    data_dir = ctx.run_dir / "data"
    train_sft_path = data_dir / "train_sft.jsonl"
    eval_sft_path = data_dir / "eval_sft.jsonl"

    if not train_sft_path.is_file():
        raise FileNotFoundError(
            f"Missing training dataset {train_sft_path}; run stage 'synth' first."
        )

    # Single GPU only (NO DDP); set before importing unsloth/torch.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_id)

    # Import unsloth FIRST before transformers/trl/peft per TASK.md.
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Stage 'train' requires an NVIDIA CUDA GPU for unsloth QLoRA fine-tuning, "
            "but torch.cuda.is_available() is False."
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

    train_ds = load_dataset("json", data_files=str(train_sft_path), split="train")
    eval_ds = None
    if eval_sft_path.is_file() and eval_sft_path.stat().st_size > 0:
        loaded_eval = load_dataset("json", data_files=str(eval_sft_path), split="train")
        if len(loaded_eval) > 0:
            eval_ds = loaded_eval

    trainer_tmp_dir = ctx.run_dir / "_train_scratch.tmp"
    if trainer_tmp_dir.exists():
        shutil.rmtree(trainer_tmp_dir)
    trainer_tmp_dir.mkdir(parents=True, exist_ok=True)

    adapter_tmp_dir = ctx.run_dir / "adapter.tmp"
    if adapter_tmp_dir.exists():
        shutil.rmtree(adapter_tmp_dir)

    trainer = None
    global_step = 0
    try:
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

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            args=sft_args,
        )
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

        peak_vram_bytes = int(torch.cuda.max_memory_allocated())
        peak_vram_mib = round(peak_vram_bytes / (1024 * 1024), 2)
        final_train_loss = float(train_output.training_loss)
        epoch_history = _extract_epoch_history(log_history)

        _append_log(
            ctx.log_path,
            f"[train] finished global_step={global_step} "
            f"train_loss={final_train_loss:.6f} eval_loss={final_eval_loss} "
            f"peak_vram_mib={peak_vram_mib}",
        )
        for rec in epoch_history:
            _append_log(ctx.log_path, f"[train] metric {rec}")

        adapter_tmp_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_tmp_dir))
        tokenizer.save_pretrained(str(adapter_tmp_dir))
        atomic_write_json(
            adapter_tmp_dir / "train_metrics.json",
            {
                "train_loss": final_train_loss,
                "eval_loss": final_eval_loss,
                "global_step": global_step,
                "peak_vram_bytes": peak_vram_bytes,
                "peak_vram_mib": peak_vram_mib,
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
        del trainer, model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    adapter_files = sorted(p for p in adapter_final_dir.rglob("*") if p.is_file())
    outputs = [OutputArtifact.from_path(p, base_dir=ctx.run_dir) for p in adapter_files]
    return StageResult(
        outputs=outputs,
        telemetry={
            "gpu_id": cfg.gpu_id,
            "gpu_name": gpu_name,
            "peak_vram_bytes": peak_vram_bytes,
            "peak_vram_mib": peak_vram_mib,
            "train_loss": final_train_loss,
            "eval_loss": final_eval_loss,
            "global_step": global_step,
            "train_rows": len(train_ds),
            "eval_rows": len(eval_ds) if eval_ds is not None else 0,
            "epoch_history": epoch_history,
            "versions": _collect_package_versions(),
        },
    )
