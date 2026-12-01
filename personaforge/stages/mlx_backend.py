"""Apple-silicon MLX backend helpers for `synth`, `train` and `merge`.

Import-clean: ``mlx`` / ``mlx_lm`` are imported lazily inside functions only, so this module
(and every stage that imports it) stays importable on the light CI dependency set.

The MLX path mirrors the CUDA path's semantics as closely as MLX allows:

- ``train``: LoRA on the same seven projection modules with PEFT-equivalent scaling
  (``scale = lora_alpha / lora_r``). ``load_in_4bit`` quantizes the frozen base to 4-bit
  affine (group size 64) in memory, i.e. QLoRA. Loss is masked to assistant responses only
  (equivalent to unsloth's ``train_on_responses_only``). Optimizer is AdamW with linear warmup
  (5% of optimizer steps) then cosine decay. ``max_steps`` / ``grad_accum`` count *optimizer*
  steps exactly like HF ``SFTConfig``.
- ``merge``: the adapter is fused into a **full-precision** reload of the base (never into the
  4-bit training copy), matching unsloth's ``merged_16bit`` behaviour, then saved as HF-layout
  safetensors that llama.cpp's ``convert_hf_to_gguf.py`` consumes.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

LORA_KEYS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
QLORA_GROUP_SIZE = 64
QLORA_BITS = 4
WARMUP_RATIO = 0.05
RESPONSE_MARKER = "<|im_start|>assistant\n"
ADAPTER_WEIGHTS_FILE = "adapters.safetensors"
ADAPTER_CONFIG_FILE = "adapter_config.json"
MLX_ADAPTER_FORMAT = "mlx_lm_lora"


def _append_log(log_path: Path | None, message: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n")
        fh.flush()


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested without mlx installed)
# --------------------------------------------------------------------------------------


def plan_mlx_iters(
    *,
    n_rows: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    max_steps: int,
) -> tuple[int, int]:
    """Translate HF-style step semantics into mlx_lm micro-batch iterations.

    Returns ``(iters, optimizer_steps)`` where ``iters`` is the number of micro-batches fed to
    ``mlx_lm.tuner.trainer.train`` (always a multiple of ``grad_accum``) and
    ``optimizer_steps = iters // grad_accum``.

    - ``max_steps > 0``: exactly ``max_steps`` optimizer steps (HF ``max_steps`` semantics).
    - otherwise: ``ceil(epochs * ceil(n_rows / batch_size) / grad_accum)`` optimizer steps.
    """
    if batch_size < 1 or grad_accum < 1:
        raise ValueError("batch_size and grad_accum must be >= 1")
    if max_steps > 0:
        opt_steps = max_steps
    else:
        if n_rows < 1:
            raise ValueError("Cannot plan training on an empty dataset")
        micro_per_epoch = math.ceil(n_rows / batch_size)
        opt_steps = max(1, math.ceil(epochs * micro_per_epoch / grad_accum))
    return opt_steps * grad_accum, opt_steps


def warmup_steps_for(opt_steps: int, ratio: float = WARMUP_RATIO) -> int:
    """HF-style ``warmup_ratio`` → integer warmup optimizer steps (ceil, like transformers)."""
    if opt_steps <= 0:
        return 0
    return min(opt_steps - 1, math.ceil(opt_steps * ratio)) if opt_steps > 1 else 0


def response_offset(text: str, encode: Callable[[str], Sequence[int]], marker: str = RESPONSE_MARKER) -> int:
    """Token offset of the last assistant response in a rendered ChatML sample.

    Tokens before this offset (system + user turns + the ``<|im_start|>assistant\\n`` header)
    are excluded from the loss, mirroring unsloth's ``train_on_responses_only``. Returns ``0``
    (train on everything) if the marker is absent.
    """
    pos = text.rfind(marker)
    if pos < 0:
        return 0
    return len(encode(text[: pos + len(marker)]))


def lora_parameters(*, rank: int, alpha: int, dropout: float) -> dict[str, Any]:
    """mlx_lm LoRA config with PEFT-equivalent scaling (``scale = alpha / r``)."""
    return {
        "rank": int(rank),
        "scale": float(alpha) / float(rank),
        "dropout": float(dropout),
        "keys": list(LORA_KEYS),
    }


def is_mlx_adapter(adapter_dir: Path | str) -> bool:
    """True if ``adapter_dir`` holds an MLX (mlx_lm) LoRA adapter rather than a PEFT one."""
    root = Path(adapter_dir)
    cfg_path = root / ADAPTER_CONFIG_FILE
    if not (root / ADAPTER_WEIGHTS_FILE).is_file() or not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(cfg, dict) and "lora_parameters" in cfg


class ResponseMaskedDataset:
    """Pre-tokenized ``(tokens, response_offset)`` dataset for ``mlx_lm`` ``iterate_batches``."""

    def __init__(
        self,
        texts: Sequence[str],
        encode: Callable[[str], Sequence[int]],
        max_seq_length: int | None = None,
    ) -> None:
        if max_seq_length is not None and max_seq_length < 0:
            raise ValueError("max_seq_length must be >= 0")
        self._items: list[tuple[list[int], int]] = []
        for text in texts:
            tokens = list(encode(text))
            if max_seq_length is not None:
                tokens = tokens[:max_seq_length]
            if len(tokens) < 2:
                continue
            offset = response_offset(text, encode)
            if offset >= len(tokens) - 1:
                continue
            self._items.append((tokens, offset))

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self._items[idx]

    def __len__(self) -> int:
        return len(self._items)


def load_sft_texts(path: Path) -> list[str]:
    """Read the ``text`` field of every row of an SFT JSONL file."""
    rows: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if isinstance(obj.get("text"), str):
            rows.append(obj["text"])
    return rows


# --------------------------------------------------------------------------------------
# MLX runtime (lazy imports)
# --------------------------------------------------------------------------------------


def _hf_tokenizer(tokenizer: Any) -> Any:
    """Unwrap mlx_lm's ``TokenizerWrapper`` to the underlying HF tokenizer."""
    return getattr(tokenizer, "_tokenizer", tokenizer)


def _encode_fn(tokenizer: Any) -> Callable[[str], list[int]]:
    hf_tok = _hf_tokenizer(tokenizer)

    def _encode(text: str) -> list[int]:
        return list(hf_tok.encode(text, add_special_tokens=False))

    return _encode


class MLXGenerator:
    """In-process text generator on MLX (used by `synth` for reverse prompts)."""

    def __init__(self, model_id: str, *, seed: int | None = None, log_path: Path | None = None) -> None:
        import mlx.core as mx
        from mlx_lm import load

        if seed is not None:
            mx.random.seed(seed)
        mx.reset_peak_memory()
        _append_log(log_path, f"[mlx] loading base model {model_id} (full precision, Metal)")
        loaded: Any = load(model_id)
        self.model, self._wrapper = loaded[0], loaded[1]
        self.tokenizer = _hf_tokenizer(self._wrapper)
        self.log_path = log_path

    def generate(
        self,
        prompt_text: str,
        *,
        max_new_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> tuple[str, float]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temperature, top_p=0.9 if temperature > 0.0 else 0.0)
        prompt_ids = _encode_fn(self._wrapper)(prompt_text)
        t0 = time.monotonic()
        token_ids: list[int] = []
        for resp in stream_generate(
            self.model,
            self._wrapper,
            prompt_ids,
            max_tokens=max_new_tokens,
            sampler=sampler,
        ):
            token_ids.append(int(resp.token))
            if time.monotonic() - t0 >= timeout_s:
                break
        elapsed = time.monotonic() - t0
        text = str(self.tokenizer.decode(token_ids, skip_special_tokens=True)).strip()
        return text, elapsed

    def close(self) -> None:
        self.model = None
        self._wrapper = None
        self.tokenizer = None


def train_lora_mlx(
    *,
    model_id: str,
    train_sft_path: Path,
    eval_sft_path: Path | None,
    adapter_out_dir: Path,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lr: float,
    epochs: int,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    max_seq_length: int,
    load_in_4bit: bool,
    seed: int,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Run LoRA / QLoRA SFT with mlx_lm and save an MLX adapter + tokenizer to ``adapter_out_dir``.

    Returns a metrics dict (train/eval loss, steps, history, peak memory).
    """
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx_lm import load
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.trainer import TrainingArgs, evaluate, train
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import quantize_model

    mx.random.seed(seed)
    np.random.seed(seed)
    mx.reset_peak_memory()

    _append_log(log_path, f"[mlx] loading base {model_id} for LoRA (load_in_4bit={load_in_4bit})")
    loaded: Any = load(model_id, return_config=True)
    model, wrapper, model_config = loaded
    if load_in_4bit:
        model, _ = quantize_model(model, model_config, group_size=QLORA_GROUP_SIZE, bits=QLORA_BITS)
        _append_log(log_path, f"[mlx] quantized frozen base to {QLORA_BITS}-bit (group={QLORA_GROUP_SIZE}) → QLoRA")

    encode = _encode_fn(wrapper)
    train_ds = ResponseMaskedDataset(load_sft_texts(train_sft_path), encode, max_seq_length=max_seq_length)
    eval_ds: ResponseMaskedDataset | None = None
    if eval_sft_path is not None and eval_sft_path.is_file() and eval_sft_path.stat().st_size > 0:
        loaded = ResponseMaskedDataset(load_sft_texts(eval_sft_path), encode, max_seq_length=max_seq_length)
        if len(loaded) > 0:
            eval_ds = loaded
    if len(train_ds) == 0:
        raise ValueError(f"Training dataset {train_sft_path} produced no tokenized rows")

    eff_batch = min(batch_size, len(train_ds))
    iters, opt_steps = plan_mlx_iters(
        n_rows=len(train_ds), batch_size=eff_batch, grad_accum=grad_accum, epochs=epochs, max_steps=max_steps
    )
    warmup = warmup_steps_for(opt_steps)

    model.freeze()
    lora_params = lora_parameters(rank=lora_r, alpha=lora_alpha, dropout=lora_dropout)
    num_layers = len(model.layers)
    linear_to_lora_layers(model, num_layers, lora_params)

    decay_steps = max(1, opt_steps - warmup)
    cosine = optim.cosine_decay(lr, decay_steps)
    schedule = (
        optim.join_schedules([optim.linear_schedule(0.0, lr, warmup), cosine], [warmup + 1]) if warmup > 0 else cosine
    )
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.0)

    history: list[dict[str, Any]] = []

    class _Collector(TrainingCallback):
        def on_train_loss_report(self, info: dict[str, Any]) -> None:
            step = int(info["iteration"]) // grad_accum
            rec = {
                "step": step,
                "epoch": round(step * grad_accum * eff_batch / len(train_ds), 4),
                "loss": float(info["train_loss"]),
                "learning_rate": float(info["learning_rate"]),
            }
            history.append(rec)
            _append_log(log_path, f"[mlx] step={step}/{opt_steps} loss={rec['loss']:.4f} lr={rec['learning_rate']:.3e}")

    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_out_dir / ADAPTER_WEIGHTS_FILE
    args = TrainingArgs(
        batch_size=eff_batch,
        iters=iters,
        val_batches=0,
        steps_per_report=grad_accum,
        steps_per_eval=iters + 1,
        steps_per_save=iters + 1,
        max_seq_length=max_seq_length,
        adapter_file=str(adapter_file),
        grad_checkpoint=True,
        grad_accumulation_steps=grad_accum,
    )
    _append_log(
        log_path,
        f"[mlx] training rows={len(train_ds)} eval_rows={len(eval_ds) if eval_ds else 0} "
        f"batch={eff_batch} grad_accum={grad_accum} micro_iters={iters} optimizer_steps={opt_steps} "
        f"warmup={warmup} lr={lr} r={lora_r} alpha={lora_alpha} layers={num_layers}",
    )
    t0 = time.monotonic()
    train(model=model, optimizer=optimizer, train_dataset=train_ds, args=args, training_callback=_Collector())
    train_seconds = round(time.monotonic() - t0, 2)

    train_losses = [h["loss"] for h in history]
    final_train_loss = float(sum(train_losses) / len(train_losses)) if train_losses else float("nan")

    final_eval_loss: float | None = None
    if eval_ds is not None:
        # batch_size=1 so mlx_lm iterate_batches never drops a trailing incomplete batch of longest holdout rows.
        final_eval_loss = float(
            evaluate(
                model=model,
                dataset=eval_ds,
                batch_size=1,
                num_batches=-1,
                max_seq_length=max_seq_length,
            )
        )
        history.append({"step": opt_steps, "epoch": history[-1]["epoch"] if history else None, "eval_loss": final_eval_loss})
        _append_log(log_path, f"[mlx] eval_loss={final_eval_loss:.4f}")

    adapter_config = {
        "format": MLX_ADAPTER_FORMAT,
        "fine_tune_type": "lora",
        "model": model_id,
        "num_layers": num_layers,
        "lora_parameters": lora_params,
        "load_in_4bit": load_in_4bit,
        "quantization": {"group_size": QLORA_GROUP_SIZE, "bits": QLORA_BITS} if load_in_4bit else None,
        "seed": seed,
    }
    (adapter_out_dir / ADAPTER_CONFIG_FILE).write_text(json.dumps(adapter_config, indent=2, sort_keys=True), encoding="utf-8")
    _hf_tokenizer(wrapper).save_pretrained(str(adapter_out_dir))

    peak_mib = round(int(mx.get_peak_memory()) / (1024 * 1024), 2)
    model = None
    return {
        "train_loss": final_train_loss,
        "eval_loss": final_eval_loss,
        "global_step": opt_steps,
        "micro_iters": iters,
        "train_seconds": train_seconds,
        "history": history,
        "peak_unified_mib": peak_mib,
        "train_rows": len(train_ds),
        "eval_rows": len(eval_ds) if eval_ds is not None else 0,
    }


def fuse_lora_mlx(*, model_id: str, adapter_dir: Path, out_dir: Path, log_path: Path | None = None) -> dict[str, Any]:
    """Fuse an MLX LoRA adapter into a full-precision base and save HF-layout safetensors.

    Returns ``{"tokenizer": hf_tokenizer, "dtype": str, "fused_layers": int}``. The returned
    tokenizer is the base tokenizer (for special-token reference IDs).
    """
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from mlx_lm import load
    from mlx_lm.utils import load_adapters, save

    mx.reset_peak_memory()
    _append_log(log_path, f"[mlx] reloading base {model_id} at full precision for fuse")
    loaded: Any = load(model_id, return_config=True)
    model, wrapper, config = loaded
    model = load_adapters(model, str(adapter_dir))

    fused = [(name, mod.fuse(dequantize=False)) for name, mod in model.named_modules() if hasattr(mod, "fuse")]
    if not fused:
        raise RuntimeError(f"No LoRA layers found to fuse from adapter {adapter_dir}")
    model.update_modules(tree_unflatten(fused))
    config.pop("quantization", None)
    config.pop("quantization_config", None)

    weight_dtype = str(model.layers[0].self_attn.q_proj.weight.dtype)
    _append_log(log_path, f"[mlx] fused {len(fused)} LoRA layers (dtype={weight_dtype}); saving to {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    save(out_dir, model_id, model, wrapper, config, donate_model=False)
    tokenizer = _hf_tokenizer(wrapper)
    model = None
    return {"tokenizer": tokenizer, "dtype": weight_dtype, "fused_layers": len(fused)}
