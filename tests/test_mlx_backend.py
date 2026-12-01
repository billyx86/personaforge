"""CPU-only unit tests for the MLX backend: resolution, step planning, response masking, adapter detection."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from personaforge import device
from personaforge.config import load_config
from personaforge.device import resolve_backend
from personaforge.stages.eval import _llama_backend_args
from personaforge.stages.mlx_backend import (
    LORA_KEYS,
    ResponseMaskedDataset,
    is_mlx_adapter,
    lora_parameters,
    plan_mlx_iters,
    response_offset,
    warmup_steps_for,
)
from personaforge.stages.train import LORA_TARGET_MODULES

# ---------------------------------------------------------------- backend resolution


def test_explicit_mlx_available(tmp_path: Path) -> None:
    log = tmp_path / "d.log"
    res = resolve_backend(explicit="mlx", mlx_available=True, cuda_available=None, log_path=log)
    assert res["backend"] == "mlx"
    assert "backend=mlx" in log.read_text(encoding="utf-8")


def test_explicit_mlx_does_not_probe_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("explicit mlx must not probe CUDA")

    monkeypatch.setattr(device, "_probe_cuda_available", _boom)
    monkeypatch.setattr(device, "_probe_free_mib", _boom)
    assert resolve_backend(explicit="mlx", mlx_available=True)["backend"] == "mlx"


def test_explicit_mlx_unavailable_raises() -> None:
    with pytest.raises(RuntimeError, match="MLX is not available"):
        resolve_backend(explicit="mlx", mlx_available=False)


@pytest.mark.parametrize(
    ("cuda", "free", "mlx", "expected"),
    [
        (True, 20000, True, "cuda"),  # CUDA with headroom always wins
        (True, 100, True, "mlx"),  # low VRAM → MLX before CPU
        (True, 100, False, "cpu"),
        (False, None, True, "mlx"),
        (False, None, False, "cpu"),
    ],
)
def test_auto_prefers_cuda_then_mlx_then_cpu(cuda: bool, free: int | None, mlx: bool, expected: str) -> None:
    res = resolve_backend(explicit="auto", cuda_available=cuda, free_mib=free, mlx_available=mlx)
    assert res["backend"] == expected


def test_explicit_cpu_never_probes_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom() -> bool:
        raise AssertionError("cpu must not probe MLX")

    monkeypatch.setattr(device, "_probe_mlx_available", _boom)
    assert resolve_backend(explicit="cpu")["backend"] == "cpu"


def test_probe_mlx_false_off_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # drop the conftest stub; exercise the real probe
    monkeypatch.setattr(device.sys, "platform", "linux")
    assert device._probe_mlx_available() is False


def test_config_accepts_mlx_backend(tmp_path: Path) -> None:
    cfg = load_config(None, {"backend": "MLX"})
    assert cfg.backend == "mlx"


def test_mlx_eval_uses_gpu_fit_flags() -> None:
    assert _llama_backend_args("mlx") == ["--fit", "on"]


def test_release_mlx_memory_noop_without_mlx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    log = tmp_path / "m.log"
    assert device.release_mlx_memory(log_path=log) == 0
    assert device.mlx_peak_memory_mib() is None
    assert "mlx not imported" in log.read_text(encoding="utf-8")


def test_stage_modules_stay_import_clean() -> None:
    code = (
        "import sys, personaforge.cli, personaforge.stages\n"
        "import personaforge.stages.mlx_backend, personaforge.stages.train, personaforge.stages.merge\n"
        "import personaforge.stages.synth\n"
        "heavy = [m for m in ('mlx', 'mlx_lm', 'torch', 'transformers', 'peft') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------- step planning


def test_plan_max_steps_counts_optimizer_steps() -> None:
    # smoke config: max_steps=5, grad_accum=8 → 40 micro-batches, 5 optimizer updates
    assert plan_mlx_iters(n_rows=30, batch_size=2, grad_accum=8, epochs=3, max_steps=5) == (40, 5)


def test_plan_epochs_when_no_max_steps() -> None:
    # 100 rows / bs 2 = 50 micro per epoch * 3 = 150 → ceil(150/8)=19 updates → 152 micro
    assert plan_mlx_iters(n_rows=100, batch_size=2, grad_accum=8, epochs=3, max_steps=-1) == (152, 19)


def test_plan_rejects_empty() -> None:
    with pytest.raises(ValueError):
        plan_mlx_iters(n_rows=0, batch_size=2, grad_accum=1, epochs=1, max_steps=-1)


@pytest.mark.parametrize(("steps", "expected"), [(1, 0), (5, 1), (19, 1), (100, 5), (0, 0)])
def test_warmup_steps(steps: int, expected: int) -> None:
    assert warmup_steps_for(steps) == expected


# ---------------------------------------------------------------- LoRA config parity


def test_lora_parameters_match_peft_scaling_and_modules() -> None:
    params = lora_parameters(rank=16, alpha=32, dropout=0.05)
    assert params["scale"] == 2.0
    assert params["rank"] == 16
    assert [k.split(".")[-1] for k in LORA_KEYS] == list(LORA_TARGET_MODULES)


# ---------------------------------------------------------------- response masking


def _char_encode(text: str) -> list[int]:
    return [ord(c) for c in text]


SAMPLE = (
    "<|im_start|>system\nYou are Holmes.<|im_end|>\n"
    "<|im_start|>user\nWhat of the boots?<|im_end|>\n"
    "<|im_start|>assistant\nRed clay.<|im_end|>\n"
)


def test_response_offset_points_at_assistant_content() -> None:
    off = response_offset(SAMPLE, _char_encode)
    assert SAMPLE[off:].startswith("Red clay.")


def test_response_offset_without_marker_is_zero() -> None:
    assert response_offset("plain text", _char_encode) == 0


def test_response_masked_dataset_shapes() -> None:
    ds = ResponseMaskedDataset([SAMPLE, "", "no marker"], _char_encode)
    assert len(ds) == 2  # empty text dropped
    tokens, offset = ds[0]
    assert len(tokens) == len(SAMPLE)
    assert 0 < offset < len(tokens)
    assert ds[1][1] == 0


# ---------------------------------------------------------------- adapter format detection


def test_is_mlx_adapter(tmp_path: Path) -> None:
    mlx_dir = tmp_path / "mlx"
    mlx_dir.mkdir()
    (mlx_dir / "adapters.safetensors").write_bytes(b"x")
    (mlx_dir / "adapter_config.json").write_text(json.dumps({"lora_parameters": {"rank": 8}}))
    assert is_mlx_adapter(mlx_dir)

    peft_dir = tmp_path / "peft"
    peft_dir.mkdir()
    (peft_dir / "adapter_model.safetensors").write_bytes(b"x")
    (peft_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}))
    assert not is_mlx_adapter(peft_dir)
    assert not is_mlx_adapter(tmp_path / "missing")


def test_peak_rss_mib_units(monkeypatch: pytest.MonkeyPatch) -> None:
    import resource

    class _Usage:
        ru_maxrss = 2 * 1024 * 1024  # 2 GiB on macOS (bytes) / 2 TiB-ish on Linux (KiB)

    monkeypatch.setattr(resource, "getrusage", lambda _who: _Usage())
    monkeypatch.setattr(device.sys, "platform", "darwin")
    assert device.peak_rss_mib() == 2.0
    monkeypatch.setattr(device.sys, "platform", "linux")
    assert device.peak_rss_mib() == 2048.0
