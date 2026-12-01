"""CPU-only unit tests for the MLX backend: resolution, step planning, response masking, adapter detection."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
import types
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
    train_lora_mlx,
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


def test_response_masked_dataset_truncation_and_dropping() -> None:
    prefix_len = response_offset(SAMPLE, _char_encode)
    assert len(SAMPLE) > prefix_len + 5

    # Truncating inside the response keeps the row with truncated tokens and valid offset.
    ds_trunc = ResponseMaskedDataset([SAMPLE], _char_encode, max_seq_length=prefix_len + 5)
    assert len(ds_trunc) == 1
    tokens, offset = ds_trunc[0]
    assert len(tokens) == prefix_len + 5
    assert offset == prefix_len
    assert offset < len(tokens) - 1

    # Minimum viable response: offset == len(tokens) - 2 leaves one unmasked target token.
    ds_min = ResponseMaskedDataset([SAMPLE], _char_encode, max_seq_length=prefix_len + 2)
    assert len(ds_min) == 1
    assert len(ds_min[0][0]) == prefix_len + 2
    assert ds_min[0][1] == prefix_len

    # Boundary and over-budget prompts: offset >= len(tokens) - 1 → dropped.
    assert len(ResponseMaskedDataset([SAMPLE], _char_encode, max_seq_length=prefix_len + 1)) == 0
    assert len(ResponseMaskedDataset([SAMPLE], _char_encode, max_seq_length=prefix_len)) == 0
    assert len(ResponseMaskedDataset([SAMPLE], _char_encode, max_seq_length=prefix_len - 10)) == 0

    # Rows with < 2 tokens or no unmasked target tokens without truncation are dropped.
    ds_short = ResponseMaskedDataset(
        [
            "",
            "x",
            "xy",
            "<|im_start|>assistant\n",
            "<|im_start|>assistant\nA",
            "<|im_start|>assistant\nAB",
        ],
        _char_encode,
    )
    assert len(ds_short) == 2
    assert ds_short[0] == (_char_encode("xy"), 0)
    assert len(ds_short[1][0]) == len("<|im_start|>assistant\nAB")
    assert ds_short[1][1] == len("<|im_start|>assistant\n")

    # Truncating a non-marker row below 2 tokens drops it.
    assert len(ResponseMaskedDataset(["abc"], _char_encode, max_seq_length=1)) == 0


def test_train_lora_mlx_passes_max_seq_length_and_eval_batch_size_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """train_lora_mlx truncates/filters datasets to max_seq_length and evaluates with batch_size=1."""
    captured: dict[str, Any] = {}

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return _char_encode(text)

        def save_pretrained(self, out_dir: str) -> None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)

    class _FakeModel:
        layers = [object(), object()]

        def freeze(self) -> None:
            pass

    def _fake_load(_model_id: str, return_config: bool = False) -> Any:
        assert return_config
        return _FakeModel(), _FakeTokenizer(), {}

    class _FakeTrainingCallback:
        pass

    class _FakeTrainingArgs:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    def _fake_train(*, model: Any, optimizer: Any, train_dataset: Any, args: Any, training_callback: Any) -> None:
        captured["train_dataset"] = train_dataset
        captured["train_args"] = args.kwargs
        training_callback.on_train_loss_report({"iteration": 1, "train_loss": 1.5, "learning_rate": 1e-4})

    def _fake_evaluate(*, model: Any, dataset: Any, batch_size: int, num_batches: int, max_seq_length: int) -> float:
        captured["eval_dataset"] = dataset
        captured["eval_batch_size"] = batch_size
        captured["eval_num_batches"] = num_batches
        captured["eval_max_seq_length"] = max_seq_length
        return 0.75

    # Stub lazy mlx / mlx_lm / numpy imports without polluting sys.modules outside this test.
    mlx_mod = types.ModuleType("mlx")
    mx_mod = types.ModuleType("mlx.core")
    mx_mod.random = types.SimpleNamespace(seed=lambda _s: None)  # type: ignore[attr-defined]
    mx_mod.reset_peak_memory = lambda: None  # type: ignore[attr-defined]
    mx_mod.get_peak_memory = lambda: 0  # type: ignore[attr-defined]
    optim_mod = types.ModuleType("mlx.optimizers")
    optim_mod.cosine_decay = lambda lr, _steps: lr  # type: ignore[attr-defined]
    optim_mod.linear_schedule = lambda _s, lr, _n: lr  # type: ignore[attr-defined]
    optim_mod.join_schedules = lambda _s, _b: 0.0  # type: ignore[attr-defined]
    optim_mod.AdamW = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    mlx_mod.core = mx_mod  # type: ignore[attr-defined]
    mlx_mod.optimizers = optim_mod  # type: ignore[attr-defined]

    np_mod = types.ModuleType("numpy")
    np_mod.random = types.SimpleNamespace(seed=lambda _s: None)  # type: ignore[attr-defined]

    mlx_lm_mod = types.ModuleType("mlx_lm")
    mlx_lm_mod.load = _fake_load  # type: ignore[attr-defined]
    tuner_mod = types.ModuleType("mlx_lm.tuner")
    callbacks_mod = types.ModuleType("mlx_lm.tuner.callbacks")
    callbacks_mod.TrainingCallback = _FakeTrainingCallback  # type: ignore[attr-defined]
    trainer_mod = types.ModuleType("mlx_lm.tuner.trainer")
    trainer_mod.TrainingArgs = _FakeTrainingArgs  # type: ignore[attr-defined]
    trainer_mod.train = _fake_train  # type: ignore[attr-defined]
    trainer_mod.evaluate = _fake_evaluate  # type: ignore[attr-defined]
    tuner_utils_mod = types.ModuleType("mlx_lm.tuner.utils")
    tuner_utils_mod.linear_to_lora_layers = lambda *_a, **_k: None  # type: ignore[attr-defined]
    utils_mod = types.ModuleType("mlx_lm.utils")
    utils_mod.quantize_model = lambda m, cfg, **_k: (m, cfg)  # type: ignore[attr-defined]

    for name, mod in (
        ("mlx", mlx_mod),
        ("mlx.core", mx_mod),
        ("mlx.optimizers", optim_mod),
        ("numpy", np_mod),
        ("mlx_lm", mlx_lm_mod),
        ("mlx_lm.tuner", tuner_mod),
        ("mlx_lm.tuner.callbacks", callbacks_mod),
        ("mlx_lm.tuner.trainer", trainer_mod),
        ("mlx_lm.tuner.utils", tuner_utils_mod),
        ("mlx_lm.utils", utils_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    short_ok = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello there!<|im_end|>\n"
    long_resp = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" + ("x" * 120) + "<|im_end|>\n"
    overlong_prompt = "<|im_start|>user\n" + ("p" * 120) + "<|im_end|>\n<|im_start|>assistant\nOk.<|im_end|>\n"
    max_len = 80

    train_jsonl = tmp_path / "train.jsonl"
    eval_jsonl = tmp_path / "eval.jsonl"
    rows = [short_ok, long_resp, short_ok, overlong_prompt]
    for p in (train_jsonl, eval_jsonl):
        p.write_text("\n".join(json.dumps({"text": r}) for r in rows) + "\n", encoding="utf-8")

    metrics = train_lora_mlx(
        model_id="fake/model",
        train_sft_path=train_jsonl,
        eval_sft_path=eval_jsonl,
        adapter_out_dir=tmp_path / "adapter",
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        lr=1e-4,
        epochs=1,
        max_steps=1,
        batch_size=2,
        grad_accum=1,
        max_seq_length=max_len,
        load_in_4bit=False,
        seed=42,
    )

    assert captured["eval_batch_size"] == 1
    assert captured["eval_num_batches"] == -1
    assert captured["eval_max_seq_length"] == max_len

    for key in ("train_dataset", "eval_dataset"):
        ds = captured[key]
        assert len(ds) == 3  # overlong_prompt dropped
        for tokens, offset in (ds[i] for i in range(len(ds))):
            assert 2 <= len(tokens) <= max_len
            assert offset < len(tokens) - 1
        assert len(ds[1][0]) == max_len  # long_resp truncated to max_seq_length

    assert metrics["train_rows"] == 3
    assert metrics["eval_rows"] == 3
    assert metrics["eval_loss"] == 0.75


def test_mlx_extra_includes_peft_pin() -> None:
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    train_peft = [d for d in extras["train"] if d.startswith("peft==")]
    assert train_peft == ["peft==0.20.0"]
    assert "peft==0.20.0" in extras["mlx"]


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
