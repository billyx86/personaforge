"""CPU-only unit tests for VRAM hygiene between stages and merged-tokenizer regex pinning."""

from __future__ import annotations

import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from personaforge.config import load_config
from personaforge.device import release_cuda_memory
from personaforge.io import atomic_write_jsonl, atomic_write_text
from personaforge.manifest import init_manifest
from personaforge.stages import eval as eval_stage
from personaforge.stages import merge as merge_stage
from personaforge.stages import synth as synth_stage
from personaforge.stages import train as train_stage
from personaforge.stages.stub import StageContext

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# FIX 1: release_cuda_memory unit tests
# ---------------------------------------------------------------------------


def test_release_cuda_memory_when_torch_not_imported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    log_file = tmp_path / "vram.log"

    released = release_cuda_memory(log_path=log_file)

    assert released == 0
    assert "torch" not in sys.modules
    assert "released 0 MiB" in log_file.read_text(encoding="utf-8")


def test_release_cuda_memory_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: (_ for _ in ()).throw(AssertionError("should not call empty_cache")),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    log_file = tmp_path / "vram.log"

    released = release_cuda_memory(log_path=log_file)

    assert released == 0
    assert "released 0 MiB" in log_file.read_text(encoding="utf-8")


def test_release_cuda_memory_skips_when_cuda_not_initialized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: False,
        memory_reserved=lambda: (_ for _ in ()).throw(AssertionError("must not init CUDA")),
        empty_cache=lambda: (_ for _ in ()).throw(AssertionError("must not init CUDA")),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    log_file = tmp_path / "vram.log"

    released = release_cuda_memory(log_path=log_file)

    assert released == 0
    assert "released 0 MiB" in log_file.read_text(encoding="utf-8")


def test_release_cuda_memory_measures_and_logs_freed_mib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mib = 1024 * 1024
    state = {"reserved": 2048 * mib, "ops": []}

    def _sync() -> None:
        state["ops"].append("synchronize")

    def _empty_cache() -> None:
        state["ops"].append("empty_cache")
        state["reserved"] = 512 * mib

    def _ipc_collect() -> None:
        state["ops"].append("ipc_collect")

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        memory_reserved=lambda: state["reserved"],
        synchronize=_sync,
        empty_cache=_empty_cache,
        ipc_collect=_ipc_collect,
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    log_file = tmp_path / "vram.log"

    released = release_cuda_memory(log_path=log_file)

    assert released == 1536
    assert state["ops"] == ["synchronize", "empty_cache", "ipc_collect"]
    log_text = log_file.read_text(encoding="utf-8")
    assert "released 1536 MiB" in log_text
    assert "2048 -> 512 MiB" in log_text


def test_release_cuda_memory_handles_cuda_errors_and_unmeasurable_gracefully(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _boom() -> Any:
        raise RuntimeError("driver hiccup")

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        memory_reserved=_boom,
        synchronize=_boom,
        empty_cache=_boom,
        ipc_collect=_boom,
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    log_file = tmp_path / "vram.log"

    released = release_cuda_memory(log_path=log_file)

    assert released == 0
    assert "released 0 MiB" in log_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# FIX 1: Stage-end & eval-start release hooks
# ---------------------------------------------------------------------------


def test_synth_calls_release_cuda_memory_on_success_and_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    release_calls: list[Path | None] = []
    monkeypatch.setattr(
        synth_stage,
        "release_cuda_memory",
        lambda log_path=None: release_calls.append(log_path) or 0,
    )

    cfg = load_config(
        REPO_ROOT / "configs" / "smoke_qwen3_0.6b.yaml",
        cli_overrides={"name": "synth-vram-test"},
    )
    run_dir = tmp_path / "synth-ok"
    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "synth.log",
    )

    counter = 0

    def _good_gen(_line: str, k: int, _temp: float) -> str:
        nonlocal counter
        counter += 1
        return json.dumps(
            {
                "prompts": [
                    f"What did you notice during morning walk number {counter}?",
                    f"Could you clarify the curious detail from inquiry {counter}?",
                ][:k]
            }
        )

    synth_stage.run_synth(
        ctx,
        generator_fn=_good_gen,
        replay_loader=lambda n: [
            {"user": f"Explain sorting step {i}.", "assistant": f"Compare neighbors in pass {i}."}
            for i in range(n)
        ],
    )
    assert len(release_calls) == 1
    assert release_calls[0] == ctx.log_path

    # Failure path: 0 accepted pairs -> RuntimeError, release still runs in finally.
    fail_dir = tmp_path / "synth-fail"
    fail_ctx = StageContext(
        config=cfg,
        run_dir=fail_dir,
        manifest=init_manifest(cfg.name),
        log_path=fail_dir / "logs" / "synth.log",
    )
    with pytest.raises(RuntimeError, match="0 accepted training pairs"):
        synth_stage.run_synth(fail_ctx, generator_fn=lambda _l, _k, _t: "unparseable")
    assert len(release_calls) == 2
    assert release_calls[1] == fail_ctx.log_path


def test_train_calls_release_cuda_memory_on_success_and_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    release_calls: list[Path | None] = []
    monkeypatch.setattr(
        train_stage,
        "release_cuda_memory",
        lambda log_path=None: release_calls.append(log_path) or 0,
    )
    monkeypatch.setattr(
        train_stage,
        "resolve_backend",
        lambda **_kw: {"backend": "cpu", "free_mib": None, "reason": "test cpu"},
    )

    # Stub ML libraries via sys.modules so run_train exercises full CPU flow without loading weights.
    class _FakeTok:
        pad_token = "<pad>"
        eos_token = "<eos>"

        def save_pretrained(self, out_dir: str) -> None:
            Path(out_dir, "tokenizer.json").write_text("{}", encoding="utf-8")

    class _FakeModel:
        config = types.SimpleNamespace(use_cache=True)

        def save_pretrained(self, out_dir: str) -> None:
            Path(out_dir, "adapter_config.json").write_text("{}", encoding="utf-8")

    class _FakeSFTTrainer:
        should_fail = False

        def __init__(self, **_kwargs: Any) -> None:
            self.state = types.SimpleNamespace(
                log_history=[{"epoch": 1.0, "step": 1, "loss": 1.25, "eval_loss": 1.30}],
                global_step=1,
                epoch=1.0,
            )

        def train(self) -> Any:
            if self.should_fail:
                raise RuntimeError("boom during train")
            return types.SimpleNamespace(training_loss=1.25)

    fake_torch = types.SimpleNamespace(float32="float32")
    fake_peft = types.SimpleNamespace(
        LoraConfig=lambda **kw: kw,
        get_peft_model=lambda m, _cfg: m,
    )
    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeTok()),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeModel()),
    )
    fake_trl = types.SimpleNamespace(
        SFTConfig=lambda **kw: kw,
        SFTTrainer=_FakeSFTTrainer,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setattr(
        train_stage,
        "_load_sft_jsonl",
        lambda _p: [{"text": "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>"}],
    )

    cfg = load_config(cli_overrides={"name": "train-vram-test", "backend": "cpu"})
    run_dir = tmp_path / "train-ok"
    atomic_write_jsonl(run_dir / "data" / "train_sft.jsonl", [{"text": "sample"}])
    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "train.log",
        backend="cpu",
    )

    res = train_stage.run_train(ctx)
    assert res.telemetry["global_step"] == 1
    assert len(release_calls) == 1
    assert release_calls[0] == ctx.log_path

    # Failure path: SFTTrainer.train raises -> release_cuda_memory still runs.
    _FakeSFTTrainer.should_fail = True
    fail_dir = tmp_path / "train-fail"
    atomic_write_jsonl(fail_dir / "data" / "train_sft.jsonl", [{"text": "sample"}])
    fail_ctx = StageContext(
        config=cfg,
        run_dir=fail_dir,
        manifest=init_manifest(cfg.name),
        log_path=fail_dir / "logs" / "train.log",
        backend="cpu",
    )
    with pytest.raises(RuntimeError, match="boom during train"):
        train_stage.run_train(fail_ctx)
    assert len(release_calls) == 2
    assert release_calls[1] == fail_ctx.log_path


def test_merge_calls_release_cuda_memory_and_pins_tokenizer_regex(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    release_calls: list[Path | None] = []
    monkeypatch.setattr(
        merge_stage,
        "release_cuda_memory",
        lambda log_path=None: release_calls.append(log_path) or 0,
    )
    monkeypatch.setattr(
        merge_stage,
        "resolve_backend",
        lambda **_kw: {"backend": "cpu", "free_mib": None, "reason": "test cpu"},
    )

    tok_calls: list[tuple[str, dict[str, Any]]] = []
    raise_type_error_on_flag = {"enabled": False}
    fail_merge = {"enabled": False}

    class _FakeTok:
        eos_token_id = 151645
        unk_token_id = None

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<|im_start|>": 151644, "<|im_end|>": 151645}[tok]

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
            parts.append("<|im_start|>assistant\n")
            return "".join(parts)

        def save_pretrained(self, out_dir: str) -> None:
            Path(out_dir, "tokenizer.json").write_text("{}", encoding="utf-8")
            Path(out_dir, "tokenizer_config.json").write_text("{}", encoding="utf-8")

    class _FakeMergedModel:
        def to(self, _dtype: Any) -> "_FakeMergedModel":
            return self

        def save_pretrained(self, out_dir: str, safe_serialization: bool = True) -> None:
            Path(out_dir, "config.json").write_text("{}", encoding="utf-8")

    class _FakePeftModel:
        @classmethod
        def from_pretrained(cls, _base: Any, _adapter: str) -> "_FakePeftModel":
            return cls()

        def merge_and_unload(self) -> _FakeMergedModel:
            if fail_merge["enabled"]:
                raise RuntimeError("boom during merge")
            return _FakeMergedModel()

    def _from_pretrained(path: str, **kwargs: Any) -> _FakeTok:
        tok_calls.append((path, dict(kwargs)))
        if raise_type_error_on_flag["enabled"] and "fix_mistral_regex" in kwargs:
            raise TypeError("unexpected keyword argument 'fix_mistral_regex'")
        return _FakeTok()

    fake_torch = types.SimpleNamespace(float32="float32", float16="float16")
    fake_peft = types.SimpleNamespace(PeftModel=_FakePeftModel)
    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=_from_pretrained),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: object()),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    cfg = load_config(cli_overrides={"name": "merge-vram-test", "backend": "cpu"})

    # 1. Success path with fix_mistral_regex=True accepted
    run_dir = tmp_path / "merge-ok"
    (run_dir / "adapter").mkdir(parents=True)
    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "merge.log",
        backend="cpu",
    )
    with caplog.at_level(logging.DEBUG, logger=merge_stage.__name__):
        merge_stage.run_merge(ctx)

    assert len(release_calls) == 1
    assert release_calls[0] == ctx.log_path
    merged_reload_calls = [kw for path, kw in tok_calls if path.endswith("merged.tmp")]
    assert merged_reload_calls == [{"fix_mistral_regex": True}]
    assert any("fix_mistral_regex=True" in rec.message for rec in caplog.records)

    # 2. Success path with TypeError fallback on older transformers
    tok_calls.clear()
    caplog.clear()
    raise_type_error_on_flag["enabled"] = True
    run_dir2 = tmp_path / "merge-fallback"
    (run_dir2 / "adapter").mkdir(parents=True)
    ctx2 = StageContext(
        config=cfg,
        run_dir=run_dir2,
        manifest=init_manifest(cfg.name),
        log_path=run_dir2 / "logs" / "merge.log",
        backend="cpu",
    )
    with caplog.at_level(logging.DEBUG, logger=merge_stage.__name__):
        merge_stage.run_merge(ctx2)

    assert len(release_calls) == 2
    merged_reload_calls2 = [kw for path, kw in tok_calls if path.endswith("merged.tmp")]
    assert merged_reload_calls2 == [{"fix_mistral_regex": True}, {}]
    assert any("TypeError fallback" in rec.message for rec in caplog.records)

    # 3. Failure path: merge_and_unload raises -> release_cuda_memory still called.
    fail_merge["enabled"] = True
    fail_dir = tmp_path / "merge-fail"
    (fail_dir / "adapter").mkdir(parents=True)
    fail_ctx = StageContext(
        config=cfg,
        run_dir=fail_dir,
        manifest=init_manifest(cfg.name),
        log_path=fail_dir / "logs" / "merge.log",
        backend="cpu",
    )
    with pytest.raises(RuntimeError, match="boom during merge"):
        merge_stage.run_merge(fail_ctx)
    assert len(release_calls) == 3
    assert release_calls[2] == fail_ctx.log_path


def test_eval_calls_defensive_release_before_subprocesses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []

    def _fake_release(log_path: Any = None) -> int:
        events.append("release_cuda_memory")
        return 0

    def _fake_resolve(**_kw: Any) -> dict[str, Any]:
        events.append("resolve_backend")
        return {"backend": "cpu", "free_mib": None, "reason": "test cpu"}

    monkeypatch.setattr(eval_stage, "release_cuda_memory", _fake_release)
    monkeypatch.setattr(eval_stage, "resolve_backend", _fake_resolve)

    cfg = load_config(
        cli_overrides={
            "name": "eval-vram-test",
            "quants": ["f16"],
            "eval": {"smoke_subset": True},
        }
    )
    run_dir = tmp_path / "eval-run"
    gguf_dir = run_dir / "gguf"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "eval-vram-test-f16.gguf").write_bytes(b"F16" * 64)
    eval_rows = [
        {
            "text": "<|im_start|>user\nQuestion?<|im_end|>\n<|im_start|>assistant\nAnswer.<|im_end|>\n",
            "messages": [
                {"role": "system", "content": cfg.system_prompt},
                {"role": "user", "content": "Question?"},
                {"role": "assistant", "content": "Answer."},
            ],
            "source": "holdout",
            "line_id": 0,
        }
    ]
    atomic_write_jsonl(run_dir / "data" / "eval_sft.jsonl", eval_rows)
    atomic_write_text(run_dir / "eval" / "holdout_eval.txt", "word " * 300)

    def _kld_runner(**_kw: Any) -> dict[str, Any]:
        events.append("kld_runner")
        return {
            "oracle_quant": "f16",
            "holdout_eval_path": "eval/holdout_eval.txt",
            "kld_ctx_size": 128,
            "estimated_tokens": 300,
            "per_quant": {
                "f16": {
                    "mean_kld": 0.0,
                    "mean_kld_se": 0.0,
                    "median_kld": 0.0,
                    "max_kld": 0.0,
                    "ppl": 10.0,
                    "ppl_se": 0.1,
                }
            },
        }

    class _MockSrv:
        def __enter__(self) -> "_MockSrv":
            events.append("server_enter")
            return self

        def complete(self, _prompt: str, *, max_tokens: int = 256, grammar: str | None = None) -> str:
            return "4" if grammar is not None else "Elementary, my dear Watson."

        def __exit__(self, *_a: Any) -> None:
            events.append("server_exit")

    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "eval.log",
    )
    eval_stage.run_eval(
        ctx,
        kld_runner=_kld_runner,
        server_factory=lambda _q, _p: _MockSrv(),
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        tokenizer=object(),
    )

    assert events[0] == "release_cuda_memory"
    assert events.index("release_cuda_memory") < events.index("resolve_backend")
    assert events.index("release_cuda_memory") < events.index("kld_runner")
    assert events.index("release_cuda_memory") < events.index("server_enter")


# ---------------------------------------------------------------------------
# FIX 2: _load_merged_tokenizer fix_mistral_regex=True + TypeError fallback
# ---------------------------------------------------------------------------


def test_load_merged_tokenizer_passes_fix_mistral_regex_true(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    log_file = tmp_path / "eval.log"

    calls: list[tuple[str, dict[str, Any]]] = []
    sentinel_tok = object()

    def _from_pretrained(path: str, **kwargs: Any) -> Any:
        calls.append((path, dict(kwargs)))
        return sentinel_tok

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=_from_pretrained)
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    with caplog.at_level(logging.DEBUG, logger=eval_stage.__name__):
        tok = eval_stage._load_merged_tokenizer(merged_dir, log_path=log_file)

    assert tok is sentinel_tok
    assert calls == [(str(merged_dir), {"fix_mistral_regex": True})]
    assert any(
        rec.levelno == logging.DEBUG and "fix_mistral_regex=True" in rec.message
        for rec in caplog.records
    )
    assert "fix_mistral_regex=True" in log_file.read_text(encoding="utf-8")


def test_load_merged_tokenizer_falls_back_on_type_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    log_file = tmp_path / "eval.log"

    calls: list[tuple[str, dict[str, Any]]] = []
    sentinel_tok = object()

    def _from_pretrained(path: str, **kwargs: Any) -> Any:
        calls.append((path, dict(kwargs)))
        if "fix_mistral_regex" in kwargs:
            raise TypeError("got an unexpected keyword argument 'fix_mistral_regex'")
        return sentinel_tok

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=_from_pretrained)
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    with caplog.at_level(logging.DEBUG, logger=eval_stage.__name__):
        tok = eval_stage._load_merged_tokenizer(merged_dir, log_path=log_file)

    assert tok is sentinel_tok
    assert calls == [
        (str(merged_dir), {"fix_mistral_regex": True}),
        (str(merged_dir), {}),
    ]
    assert any(
        rec.levelno == logging.DEBUG and "TypeError fallback" in rec.message
        for rec in caplog.records
    )
    assert "fix_mistral_regex=False" in log_file.read_text(encoding="utf-8")
