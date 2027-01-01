"""Tests for manifest resume, upstream hash invalidation, failure logging, validate, and export."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from personaforge.config import check_model_arch, load_config
from personaforge.io import atomic_write_text
from personaforge.manifest import (
    STAGE_ORDER,
    OutputArtifact,
    StageStatus,
    init_manifest,
    load_manifest,
)
from personaforge.stager import Stager
from personaforge.stages.export import run_export
from personaforge.stages.stub import StageContext, StageResult
from personaforge.stages.validate import run_validate


def test_upstream_output_change_invalidates_downstream_stages(tmp_path: Path) -> None:
    version = {"validate": 1}
    calls: list[str] = []

    def make_stage(name: str):
        def _run(ctx: StageContext) -> StageResult:
            calls.append(name)
            out = ctx.run_dir / f"{name}.out"
            payload = f"{name}-v{version.get(name, 1)}\n"
            atomic_write_text(out, payload)
            return StageResult(outputs=[OutputArtifact.from_path(out, base_dir=ctx.run_dir)])

        return _run

    registry = {s: make_stage(s) for s in STAGE_ORDER}
    cfg = load_config(cli_overrides={"name": "invalidation-test"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    rep1 = stager.run(from_stage="validate", to_stage="merge")
    assert rep1.ok
    assert calls == ["validate", "synth", "train", "merge"]

    # Force validate to produce new bytes -> synth/train/merge MUST all re-run due to upstream hash change.
    version["validate"] = 2
    calls.clear()
    rep2 = stager.run(from_stage="validate", to_stage="validate", force=True)
    assert rep2.ok
    assert calls == ["validate"]

    calls.clear()
    rep3 = stager.run(from_stage="validate", to_stage="merge")
    assert rep3.ok
    assert calls == ["synth", "train", "merge"]
    assert rep3.decisions[0].action == "skipped"


def test_stage_failure_writes_log_and_aborts_run(tmp_path: Path) -> None:
    def ok_stage(ctx: StageContext) -> StageResult:
        out = ctx.run_dir / "ok.txt"
        atomic_write_text(out, "ok\n")
        return StageResult(outputs=[OutputArtifact.from_path(out, base_dir=ctx.run_dir)])

    def boom_stage(ctx: StageContext) -> StageResult:
        raise RuntimeError("simulated GPU OOM")

    registry = {s: ok_stage for s in STAGE_ORDER}
    registry["train"] = boom_stage

    cfg = load_config(cli_overrides={"name": "fail-log-test"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)
    rep = stager.run(from_stage="validate", to_stage="export")

    assert not rep.ok
    assert rep.failed_stage == "train"
    assert "simulated GPU OOM" in (rep.error or "")

    manifest = load_manifest(rep.manifest_path)
    assert manifest.stages["validate"].status == StageStatus.DONE
    assert manifest.stages["synth"].status == StageStatus.DONE
    assert manifest.stages["train"].status == StageStatus.FAILED
    assert manifest.stages["merge"].status == StageStatus.PENDING
    assert manifest.stages["export"].status == StageStatus.PENDING

    train_log = rep.run_dir / "logs" / "train.log"
    assert train_log.is_file()
    assert "simulated GPU OOM" in train_log.read_text(encoding="utf-8")


def test_validate_stage_writes_validated_json_and_arch_policy(tmp_path: Path) -> None:
    # 1. Dense Qwen3ForCausalLM passes without warning
    qwen_dir = tmp_path / "qwen3_local"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}),
        encoding="utf-8",
    )
    lines_file = tmp_path / "lines.txt"
    lines_file.write_text("Red clay on your boot heel today.\n", encoding="utf-8")

    cfg = load_config(
        cli_overrides={
            "name": "val-local-test",
            "model_id": str(qwen_dir),
            "lines_path": str(lines_file),
        }
    )
    run_dir = tmp_path / "runs" / cfg.name
    res = run_validate(
        StageContext(
            config=cfg,
            run_dir=run_dir,
            manifest=init_manifest(cfg.name),
            log_path=run_dir / "logs" / "validate.log",
        )
    )
    assert {o.path for o in res.outputs} == {"config.resolved.yaml", "data/validated.json"}
    validated = json.loads((run_dir / "data" / "validated.json").read_text(encoding="utf-8"))
    assert validated["arch_check"]["arch"] == "Qwen3ForCausalLM"
    assert validated["arch_check"]["warning"] is None
    assert validated["lines_path_exists"] is True

    # 2. Other dense text-only causal LM warns-but-allows
    llama_dir = tmp_path / "llama_local"
    llama_dir.mkdir()
    (llama_dir / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}),
        encoding="utf-8",
    )
    info = check_model_arch(str(llama_dir), modality="text")
    assert info["arch"] == "LlamaForCausalLM"
    assert info["warning"] is not None

    # 3. MoE architecture rejected
    moe_dir = tmp_path / "moe_local"
    moe_dir.mkdir()
    (moe_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3MoeForCausalLM"], "num_experts": 128}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="MoE"):
        check_model_arch(str(moe_dir), modality="text")


def test_export_stage_atomic_subprocess_no_mmproj_no_imatrix(tmp_path: Path) -> None:
    fake_llama = tmp_path / "fake_llama_cpp"
    (fake_llama / "build" / "bin").mkdir(parents=True)

    # Fake convert_hf_to_gguf.py that asserts no --mmproj and writes outfile
    convert_script = fake_llama / "convert_hf_to_gguf.py"
    convert_script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert '--mmproj' not in args, f'Unexpected --mmproj in {args}'\n"
        "out_idx = args.index('--outfile') + 1\n"
        "Path(args[out_idx]).write_bytes(b'GGUF_F16_FAKE_PAYLOAD')\n"
        "print('converted ok')\n",
        encoding="utf-8",
    )

    # Fake llama-quantize binary that asserts no --imatrix and writes quantized file
    quant_bin = fake_llama / "build" / "bin" / "llama-quantize"
    quant_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert '--imatrix' not in args, f'Unexpected --imatrix in {args}'\n"
        "src, dst, qtype = args[0], args[1], args[2]\n"
        "assert Path(src).is_file()\n"
        "Path(dst).write_bytes(f'GGUF_{qtype}_FAKE'.encode())\n"
        "print(f'quantized {qtype} ok')\n",
        encoding="utf-8",
    )
    quant_bin.chmod(quant_bin.stat().st_mode | stat.S_IXUSR)

    cfg = load_config(
        cli_overrides={
            "name": "export-unit",
            "llama_cpp_dir": str(fake_llama),
            "quants": ["f16", "Q8_0", "Q4_K_M"],
        }
    )
    run_dir = tmp_path / "runs" / cfg.name
    merged_dir = run_dir / "merged"
    merged_dir.mkdir(parents=True)
    (merged_dir / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}', encoding="utf-8")

    res = run_export(
        StageContext(
            config=cfg,
            run_dir=run_dir,
            manifest=init_manifest(cfg.name),
            log_path=run_dir / "logs" / "export.log",
        )
    )
    assert [o.path for o in res.outputs] == [
        "gguf/export-unit-f16.gguf",
        "gguf/export-unit-Q8_0.gguf",
        "gguf/export-unit-Q4_K_M.gguf",
        "gguf/Modelfile",
    ]
    assert list((run_dir / "gguf").glob("*.tmp")) == []
    assert (run_dir / "logs" / "export.log").is_file()
    assert res.telemetry["quants"] == ["f16", "Q8_0", "Q4_K_M"]
