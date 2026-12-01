"""Tests for manifest status machine, resumable stager, hash invalidation, and CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from personaforge.cli import app
from personaforge.config import load_config
from personaforge.io import atomic_write_text
from personaforge.manifest import (
    STAGE_ORDER,
    OutputArtifact,
    StageStatus,
    init_manifest,
    load_manifest,
    manifest_path,
    save_manifest,
)
from personaforge.stager import Stager
from personaforge.stages import StageContext, StageResult, is_stub
from personaforge.stages import get as get_stage

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_manifest_status_machine_persists_atomically(tmp_path: Path) -> None:
    m = init_manifest("demo-run")
    assert tuple(m.stages.keys()) == STAGE_ORDER
    assert all(rec.status == StageStatus.PENDING for rec in m.stages.values())

    m.mark_running("validate", "abc123")
    assert m.stages["validate"].status == StageStatus.RUNNING
    assert m.stages["validate"].input_hash == "abc123"

    out_file = tmp_path / "config.resolved.yaml"
    atomic_write_text(out_file, "name: demo-run\n")
    art = OutputArtifact.from_path(out_file, base_dir=tmp_path)

    m.mark_done("validate", outputs=[art], telemetry={"modality": "text"})
    m.mark_running("synth", "def456")
    m.mark_failed("synth", "Stage 'synth' is not implemented yet.")

    mpath = manifest_path(tmp_path)
    save_manifest(m, mpath)
    reloaded = load_manifest(mpath)

    assert reloaded.stages["validate"].status == StageStatus.DONE
    assert reloaded.stages["validate"].outputs[0].sha256 == art.sha256
    assert reloaded.stages["synth"].status == StageStatus.FAILED
    assert "not implemented" in (reloaded.stages["synth"].error or "")


def test_stages_registry_has_all_seven_real_stages() -> None:
    for stage in STAGE_ORDER:
        assert not is_stub(stage)
        assert callable(get_stage(stage))

    with pytest.raises(KeyError):
        get_stage("bogus")


def test_stager_dry_run_writes_manifest_without_fake_done(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "sherlock_qwen3_8b.yaml")
    stager = Stager(cfg, runs_dir=tmp_path)
    report = stager.run(dry_run=True)

    assert report.ok
    assert report.dry_run
    assert len(report.decisions) == len(STAGE_ORDER)
    assert report.manifest_path.is_file()

    manifest = load_manifest(report.manifest_path)
    assert all(manifest.stages[s].status == StageStatus.PENDING for s in STAGE_ORDER)


def test_stager_validate_succeeds_and_missing_upstream_or_stub_fails_honestly(tmp_path: Path) -> None:
    from personaforge.stages import make_stub

    # Local dense Qwen3 config so test is fast & offline-deterministic.
    local_model = tmp_path / "local_qwen3"
    local_model.mkdir()
    (local_model / "config.json").write_text(
        '{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}',
        encoding="utf-8",
    )
    cfg = load_config(
        REPO_ROOT / "configs" / "sherlock_qwen3_8b.yaml",
        cli_overrides={"model_id": str(local_model)},
    )
    stager = Stager(cfg, runs_dir=tmp_path)

    # Validate succeeds and writes config.resolved.yaml + data/validated.json.
    val_report = stager.run(from_stage="validate", to_stage="validate")
    assert val_report.ok
    assert (val_report.run_dir / "config.resolved.yaml").is_file()
    assert (val_report.run_dir / "data" / "validated.json").is_file()

    # Running eval->card without prior export stops honestly with FileNotFoundError.
    eval_report = stager.run(from_stage="eval", to_stage="card")
    assert not eval_report.ok
    assert eval_report.failed_stage == "eval"
    assert "gguf" in (eval_report.error or "").lower()

    manifest = load_manifest(eval_report.manifest_path)
    assert manifest.stages["validate"].status == StageStatus.DONE
    assert manifest.stages["eval"].status == StageStatus.FAILED
    assert manifest.stages["card"].status == StageStatus.PENDING

    # StubStage contract remains honest if registered explicitly.
    stub_stager = Stager(
        cfg,
        runs_dir=tmp_path / "stub_check",
        stage_registry={s: make_stub(s) for s in STAGE_ORDER},
    )
    stub_report = stub_stager.run(from_stage="eval", to_stage="card")
    assert not stub_report.ok
    assert stub_report.failed_stage == "eval"
    assert "not implemented" in (stub_report.error or "").lower()


def test_stager_resume_hash_invalidation_force_and_bounds(tmp_path: Path) -> None:
    """Exercise real resume/invalidation semantics using lightweight file-writing stages."""
    calls: list[str] = []

    def make_writer_stage(stage_name: str):
        def _run(ctx: StageContext) -> StageResult:
            calls.append(stage_name)
            out = ctx.run_dir / f"{stage_name}.txt"
            atomic_write_text(
                out,
                f"stage={stage_name} seed={ctx.config.seed} lr={ctx.config.train.lr}\n",
            )
            return StageResult(
                outputs=[OutputArtifact.from_path(out, base_dir=ctx.run_dir)],
                telemetry={"calls": len(calls)},
            )

        return _run

    registry = {stage: make_writer_stage(stage) for stage in STAGE_ORDER}
    cfg = load_config(cli_overrides={"name": "resume-test"})

    # 1. Run validate -> train
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)
    rep1 = stager.run(from_stage="validate", to_stage="train")
    assert rep1.ok
    assert calls == ["validate", "synth", "train"]

    # 2. Re-run same range: all 3 stages skip because input_hash + outputs match
    calls.clear()
    rep2 = stager.run(from_stage="validate", to_stage="train")
    assert rep2.ok
    assert calls == []
    assert all(d.action == "skipped" for d in rep2.decisions)

    # 3. Delete synth output: synth re-runs (train stays skipped if output bytes identical)
    (rep1.run_dir / "synth.txt").unlink()
    calls.clear()
    rep3 = stager.run(from_stage="validate", to_stage="train")
    assert rep3.ok
    assert calls == ["synth"]

    # 4. Change train.lr: only train's config slice changes -> train re-runs, validate/synth skip
    cfg_lr = load_config(cli_overrides={"name": "resume-test", "train": {"lr": 1.0e-4}})
    stager_lr = Stager(cfg_lr, runs_dir=tmp_path, stage_registry=registry)
    calls.clear()
    rep4 = stager_lr.run(from_stage="validate", to_stage="train")
    assert rep4.ok
    assert calls == ["train"]

    # 5. --force re-runs even when cached
    calls.clear()
    rep5 = stager_lr.run(from_stage="validate", to_stage="synth", force=True)
    assert rep5.ok
    assert calls == ["validate", "synth"]


def test_cli_end_to_end_validate_dry_run_status_and_stub_exit(tmp_path: Path) -> None:
    runner = CliRunner()
    cfg_path = str(REPO_ROOT / "configs" / "sherlock_qwen3_8b.yaml")

    res_val = runner.invoke(app, ["validate", "--config", cfg_path])
    assert res_val.exit_code == 0, res_val.output
    assert "Config OK" in res_val.output

    res_dry = runner.invoke(
        app,
        ["run", "--config", cfg_path, "--dry-run", "--runs-dir", str(tmp_path)],
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert "DRY-RUN" in res_dry.output
    run_dir = tmp_path / "sherlock-qwen3-8b"
    assert (run_dir / "manifest.json").is_file()

    res_status = runner.invoke(app, ["status", str(run_dir)])
    assert res_status.exit_code == 0, res_status.output
    assert "sherlock-qwen3-8b" in res_status.output
    assert "pending" in res_status.output

    res_eval_fail = runner.invoke(
        app,
        [
            "run",
            "--config",
            cfg_path,
            "--from",
            "eval",
            "--to",
            "eval",
            "--runs-dir",
            str(tmp_path),
        ],
    )
    assert res_eval_fail.exit_code != 0
    assert "gguf" in res_eval_fail.output.lower()

    res_resume_dry = runner.invoke(
        app,
        ["run", "--config", cfg_path, "--resume", "--dry-run", "--runs-dir", str(tmp_path)],
    )
    assert res_resume_dry.exit_code == 0, res_resume_dry.output
