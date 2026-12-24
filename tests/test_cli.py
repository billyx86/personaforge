"""Direct unit tests for the Typer CLI entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from personaforge.cli import app
from personaforge.manifest import Manifest, StageRecord, StageStatus, save_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_CONFIG = "configs/smoke_qwen3_0.6b.yaml"


def test_cli_run_dry_run_smoke_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`run --dry-run` on the committed smoke config exits 0 and prints the DRY-RUN plan."""
    monkeypatch.chdir(REPO_ROOT)
    runs_dir = tmp_path / "runs"
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["run", "--config", SMOKE_CONFIG, "--dry-run", "--runs-dir", str(runs_dir)],
    )

    assert result.exit_code == 0, result.output
    assert "DRY-RUN" in result.output
    assert "smoke-qwen3-0.6b" in result.output
    assert (runs_dir / "smoke-qwen3-0.6b" / "manifest.json").is_file()


def test_cli_run_force_and_resume_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Combining `--force` and `--resume` exits 1 with a flag-conflict message."""
    monkeypatch.chdir(REPO_ROOT)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            SMOKE_CONFIG,
            "--force",
            "--resume",
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Flag conflict: --force and --resume cannot be combined." in result.output


def test_cli_run_stops_at_failing_validate_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run` exits 1 and reports the failed stage when `validate` fails on a local model dir."""
    monkeypatch.chdir(REPO_ROOT)
    no_config_dir = tmp_path / "no-config-dir"
    no_config_dir.mkdir()
    lines_file = tmp_path / "lines.txt"
    lines_file.write_text("Elementary, my dear Watson.\n", encoding="utf-8")
    llama_cpp_dir = tmp_path / "llama.cpp"
    llama_cpp_dir.mkdir()

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "local-missing-config-json",
                "model_id": str(no_config_dir),
                "lines_path": str(lines_file),
                "llama_cpp_dir": str(llama_cpp_dir),
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["run", "--config", str(cfg_path), "--runs-dir", str(tmp_path / "runs")],
    )

    assert result.exit_code == 1, result.output
    assert "Pipeline stopped at stage 'validate'" in result.output


@pytest.mark.parametrize(
    "stage_args",
    [
        ["--from", "not-a-stage"],
        ["--to", "not-a-stage"],
        ["--from", "card", "--to", "validate"],
    ],
)
def test_cli_run_invalid_stage_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_args: list[str]
) -> None:
    """`run` rejects invalid `--from`/`--to` stage selections with exit 1."""
    monkeypatch.chdir(REPO_ROOT)
    local_model_dir = tmp_path / "local-model"
    local_model_dir.mkdir()
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "invalid-stage-selection",
                "model_id": str(local_model_dir),
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(cfg_path),
            "--runs-dir",
            str(tmp_path / "runs"),
            *stage_args,
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Stage selection error:" in result.output


def test_cli_status_reads_fixture_manifest(tmp_path: Path) -> None:
    """`status` renders stage states for a valid manifest with done and missing stages."""
    run_dir = tmp_path / "fixture-run"
    run_dir.mkdir()
    manifest = Manifest(
        schema_version=1,
        run_name="fixture-run",
        stages={
            "validate": StageRecord(
                status=StageStatus.DONE,
                input_hash="a" * 64,
                duration_s=0.12,
            ),
            "synth": StageRecord(
                status=StageStatus.DONE,
                input_hash="b" * 64,
                duration_s=1.5,
            ),
        },
    )
    save_manifest(manifest, run_dir / "manifest.json")

    runner = CliRunner()
    result = runner.invoke(app, ["status", str(run_dir)])

    assert result.exit_code == 0, result.output
    assert "fixture-run" in result.output
    assert "done" in result.output
    assert "missing" in result.output


def test_cli_status_missing_run_dir(tmp_path: Path) -> None:
    """`status` against a missing run directory exits 1 with 'Manifest not found'."""
    missing_dir = tmp_path / "does-not-exist"
    runner = CliRunner()

    result = runner.invoke(app, ["status", str(missing_dir)])

    assert result.exit_code == 1, result.output
    assert "Manifest not found" in result.output


def test_cli_validate_happy_path_local_model(tmp_path: Path) -> None:
    """`validate` exercises the real local check_model_arch path and exits 0."""
    model_dir = tmp_path / "local-qwen3"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}),
        encoding="utf-8",
    )
    lines_file = tmp_path / "lines.txt"
    lines_file.write_text("Elementary, my dear Watson.\n", encoding="utf-8")
    llama_cpp_dir = tmp_path / "llama.cpp"
    llama_cpp_dir.mkdir()

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "local-validate-smoke",
                "model_id": str(model_dir),
                "lines_path": str(lines_file),
                "llama_cpp_dir": str(llama_cpp_dir),
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    result = runner.invoke(app, ["validate", "--config", str(cfg_path)])

    assert result.exit_code == 0, result.output
    assert "Config OK" in result.output
    assert "verified_local" in result.output


def test_cli_validate_missing_config_path(tmp_path: Path) -> None:
    """`validate` against a non-existent config path exits 1 with 'Validation failed:'."""
    missing_cfg = tmp_path / "does-not-exist.yaml"
    runner = CliRunner()

    result = runner.invoke(app, ["validate", "--config", str(missing_cfg)])

    assert result.exit_code == 1, result.output
    assert "Validation failed:" in result.output


def test_cli_validate_invalid_modality(tmp_path: Path) -> None:
    """`validate` rejects unsupported modality='video' before any arch check."""
    cfg_path = tmp_path / "bad_modality.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"name": "bad-modality", "modality": "video"}),
        encoding="utf-8",
    )
    runner = CliRunner()

    result = runner.invoke(app, ["validate", "--config", str(cfg_path)])

    assert result.exit_code == 1, result.output
    assert "Validation failed:" in result.output
