"""Direct unit tests for the Typer CLI entry point."""

from __future__ import annotations

from pathlib import Path

import pytest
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
