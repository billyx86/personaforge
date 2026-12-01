"""Typer CLI entry point for personaforge (import-clean, no ML stack imports)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from personaforge import __version__
from personaforge.config import check_model_arch, load_config
from personaforge.manifest import STAGE_ORDER, load_manifest, manifest_path
from personaforge.stager import Stager

_DEFAULT_RUNS_DIR = Path("runs")

app = typer.Typer(
    name="personaforge",
    help="Local-LLM personality pipeline for dense Qwen3 models.",
    no_args_is_help=True,
    add_completion=False,
)


def _build_cli_overrides(
    *,
    gpu: int | None = None,
    backend: str | None = None,
    name: str | None = None,
    quants: str | None = None,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if gpu is not None:
        overrides["gpu_id"] = gpu
    if backend is not None:
        overrides["backend"] = backend
    if name is not None:
        overrides["name"] = name
    if quants is not None:
        parsed = [item.strip() for item in quants.split(",") if item.strip()]
        overrides["quants"] = parsed
    return overrides


@app.command("run")
def run_cmd(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to run YAML config.",
        ),
    ],
    gpu: int | None = typer.Option(
        None,
        "--gpu",
        help="Override gpu_id from config.",
    ),
    backend: str | None = typer.Option(
        None,
        "--backend",
        help="Execution backend: auto, cuda, mlx, or cpu (default: auto).",
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        help="Override run name from config.",
    ),
    quants: str | None = typer.Option(
        None,
        "--quants",
        help="Comma-separated quantization targets (e.g. f16,Q4_K_M).",
    ),
    from_stage: str | None = typer.Option(
        None,
        "--from",
        help=f"Start stage ({', '.join(STAGE_ORDER)}).",
    ),
    to_stage: str | None = typer.Option(
        None,
        "--to",
        help=f"End stage ({', '.join(STAGE_ORDER)}).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-run stages even if input_hash and outputs are up to date.",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Resume from manifest.json, skipping up-to-date stages (default unless --force).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print stage plan and write/preserve manifest.json without executing stages.",
    ),
    runs_dir: Annotated[
        Path,
        typer.Option(
            "--runs-dir",
            help="Base output directory for runs (default: runs).",
        ),
    ] = _DEFAULT_RUNS_DIR,
) -> None:
    """Run (or dry-run) pipeline stages in order."""
    if force and resume:
        typer.echo("Flag conflict: --force and --resume cannot be combined.", err=True)
        raise typer.Exit(code=1)

    overrides = _build_cli_overrides(gpu=gpu, backend=backend, name=name, quants=quants)
    try:
        cfg = load_config(config, cli_overrides=overrides)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    stager = Stager(cfg, runs_dir=runs_dir)
    try:
        report = stager.run(
            from_stage=from_stage,
            to_stage=to_stage,
            force=force,
            dry_run=dry_run,
        )
    except ValueError as exc:
        typer.echo(f"Stage selection error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    mode_label = "DRY-RUN" if report.dry_run else "RUN"
    typer.echo(
        f"personaforge {__version__} [{mode_label}] run={cfg.name} "
        f"model={cfg.model_id} modality={cfg.modality}"
    )
    for dec in report.decisions:
        typer.echo(
            f"  - {dec.stage:<10} {dec.action:<14} hash={dec.input_hash[:12]}  {dec.reason}"
        )
    typer.echo(f"Manifest: {report.manifest_path}")

    if not report.ok:
        typer.echo(f"Pipeline stopped at stage '{report.failed_stage}': {report.error}", err=True)
        raise typer.Exit(code=1)


@app.command("validate")
def validate_cmd(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to run YAML config.",
        ),
    ],
    gpu: int | None = typer.Option(
        None,
        "--gpu",
        help="Override gpu_id from config.",
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        help="Override run name from config.",
    ),
) -> None:
    """Validate config schema, modality seam, and model architecture capability."""
    overrides = _build_cli_overrides(gpu=gpu, name=name)
    try:
        cfg = load_config(config, cli_overrides=overrides)
        arch_info = check_model_arch(cfg.model_id, modality=cfg.modality, fetch_remote=True)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        typer.echo(f"Validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Config OK: name={cfg.name} model={cfg.model_id} modality={cfg.modality}")
    arch_label = arch_info.get("arch") or arch_info.get("expected_arch")
    rev = arch_info.get("hf_revision")
    rev_suffix = f" rev={rev[:12]}" if rev else ""
    typer.echo(
        f"Arch check: {arch_info['status']} ({arch_label}, model_type={arch_info.get('model_type')}){rev_suffix}"
    )
    if arch_info.get("warning"):
        typer.echo(f"Warning: {arch_info['warning']}", err=True)
    typer.echo(f"Quants: {', '.join(cfg.quants)}")
    if not Path(cfg.lines_path).expanduser().is_file():
        typer.echo(f"Note: lines_path does not exist yet: {cfg.lines_path}")
    if not Path(cfg.llama_cpp_dir).expanduser().is_dir():
        typer.echo(f"Note: llama_cpp_dir not found: {cfg.llama_cpp_dir}")


@app.command("status")
def status_cmd(
    run_dir: Annotated[
        Path,
        typer.Argument(
            help="Path to run directory (e.g. runs/sherlock-qwen3-8b) or manifest.json.",
        ),
    ],
) -> None:
    """Display stage statuses recorded in a run's manifest.json."""
    target = run_dir if run_dir.name == "manifest.json" else manifest_path(run_dir)
    if not target.is_file():
        typer.echo(f"Manifest not found: {target}", err=True)
        raise typer.Exit(code=1)

    try:
        manifest = load_manifest(target)
    except (ValueError, ValidationError) as exc:
        typer.echo(f"Invalid manifest {target}: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Run: {manifest.run_name} (personaforge {manifest.personaforge_version}, "
        f"updated {manifest.updated_at})"
    )
    for stage in STAGE_ORDER:
        rec = manifest.stages.get(stage)
        if rec is None:
            typer.echo(f"  - {stage:<10} missing")
            continue
        h_short = rec.input_hash[:12] if rec.input_hash else "-"
        dur = f"{rec.duration_s:.2f}s" if rec.duration_s is not None else "-"
        err_part = f"  error={rec.error}" if rec.error else ""
        typer.echo(
            f"  - {stage:<10} {rec.status.value:<8} hash={h_short:<12} "
            f"dur={dur:<8} outputs={len(rec.outputs)}{err_part}"
        )
