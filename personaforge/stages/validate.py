"""Stage 1 (`validate`): config/modality/arch capability seam and frozen config write."""

from __future__ import annotations

from pathlib import Path

from personaforge.config import check_model_arch, save_resolved_config
from personaforge.manifest import OutputArtifact
from personaforge.stages.stub import StageContext, StageResult


def run_validate(ctx: StageContext) -> StageResult:
    """Validate modality/architecture seam and freeze ``config.resolved.yaml``."""
    cfg = ctx.config
    arch_info = check_model_arch(cfg.model_id, modality=cfg.modality)

    lines_exists = Path(cfg.lines_path).expanduser().is_file()
    llama_cpp_exists = Path(cfg.llama_cpp_dir).expanduser().is_dir()

    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = save_resolved_config(cfg, ctx.run_dir / "config.resolved.yaml")
    artifact = OutputArtifact.from_path(resolved_path, base_dir=ctx.run_dir)

    return StageResult(
        outputs=[artifact],
        telemetry={
            "modality": cfg.modality,
            "arch_check": arch_info,
            "lines_path_exists": lines_exists,
            "llama_cpp_dir_exists": llama_cpp_exists,
        },
    )
