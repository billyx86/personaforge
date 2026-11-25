"""Stage 1 (`validate`): real model arch/modality verification and frozen config write."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from personaforge.config import check_model_arch, save_resolved_config
from personaforge.io import atomic_write_json, sha256_file
from personaforge.manifest import OutputArtifact
from personaforge.stages.stub import StageContext, StageResult


def _git_sha(repo_dir: Path) -> str | None:
    """Return git HEAD SHA for ``repo_dir``, or None if unavailable."""
    if not repo_dir.is_dir():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except OSError:
        return None
    return None


def _append_log(log_path: Path | None, line: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


def run_validate(ctx: StageContext) -> StageResult:
    """Validate modality/architecture against local or remote HF ``config.json``.

    Fetches ONLY ``config.json`` via HF Hub client (``allow_patterns=["config.json"]``)
    when ``model_id`` is a remote HF repo ID — never downloads model weights.
    Writes ``config.resolved.yaml`` and ``data/validated.json`` atomically.
    """
    cfg = ctx.config
    _append_log(
        ctx.log_path,
        f"[validate] checking model_id={cfg.model_id} modality={cfg.modality}",
    )

    arch_info = check_model_arch(cfg.model_id, modality=cfg.modality, fetch_remote=True)
    if arch_info.get("warning"):
        warn_msg = f"[validate] WARNING: {arch_info['warning']}"
        print(warn_msg, file=sys.stderr)
        _append_log(ctx.log_path, warn_msg)

    lines_file = Path(cfg.lines_path).expanduser()
    lines_exists = lines_file.is_file()
    lines_sha = sha256_file(lines_file) if lines_exists else None

    llama_dir = Path(cfg.llama_cpp_dir).expanduser()
    llama_cpp_exists = llama_dir.is_dir()
    llama_cpp_sha = _git_sha(llama_dir) if llama_cpp_exists else None

    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = save_resolved_config(cfg, ctx.run_dir / "config.resolved.yaml")

    validated_payload = {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "run_name": cfg.name,
        "model_id": cfg.model_id,
        "modality": cfg.modality,
        "arch_check": arch_info,
        "lines_path": cfg.lines_path,
        "lines_path_exists": lines_exists,
        "lines_sha256": lines_sha,
        "llama_cpp_dir": cfg.llama_cpp_dir,
        "llama_cpp_dir_exists": llama_cpp_exists,
        "llama_cpp_sha": llama_cpp_sha,
        "quants": list(cfg.quants),
    }
    validated_path = atomic_write_json(ctx.run_dir / "data" / "validated.json", validated_payload)

    _append_log(
        ctx.log_path,
        f"[validate] OK status={arch_info.get('status')} arch={arch_info.get('arch')} "
        f"hf_revision={arch_info.get('hf_revision')} llama_cpp_sha={llama_cpp_sha}",
    )

    outputs = [
        OutputArtifact.from_path(resolved_path, base_dir=ctx.run_dir),
        OutputArtifact.from_path(validated_path, base_dir=ctx.run_dir),
    ]
    return StageResult(
        outputs=outputs,
        telemetry={
            "modality": cfg.modality,
            "arch_check": arch_info,
            "lines_path_exists": lines_exists,
            "lines_sha256": lines_sha,
            "llama_cpp_dir_exists": llama_cpp_exists,
            "llama_cpp_sha": llama_cpp_sha,
        },
    )
