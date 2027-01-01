"""Stage 5 (`export`): explicit llama.cpp GGUF conversion and quantization (no unsloth GGUF)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from personaforge.io import atomic_replace_file
from personaforge.manifest import OutputArtifact
from personaforge.stages.modelfile import (
    best_deploy_quant,
    build_modelfile,
    write_modelfile,
)
from personaforge.stages.stub import StageContext, StageResult


def _git_sha(repo_dir: Path) -> str | None:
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


def _run_logged_subprocess(cmd: list[str], log_path: Path) -> float:
    """Run ``cmd``, streaming combined stdout/stderr into ``log_path``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(log_path, "a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n$ {' '.join(cmd)}\n")
        log_fh.flush()
        proc = subprocess.run(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        elapsed = round(time.monotonic() - t0, 4)
        log_fh.write(f"[exit={proc.returncode} elapsed={elapsed}s]\n")
        log_fh.flush()

    if proc.returncode != 0:
        tail = ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-20:])
        except OSError:
            pass
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"Log tail ({log_path}):\n{tail}"
        )
    return elapsed


def run_export(ctx: StageContext) -> StageResult:
    """Execute Stage 5 (`export`): convert merged HF model to f16 GGUF and quantize targets.

    Uses ``~/llama.cpp/convert_hf_to_gguf.py`` and ``~/llama.cpp/build/bin/llama-quantize``
    directly (NOT ``unsloth``'s ``save_pretrained_gguf``). Text-only v1: never passes
    ``--mmproj`` and does not use ``--imatrix``.
    """
    cfg = ctx.config
    merged_dir = ctx.run_dir / "merged"
    if not merged_dir.is_dir() or not (merged_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Merged model directory not found or incomplete at {merged_dir}; "
            "run stage 'merge' first."
        )

    llama_dir = Path(cfg.llama_cpp_dir).expanduser()
    convert_script = llama_dir / "convert_hf_to_gguf.py"
    quantize_bin = llama_dir / "build" / "bin" / "llama-quantize"

    if not convert_script.is_file():
        raise FileNotFoundError(
            f"llama.cpp converter script not found: {convert_script}"
        )

    other_quants = [q for q in cfg.quants if q != "f16"]
    needs_quantizer = any(q != "bf16" for q in other_quants)
    if needs_quantizer and not quantize_bin.is_file():
        raise FileNotFoundError(
            f"llama-quantize binary not found: {quantize_bin}"
        )

    gguf_dir = ctx.run_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    log_path = ctx.log_path or (ctx.run_dir / "logs" / "export.log")

    quant_timings: dict[str, float] = {}
    produced_by_quant: dict[str, Path] = {}

    # 1. Convert merged HF weights to f16 GGUF atomically (no --mmproj in text-only v1).
    f16_final = gguf_dir / f"{cfg.name}-f16.gguf"
    f16_tmp = gguf_dir / f"{cfg.name}-f16.gguf.tmp"
    if f16_tmp.exists():
        f16_tmp.unlink()

    convert_cmd = [
        sys.executable,
        str(convert_script),
        str(merged_dir),
        "--outtype",
        "f16",
        "--outfile",
        str(f16_tmp),
    ]
    try:
        quant_timings["f16"] = _run_logged_subprocess(convert_cmd, log_path)
        atomic_replace_file(f16_tmp, f16_final)
    except BaseException:
        if f16_tmp.exists():
            f16_tmp.unlink(missing_ok=True)
        raise
    produced_by_quant["f16"] = f16_final

    # 2. Produce each additional quantization target atomically (no imatrix in v1).
    for quant in other_quants:
        q_final = gguf_dir / f"{cfg.name}-{quant}.gguf"
        q_tmp = gguf_dir / f"{cfg.name}-{quant}.gguf.tmp"
        if q_tmp.exists():
            q_tmp.unlink()

        if quant == "bf16":
            cmd = [
                sys.executable,
                str(convert_script),
                str(merged_dir),
                "--outtype",
                "bf16",
                "--outfile",
                str(q_tmp),
            ]
        else:
            cmd = [
                str(quantize_bin),
                str(f16_final),
                str(q_tmp),
                quant,
            ]

        try:
            quant_timings[quant] = _run_logged_subprocess(cmd, log_path)
            atomic_replace_file(q_tmp, q_final)
        except BaseException:
            if q_tmp.exists():
                q_tmp.unlink(missing_ok=True)
            raise
        produced_by_quant[quant] = q_final

    outputs: list[OutputArtifact] = []
    sizes_bytes: dict[str, int] = {}
    for quant in cfg.quants:
        art = OutputArtifact.from_path(produced_by_quant[quant], base_dir=ctx.run_dir)
        outputs.append(art)
        sizes_bytes[quant] = art.bytes

    deploy_quant = best_deploy_quant(cfg.quants)
    modelfile_rel: str | None = None
    if deploy_quant is not None:
        deploy_path = produced_by_quant.get(deploy_quant)
        if deploy_path is None or not deploy_path.is_file():
            raise FileNotFoundError(
                f"Expected exported GGUF for deploy quant {deploy_quant!r} was not produced "
                f"at {deploy_path or gguf_dir}"
            )
        modelfile_text = build_modelfile(cfg, deploy_path.name)
        modelfile_path = write_modelfile(gguf_dir, modelfile_text)
        modelfile_art = OutputArtifact.from_path(modelfile_path, base_dir=ctx.run_dir)
        outputs.append(modelfile_art)
        modelfile_rel = modelfile_art.path

    llama_sha = _git_sha(llama_dir)
    telemetry: dict[str, Any] = {
        "llama_cpp_dir": str(llama_dir),
        "llama_cpp_sha": llama_sha,
        "quants": list(cfg.quants),
        "quant_duration_s": quant_timings,
        "quant_bytes": sizes_bytes,
        "modelfile": modelfile_rel,
    }
    return StageResult(outputs=outputs, telemetry=telemetry)
