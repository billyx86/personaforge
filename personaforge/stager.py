"""Resumable, atomic stage runner backed by manifest.json."""

from __future__ import annotations

import os
import sys
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from personaforge.config import RunConfig, config_slice_for_stage
from personaforge.io import sha256_file
from personaforge.manifest import (
    STAGE_ORDER,
    Manifest,
    OutputArtifact,
    can_skip_stage,
    compute_input_hash,
    load_or_init_manifest,
    manifest_path,
    save_manifest,
)
from personaforge.stages import (
    StageContext,
    StageFn,
    StageNotImplementedError,
)
from personaforge.stages import get as get_stage

STAGE_CHILD_ENV = "PERSONAFORGE_STAGE_CHILD"
GPU_STAGES: frozenset[str] = frozenset({"synth", "train", "merge", "export"})


@dataclass(frozen=True)
class EvalForkDecision:
    """Decision for whether to re-exec a fresh process at the ``eval`` boundary."""

    should_fork: bool
    unavailable: bool
    reason: str


def should_fork_before_eval(
    stage: str,
    *,
    ran_gpu_stage_in_process: bool,
    resolved_config: Path,
    env: Mapping[str, str] | None = None,
) -> EvalForkDecision:
    """Decide whether to re-exec a fresh process before running ``eval``.

    Re-execing replaces the current process image via ``os.execvpe`` so all
    CUDA/PyTorch memory held by earlier stages (~7 GB otherwise) is released by
    the OS before ``llama.cpp`` runs, while keeping the same PID, stdout/stderr,
    and exit-code propagation for the caller.
    """
    if stage != "eval":
        return EvalForkDecision(False, False, "not eval stage")
    if not ran_gpu_stage_in_process:
        return EvalForkDecision(
            False, False, "no GPU stage ran in this process before eval"
        )
    active_env = os.environ if env is None else env
    if active_env.get(STAGE_CHILD_ENV) == "1":
        return EvalForkDecision(
            False,
            False,
            f"already running in eval child ({STAGE_CHILD_ENV}=1)",
        )
    if not resolved_config.is_file():
        return EvalForkDecision(
            False,
            True,
            f"resolved config not found at {resolved_config}",
        )
    return EvalForkDecision(
        True,
        False,
        f"re-execing fresh process with {resolved_config}",
    )


def build_eval_child_command(
    resolved_config: Path,
    *,
    to_stage: str,
    runs_dir: Path | None = None,
    force: bool = False,
    python_executable: str | None = None,
) -> list[str]:
    """Construct the ``python -m personaforge run`` argv for the fresh eval process."""
    cmd = [
        python_executable or sys.executable,
        "-m",
        "personaforge",
        "run",
        "--config",
        str(resolved_config),
        "--from",
        "eval",
        "--to",
        to_stage,
    ]
    if force:
        cmd.append("--force")
    if runs_dir is not None and Path(runs_dir) != Path("runs"):
        cmd.extend(["--runs-dir", str(runs_dir)])
    return cmd


def build_eval_child_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build child environment with ``PERSONAFORGE_STAGE_CHILD=1`` (CUDA vars untouched)."""
    env = dict(os.environ if base_env is None else base_env)
    env[STAGE_CHILD_ENV] = "1"
    return env


def _mark_gpu_fds_cloexec() -> int:
    """Mark any open ``/dev/nvidia*`` or ``/dev/dri/*`` FDs non-inheritable before exec.

    Ensures the kernel closes every GPU driver FD atomically on ``execve(2)``
    so the CUDA context and all VRAM allocations are torn down before the fresh
    Python interpreter starts. Best-effort and never raises.
    """
    marked = 0
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return 0
    try:
        entries = list(fd_dir.iterdir())
    except OSError:
        return 0
    for entry in entries:
        try:
            fd = int(entry.name)
            if fd < 3:
                continue
            target = os.readlink(entry)
            if target.startswith("/dev/nvidia") or target.startswith("/dev/dri"):
                os.set_inheritable(fd, False)
                marked += 1
        except OSError:
            continue
        except ValueError:
            continue
    return marked


def _exec_eval_child(cmd: list[str], env: Mapping[str, str]) -> None:
    """Replace the current process image with the fresh eval child via ``os.execvpe``."""
    sys.stdout.flush()
    sys.stderr.flush()
    _mark_gpu_fds_cloexec()
    os.execvpe(cmd[0], cmd, dict(env))


@dataclass(frozen=True)
class StageDecision:
    """Per-stage outcome or dry-run plan entry."""

    stage: str
    action: str  # "done" | "skipped" | "failed" | "forked" | "dry-run-run" | "dry-run-skip"
    input_hash: str
    is_stub: bool
    reason: str


@dataclass
class RunReport:
    """Summary returned by ``Stager.run``."""

    run_dir: Path
    manifest_path: Path
    dry_run: bool
    decisions: list[StageDecision] = field(default_factory=list)
    failed_stage: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.failed_stage is None


def resolve_stage_slice(
    from_stage: str | None = None,
    to_stage: str | None = None,
) -> tuple[str, ...]:
    """Resolve and validate ``--from`` / ``--to`` bounds against ``STAGE_ORDER``."""
    start_name = from_stage or STAGE_ORDER[0]
    end_name = to_stage or STAGE_ORDER[-1]

    if start_name not in STAGE_ORDER:
        raise ValueError(
            f"Invalid --from stage {start_name!r}; expected one of {', '.join(STAGE_ORDER)}"
        )
    if end_name not in STAGE_ORDER:
        raise ValueError(
            f"Invalid --to stage {end_name!r}; expected one of {', '.join(STAGE_ORDER)}"
        )

    start_idx = STAGE_ORDER.index(start_name)
    end_idx = STAGE_ORDER.index(end_name)
    if start_idx > end_idx:
        raise ValueError(
            f"--from stage {start_name!r} comes after --to stage {end_name!r}"
        )
    return STAGE_ORDER[start_idx : end_idx + 1]


class Stager:
    """Executes pipeline stages in order with atomic manifest updates and resume."""

    def __init__(
        self,
        config: RunConfig,
        *,
        runs_dir: Path | str = Path("runs"),
        stage_registry: Mapping[str, StageFn] | None = None,
    ) -> None:
        self.config = config
        self.runs_dir = Path(runs_dir)
        self.run_dir = self.runs_dir / config.name
        self.manifest_file = manifest_path(self.run_dir)
        self._registry = stage_registry

    def _resolve_stage_fn(self, stage: str) -> StageFn:
        if self._registry is not None:
            if stage not in self._registry:
                raise KeyError(f"Stage {stage!r} missing from custom stage registry")
            return self._registry[stage]
        return get_stage(stage)

    def _upstream_outputs(self, manifest: Manifest, stage: str) -> dict[str, list[OutputArtifact]]:
        idx = STAGE_ORDER.index(stage)
        upstream: dict[str, list[OutputArtifact]] = {}
        for prev in STAGE_ORDER[:idx]:
            rec = manifest.stages.get(prev)
            if rec is not None and rec.outputs:
                upstream[prev] = list(rec.outputs)
        return upstream

    def _stage_input_hash(self, manifest: Manifest, stage: str) -> str:
        cslice = dict(config_slice_for_stage(self.config, stage))
        if stage in ("validate", "synth"):
            lines_file = Path(self.config.lines_path).expanduser()
            if lines_file.is_file():
                cslice["lines_sha256"] = sha256_file(lines_file)
        upstream = self._upstream_outputs(manifest, stage)
        return compute_input_hash(cslice, upstream)

    def _stage_log_path(self, stage: str) -> Path:
        return self.run_dir / "logs" / f"{stage}.log"

    def _log_stage_event(self, log_file: Path, message: str) -> None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).isoformat()
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] {message}\n")
            fh.flush()

    def run(
        self,
        *,
        from_stage: str | None = None,
        to_stage: str | None = None,
        force: bool = False,
        dry_run: bool = False,
    ) -> RunReport:
        """Run (or dry-run) the selected stage range and persist ``manifest.json``."""
        selected = resolve_stage_slice(from_stage=from_stage, to_stage=to_stage)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        manifest = load_or_init_manifest(self.run_dir, self.config.name)
        report = RunReport(
            run_dir=self.run_dir,
            manifest_path=self.manifest_file,
            dry_run=dry_run,
        )

        if dry_run:
            for stage in selected:
                fn = self._resolve_stage_fn(stage)
                stub = bool(getattr(fn, "is_stub", False))
                in_hash = self._stage_input_hash(manifest, stage)
                if not force and can_skip_stage(manifest, stage, in_hash, self.run_dir):
                    report.decisions.append(
                        StageDecision(
                            stage=stage,
                            action="dry-run-skip",
                            input_hash=in_hash,
                            is_stub=stub,
                            reason="up-to-date (hash and outputs match)",
                        )
                    )
                else:
                    reason = "stub (not implemented)" if stub else "would execute"
                    if force:
                        reason = f"forced; {reason}"
                    report.decisions.append(
                        StageDecision(
                            stage=stage,
                            action="dry-run-run",
                            input_hash=in_hash,
                            is_stub=stub,
                            reason=reason,
                        )
                    )
            save_manifest(manifest, self.manifest_file)
            return report

        ran_gpu_stage_in_process = False

        for stage in selected:
            fn = self._resolve_stage_fn(stage)
            stub = bool(getattr(fn, "is_stub", False))
            in_hash = self._stage_input_hash(manifest, stage)

            if not force and can_skip_stage(manifest, stage, in_hash, self.run_dir):
                report.decisions.append(
                    StageDecision(
                        stage=stage,
                        action="skipped",
                        input_hash=in_hash,
                        is_stub=stub,
                        reason="up-to-date (hash and outputs match)",
                    )
                )
                continue

            log_file = self._stage_log_path(stage)

            if stage == "eval":
                resolved_config = self.run_dir / "config.resolved.yaml"
                fork_decision = should_fork_before_eval(
                    stage,
                    ran_gpu_stage_in_process=ran_gpu_stage_in_process,
                    resolved_config=resolved_config,
                )
                if fork_decision.should_fork:
                    cmd = build_eval_child_command(
                        resolved_config,
                        to_stage=selected[-1],
                        runs_dir=self.runs_dir,
                        force=force,
                    )
                    child_env = build_eval_child_env()
                    handoff_msg = (
                        "HANDOFF stage=eval re-execing fresh process for pristine VRAM: "
                        f"{' '.join(cmd)}"
                    )
                    self._log_stage_event(log_file, handoff_msg)
                    print(f"[stager] {handoff_msg}", flush=True)
                    try:
                        _exec_eval_child(cmd, child_env)
                    except OSError as exc:
                        fallback_msg = f"eval fork unavailable: exec failed ({exc})"
                        self._log_stage_event(log_file, fallback_msg)
                        print(f"[stager] {fallback_msg}", file=sys.stderr, flush=True)
                    else:
                        # os.execvpe replaces the process in production and never returns.
                        # If mocked in unit tests, stop here so the parent never runs eval/card.
                        report.decisions.append(
                            StageDecision(
                                stage=stage,
                                action="forked",
                                input_hash=in_hash,
                                is_stub=stub,
                                reason=fork_decision.reason,
                            )
                        )
                        return report
                elif fork_decision.unavailable:
                    fallback_msg = f"eval fork unavailable: {fork_decision.reason}"
                    self._log_stage_event(log_file, fallback_msg)
                    print(f"[stager] {fallback_msg}", file=sys.stderr, flush=True)

            manifest.mark_running(stage, in_hash)
            save_manifest(manifest, self.manifest_file)

            self._log_stage_event(
                log_file, f"START stage={stage} input_hash={in_hash[:12]}"
            )

            ctx = StageContext(
                config=self.config,
                run_dir=self.run_dir,
                manifest=manifest,
                dry_run=False,
                log_path=log_file,
                backend=self.config.backend,
            )
            if stage in GPU_STAGES:
                ran_gpu_stage_in_process = True
            try:
                result = fn(ctx)
            except StageNotImplementedError as exc:
                self._log_stage_event(log_file, f"FAILED (stub) stage={stage}: {exc}")
                manifest.mark_failed(stage, str(exc))
                save_manifest(manifest, self.manifest_file)
                report.decisions.append(
                    StageDecision(
                        stage=stage,
                        action="failed",
                        input_hash=in_hash,
                        is_stub=stub,
                        reason=str(exc),
                    )
                )
                report.failed_stage = stage
                report.error = str(exc)
                return report
            except Exception as exc:
                tb = traceback.format_exc()
                self._log_stage_event(
                    log_file, f"FAILED stage={stage}: {type(exc).__name__}: {exc}\n{tb}"
                )
                manifest.mark_failed(stage, f"{type(exc).__name__}: {exc}")
                save_manifest(manifest, self.manifest_file)
                report.decisions.append(
                    StageDecision(
                        stage=stage,
                        action="failed",
                        input_hash=in_hash,
                        is_stub=stub,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                )
                report.failed_stage = stage
                report.error = f"{type(exc).__name__}: {exc}"
                return report

            self._log_stage_event(
                log_file, f"DONE stage={stage} outputs={len(result.outputs)}"
            )
            manifest.mark_done(
                stage,
                outputs=result.outputs,
                telemetry=result.telemetry,
            )
            save_manifest(manifest, self.manifest_file)
            report.decisions.append(
                StageDecision(
                    stage=stage,
                    action="done",
                    input_hash=in_hash,
                    is_stub=stub,
                    reason=f"completed ({len(result.outputs)} output(s))",
                )
            )

        return report
