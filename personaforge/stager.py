"""Resumable, atomic stage runner backed by manifest.json."""

from __future__ import annotations

import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
    get as get_stage,
)


@dataclass(frozen=True)
class StageDecision:
    """Per-stage outcome or dry-run plan entry."""

    stage: str
    action: str  # "done" | "skipped" | "failed" | "dry-run-run" | "dry-run-skip"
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
        ts = datetime.now(timezone.utc).isoformat()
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

            manifest.mark_running(stage, in_hash)
            save_manifest(manifest, self.manifest_file)

            log_file = self._stage_log_path(stage)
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
