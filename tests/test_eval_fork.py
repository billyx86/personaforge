"""CPU-only unit tests for the eval-boundary fresh-process handoff in Stager."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from personaforge.config import load_config, save_resolved_config
from personaforge.io import atomic_write_text
from personaforge.manifest import STAGE_ORDER, OutputArtifact
from personaforge.stager import (
    STAGE_CHILD_ENV,
    Stager,
    build_eval_child_command,
    build_eval_child_env,
    should_fork_before_eval,
)
from personaforge.stages.stub import StageContext, StageResult


def _make_stage_registry(
    calls: list[str],
    *,
    write_resolved_config: bool = True,
) -> dict[str, Any]:
    def make_stage(name: str):
        def _run(ctx: StageContext) -> StageResult:
            calls.append(name)
            outputs: list[OutputArtifact] = []
            if name == "validate" and write_resolved_config:
                cfg_path = save_resolved_config(
                    ctx.config, ctx.run_dir / "config.resolved.yaml"
                )
                outputs.append(OutputArtifact.from_path(cfg_path, base_dir=ctx.run_dir))
            out = ctx.run_dir / f"{name}.out"
            atomic_write_text(out, f"{name}-ok\n")
            outputs.append(OutputArtifact.from_path(out, base_dir=ctx.run_dir))
            return StageResult(outputs=outputs)

        return _run

    return {stage: make_stage(stage) for stage in STAGE_ORDER}


# ---------------------------------------------------------------------------
# Pure decision-logic unit tests
# ---------------------------------------------------------------------------


def test_should_fork_before_eval_decision_matrix(tmp_path: Path) -> None:
    resolved = tmp_path / "config.resolved.yaml"
    resolved.write_text("name: test\n", encoding="utf-8")

    # 1. Non-eval stage -> never fork.
    dec = should_fork_before_eval(
        "export",
        ran_gpu_stage_in_process=True,
        resolved_config=resolved,
        env={},
    )
    assert not dec.should_fork
    assert not dec.unavailable

    # 2. Eval is first stage (no prior GPU stage in this process) -> no fork.
    dec = should_fork_before_eval(
        "eval",
        ran_gpu_stage_in_process=False,
        resolved_config=resolved,
        env={},
    )
    assert not dec.should_fork
    assert not dec.unavailable

    # 3. Already running inside forked eval child -> no fork.
    dec = should_fork_before_eval(
        "eval",
        ran_gpu_stage_in_process=True,
        resolved_config=resolved,
        env={STAGE_CHILD_ENV: "1"},
    )
    assert not dec.should_fork
    assert not dec.unavailable

    # 4. GPU stage ran before eval, env unset, resolved config missing -> unavailable.
    missing = tmp_path / "missing.yaml"
    dec = should_fork_before_eval(
        "eval",
        ran_gpu_stage_in_process=True,
        resolved_config=missing,
        env={},
    )
    assert not dec.should_fork
    assert dec.unavailable
    assert "resolved config" in dec.reason

    # 5. GPU stage ran before eval, env unset, resolved config present -> fork!
    dec = should_fork_before_eval(
        "eval",
        ran_gpu_stage_in_process=True,
        resolved_config=resolved,
        env={},
    )
    assert dec.should_fork
    assert not dec.unavailable


# ---------------------------------------------------------------------------
# Child command & environment construction tests
# ---------------------------------------------------------------------------


def test_build_eval_child_command_default_and_options(tmp_path: Path) -> None:
    resolved = tmp_path / "config.resolved.yaml"

    # Default runs_dir="runs", force=False -> canonical minimal argv.
    cmd = build_eval_child_command(resolved, to_stage="card", runs_dir=Path("runs"))
    assert cmd == [
        sys.executable,
        "-m",
        "personaforge",
        "run",
        "--config",
        str(resolved),
        "--from",
        "eval",
        "--to",
        "card",
    ]

    # Custom --to eval, custom runs_dir, and --force.
    cmd_custom = build_eval_child_command(
        resolved,
        to_stage="eval",
        runs_dir=tmp_path,
        force=True,
        python_executable="/usr/bin/python3",
    )
    assert cmd_custom == [
        "/usr/bin/python3",
        "-m",
        "personaforge",
        "run",
        "--config",
        str(resolved),
        "--from",
        "eval",
        "--to",
        "eval",
        "--force",
        "--runs-dir",
        str(tmp_path),
    ]


def test_build_eval_child_env_sets_guard_and_preserves_cuda_visible_devices() -> None:
    base = {"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "0"}
    child_env = build_eval_child_env(base)

    assert child_env[STAGE_CHILD_ENV] == "1"
    assert child_env["CUDA_VISIBLE_DEVICES"] == "0"
    assert child_env["PATH"] == "/usr/bin"
    # Does not mutate caller's mapping.
    assert STAGE_CHILD_ENV not in base


# ---------------------------------------------------------------------------
# Stager.run() integration tests (mocked os.execvpe, no GPU)
# ---------------------------------------------------------------------------


def test_stager_forks_at_eval_after_gpu_stages_and_skips_parent_eval_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(STAGE_CHILD_ENV, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []

    def _fake_execvpe(file: str, args: list[str], env: dict[str, str]) -> None:
        exec_calls.append((file, list(args), dict(env)))

    monkeypatch.setattr(os, "execvpe", _fake_execvpe)

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=True)
    cfg = load_config(cli_overrides={"name": "fork-full-run"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    report = stager.run(from_stage="validate", to_stage="card")

    assert report.ok
    # Parent executed validate..export, then handed off before eval; never ran eval or card.
    assert calls == ["validate", "synth", "train", "merge", "export"]
    assert len(exec_calls) == 1

    exe, argv, child_env = exec_calls[0]
    resolved_path = tmp_path / "fork-full-run" / "config.resolved.yaml"
    assert exe == sys.executable
    assert argv == [
        sys.executable,
        "-m",
        "personaforge",
        "run",
        "--config",
        str(resolved_path),
        "--from",
        "eval",
        "--to",
        "card",
        "--runs-dir",
        str(tmp_path),
    ]
    assert child_env[STAGE_CHILD_ENV] == "1"
    assert child_env["CUDA_VISIBLE_DEVICES"] == "0"
    assert report.decisions[-1].stage == "eval"
    assert report.decisions[-1].action == "forked"

    eval_log = (tmp_path / "fork-full-run" / "logs" / "eval.log").read_text(encoding="utf-8")
    assert "HANDOFF stage=eval" in eval_log


def test_stager_no_fork_when_eval_is_first_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(STAGE_CHILD_ENV, raising=False)
    exec_calls: list[Any] = []
    monkeypatch.setattr(os, "execvpe", lambda *a: exec_calls.append(a))

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=True)
    cfg = load_config(cli_overrides={"name": "eval-first"})
    run_dir = tmp_path / cfg.name
    save_resolved_config(cfg, run_dir / "config.resolved.yaml")

    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)
    report = stager.run(from_stage="eval", to_stage="card")

    assert report.ok
    assert exec_calls == []
    assert calls == ["eval", "card"]


def test_stager_no_fork_when_child_env_already_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(STAGE_CHILD_ENV, "1")
    exec_calls: list[Any] = []
    monkeypatch.setattr(os, "execvpe", lambda *a: exec_calls.append(a))

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=True)
    cfg = load_config(cli_overrides={"name": "already-child"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    report = stager.run(from_stage="validate", to_stage="card")

    assert report.ok
    assert exec_calls == []
    assert calls == list(STAGE_ORDER)


def test_stager_no_fork_when_eval_excluded_or_prior_gpu_stages_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(STAGE_CHILD_ENV, raising=False)
    exec_calls: list[Any] = []
    monkeypatch.setattr(os, "execvpe", lambda *a: exec_calls.append(a))

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=True)
    cfg = load_config(cli_overrides={"name": "resume-clean"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    # First run: validate..export (excludes eval) -> no fork.
    rep1 = stager.run(from_stage="validate", to_stage="export")
    assert rep1.ok
    assert exec_calls == []
    assert calls == ["validate", "synth", "train", "merge", "export"]

    # Second run (fresh process simulation): validate..export are all skipped -> no GPU stage ran
    # in this invocation, so eval runs in-process without forking.
    calls.clear()
    rep2 = stager.run(from_stage="validate", to_stage="card")
    assert rep2.ok
    assert exec_calls == []
    assert calls == ["eval", "card"]


def test_stager_falls_back_in_process_when_resolved_config_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(STAGE_CHILD_ENV, raising=False)
    exec_calls: list[Any] = []
    monkeypatch.setattr(os, "execvpe", lambda *a: exec_calls.append(a))

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=False)
    cfg = load_config(cli_overrides={"name": "no-resolved-cfg"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    report = stager.run(from_stage="validate", to_stage="card")

    assert report.ok
    assert exec_calls == []
    assert calls == list(STAGE_ORDER)
    captured = capsys.readouterr()
    assert "eval fork unavailable:" in captured.err
    eval_log = (tmp_path / cfg.name / "logs" / "eval.log").read_text(encoding="utf-8")
    assert "eval fork unavailable:" in eval_log


def test_stager_falls_back_in_process_when_exec_raises_oserror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(STAGE_CHILD_ENV, raising=False)

    def _boom(*_a: Any) -> None:
        raise OSError("exec denied")

    monkeypatch.setattr(os, "execvpe", _boom)

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=True)
    cfg = load_config(cli_overrides={"name": "exec-oserror"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    report = stager.run(from_stage="validate", to_stage="card")

    assert report.ok
    assert calls == list(STAGE_ORDER)
    captured = capsys.readouterr()
    assert "eval fork unavailable: exec failed" in captured.err
    eval_log = (tmp_path / cfg.name / "logs" / "eval.log").read_text(encoding="utf-8")
    assert "eval fork unavailable: exec failed" in eval_log


def test_stager_forks_with_force_and_custom_to_stage_and_skips_dry_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(STAGE_CHILD_ENV, raising=False)
    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        os, "execvpe", lambda f, a, e: exec_calls.append((f, list(a), dict(e)))
    )

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=True)
    cfg = load_config(cli_overrides={"name": "force-and-dry"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    # Dry-run never forks.
    dry_rep = stager.run(from_stage="validate", to_stage="card", dry_run=True)
    assert dry_rep.ok
    assert exec_calls == []
    assert calls == []

    # Forced run ending at --to eval propagates --force and --to eval.
    rep = stager.run(from_stage="validate", to_stage="eval", force=True)
    assert rep.ok
    assert calls == ["validate", "synth", "train", "merge", "export"]
    assert len(exec_calls) == 1
    _exe, argv, _env = exec_calls[0]
    assert "--to" in argv and argv[argv.index("--to") + 1] == "eval"
    assert "--force" in argv


def test_stager_forks_when_single_gpu_stage_runs_on_resume_but_not_validate_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(STAGE_CHILD_ENV, raising=False)
    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(
        os, "execvpe", lambda f, a, e: exec_calls.append((f, list(a), dict(e)))
    )

    calls: list[str] = []
    registry = _make_stage_registry(calls, write_resolved_config=True)
    cfg = load_config(cli_overrides={"name": "resume-export-only"})
    stager = Stager(cfg, runs_dir=tmp_path, stage_registry=registry)

    # Seed validate..export.
    assert stager.run(from_stage="validate", to_stage="export").ok
    assert exec_calls == []

    # Delete export output so only export (a GPU stage) re-runs before eval -> MUST fork.
    (tmp_path / cfg.name / "export.out").unlink()
    calls.clear()
    rep = stager.run(from_stage="validate", to_stage="card")
    assert rep.ok
    assert calls == ["export"]
    assert len(exec_calls) == 1

    # Delete only validate.out (non-GPU stage) -> validate runs, synth..export skip -> NO fork.
    exec_calls.clear()
    calls.clear()
    (tmp_path / cfg.name / "validate.out").unlink()
    rep2 = stager.run(from_stage="validate", to_stage="card")
    assert rep2.ok
    assert exec_calls == []
    assert calls == ["validate", "eval", "card"]

