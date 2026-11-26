"""Pure-logic CPU-only unit tests for backend resolution, config/CLI backend flag, and eval -ngl 0."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from personaforge import device
from personaforge.cli import app
from personaforge.config import load_config
from personaforge.device import DEFAULT_MIN_FREE_MIB, resolve_backend
from personaforge.stages.eval import IPIP_GBNF_GRAMMAR, LlamaServerClient, _compute_kld_all_quants


def test_resolve_backend_explicit_cpu_never_raises_or_probes_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("CUDA probe must not be called for explicit='cpu'")

    monkeypatch.setattr(device, "_probe_cuda_available", _boom)
    monkeypatch.setattr(device, "_probe_free_mib", _boom)

    log_file = tmp_path / "device.log"
    res = resolve_backend(explicit="cpu", gpu_id=0, log_path=log_file)
    assert res["backend"] == "cpu"
    assert res["free_mib"] is None
    assert "cpu" in res["reason"].lower()
    assert "backend=cpu" in log_file.read_text(encoding="utf-8")


def test_resolve_backend_explicit_cuda_available_and_unavailable(tmp_path: Path) -> None:
    log_file = tmp_path / "cuda.log"
    res = resolve_backend(
        explicit="cuda",
        gpu_id=1,
        cuda_available=True,
        free_mib=12000,
        log_path=log_file,
    )
    assert res["backend"] == "cuda"
    assert res["free_mib"] == 12000
    assert "cuda" in res["reason"].lower()
    assert "backend=cuda" in log_file.read_text(encoding="utf-8")

    # Explicit CUDA must error cleanly when CUDA is unavailable.
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_backend(
            explicit="cuda",
            gpu_id=0,
            cuda_available=False,
            log_path=log_file,
        )


@pytest.mark.parametrize(
    ("cuda_available", "free_mib", "min_free_mib", "expected_backend"),
    [
        (True, DEFAULT_MIN_FREE_MIB, DEFAULT_MIN_FREE_MIB, "cuda"),  # exact threshold -> cuda
        (True, DEFAULT_MIN_FREE_MIB + 512, DEFAULT_MIN_FREE_MIB, "cuda"),  # above -> cuda
        (True, DEFAULT_MIN_FREE_MIB - 1, DEFAULT_MIN_FREE_MIB, "cpu"),  # just below -> cpu
        (True, 0, DEFAULT_MIN_FREE_MIB, "cpu"),  # full GPU -> cpu
        (True, 6000, 8192, "cpu"),  # custom higher threshold -> cpu
        (True, 8192, 8192, "cuda"),  # custom threshold met -> cuda
        (False, 20000, DEFAULT_MIN_FREE_MIB, "cpu"),  # no CUDA -> cpu
        (False, None, DEFAULT_MIN_FREE_MIB, "cpu"),  # no CUDA, no free_mib -> cpu
    ],
)
def test_resolve_backend_auto_threshold_matrix(
    cuda_available: bool,
    free_mib: int | None,
    min_free_mib: int,
    expected_backend: str,
) -> None:
    res = resolve_backend(
        explicit="auto",
        gpu_id=0,
        min_free_mib=min_free_mib,
        free_mib=free_mib,
        cuda_available=cuda_available,
    )
    assert res["backend"] == expected_backend
    assert isinstance(res["reason"], str) and res["reason"]
    if not cuda_available:
        assert res["free_mib"] is None
    else:
        assert res["free_mib"] == free_mib


def test_resolve_backend_auto_falls_back_to_cpu_when_mem_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(device, "_probe_free_mib", lambda _gpu_id: None)
    res = resolve_backend(
        explicit="auto",
        gpu_id=0,
        min_free_mib=4096,
        free_mib=None,
        cuda_available=True,
    )
    assert res["backend"] == "cpu"
    assert res["free_mib"] is None
    assert "cpu" in res["reason"].lower()


def test_resolve_backend_rejects_invalid_value() -> None:
    with pytest.raises(ValueError, match="Invalid backend"):
        resolve_backend(explicit="tpu")


def test_config_and_cli_backend_validation(tmp_path: Path) -> None:
    cfg_default = load_config()
    assert cfg_default.backend == "auto"

    for valid in ("auto", "cuda", "cpu"):
        assert load_config(cli_overrides={"backend": valid}).backend == valid

    with pytest.raises(ValidationError, match="Unsupported backend"):
        load_config(cli_overrides={"backend": "mps"})

    # CLI run --dry-run accepts --backend cpu and rejects invalid values
    yaml_file = tmp_path / "cfg.yaml"
    yaml_file.write_text('name: "cli-backend-test"\nquants: ["f16"]\n', encoding="utf-8")
    runner = CliRunner()

    ok = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(yaml_file),
            "--backend",
            "cpu",
            "--dry-run",
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )
    assert ok.exit_code == 0, ok.output

    bad = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(yaml_file),
            "--backend",
            "invalid",
            "--dry-run",
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )
    assert bad.exit_code != 0


def test_eval_cpu_backend_passes_ngl_zero_and_fit_off_to_llama_server_and_perplexity(
    tmp_path: Path,
) -> None:
    """Verify both llama-server and llama-perplexity receive -ngl 0 and --fit off on CPU backend."""
    # 1. llama-server with backend="cpu" must pass -ngl 0 and --fit off
    fake_server = tmp_path / "fake-llama-server"
    fake_server.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "args = sys.argv[1:]\n"
        "assert args[args.index('-ngl') + 1] == '0', f'Expected -ngl 0, got {args}'\n"
        "assert args[args.index('--fit') + 1] == 'off', f'Expected --fit off, got {args}'\n"
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', f'Expected empty CUDA_VISIBLE_DEVICES'\n"
        "port = int(args[args.index('--port') + 1])\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'{}')\n"
        "    def do_POST(self):\n"
        "        self.rfile.read(int(self.headers.get('Content-Length', 0)))\n"
        "        self.send_response(200); self.end_headers()\n"
        "        self.wfile.write(json.dumps({'content': '3'}).encode())\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
        encoding="utf-8",
    )
    fake_server.chmod(fake_server.stat().st_mode | stat.S_IXUSR)

    fake_model = tmp_path / "model.gguf"
    fake_model.write_bytes(b"GGUF")

    with LlamaServerClient(
        server_bin=fake_server,
        model_path=fake_model,
        ctx_size=512,
        seed=42,
        gpu_id=0,
        backend="cpu",
        log_path=tmp_path / "server.log",
        startup_timeout_s=15.0,
    ) as client:
        assert client.complete("prompt", max_tokens=1, grammar=IPIP_GBNF_GRAMMAR) == "3"

    # 2. llama-perplexity with backend="cpu" must pass -ngl 0 and --fit off on BOTH f16 and quant passes
    fake_ppl = tmp_path / "fake-llama-perplexity"
    fake_ppl.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert args[args.index('-ngl') + 1] == '0', f'Expected -ngl 0, got {args}'\n"
        "assert args[args.index('--fit') + 1] == 'off', f'Expected --fit off, got {args}'\n"
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', f'Expected empty CUDA_VISIBLE_DEVICES'\n"
        "kld_path = Path(args[args.index('--kl-divergence-base') + 1])\n"
        "if '--kl-divergence' in args:\n"
        "    print('Mean PPL(Q) : 11.2 ± 0.1')\n"
        "    print('Mean PPL(base) : 11.0 ± 0.1')\n"
        "    print('Mean KLD: 0.0100 ± 0.0010')\n"
        "else:\n"
        "    kld_path.write_bytes(b'L' * 64)\n"
        "    print('Final estimate: PPL = 11.0 +/- 0.1')\n",
        encoding="utf-8",
    )
    fake_ppl.chmod(fake_ppl.stat().st_mode | stat.S_IXUSR)

    holdout = tmp_path / "holdout.txt"
    holdout.write_text("word " * 300, encoding="utf-8")
    f16_gguf = tmp_path / "m-f16.gguf"
    q4_gguf = tmp_path / "m-Q4_K_M.gguf"
    f16_gguf.write_bytes(b"F16")
    q4_gguf.write_bytes(b"Q4")

    report = _compute_kld_all_quants(
        perplexity_bin=fake_ppl,
        gguf_by_quant={"f16": f16_gguf, "Q4_K_M": q4_gguf},
        quants_ordered=["f16", "Q4_K_M"],
        holdout_eval_path=holdout,
        eval_dir=tmp_path,
        run_name="cpu-kld",
        ctx_size=512,
        gpu_id=0,
        backend="cpu",
        tokenizer=None,
        log_path=tmp_path / "ppl.log",
    )
    assert report["per_quant"]["f16"]["mean_kld"] == 0.0
    assert report["per_quant"]["Q4_K_M"]["mean_kld"] == pytest.approx(0.01)


def test_eval_gpu_backend_passes_fit_on_without_ngl_to_llama_server_and_perplexity(
    tmp_path: Path,
) -> None:
    """Verify both llama-server and llama-perplexity receive --fit on and NO -ngl on GPU backend."""
    # 1. llama-server with backend="cuda" must pass --fit on and omit -ngl
    fake_server = tmp_path / "fake-llama-server-gpu"
    fake_server.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "args = sys.argv[1:]\n"
        "assert '-ngl' not in args and '--n-gpu-layers' not in args, f'Unexpected -ngl in {args}'\n"
        "assert args[args.index('--fit') + 1] == 'on', f'Expected --fit on, got {args}'\n"
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1', f'Expected CUDA_VISIBLE_DEVICES=1'\n"
        "port = int(args[args.index('--port') + 1])\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers(); self.wfile.write(b'{}')\n"
        "    def do_POST(self):\n"
        "        self.rfile.read(int(self.headers.get('Content-Length', 0)))\n"
        "        self.send_response(200); self.end_headers()\n"
        "        self.wfile.write(json.dumps({'content': '4'}).encode())\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
        encoding="utf-8",
    )
    fake_server.chmod(fake_server.stat().st_mode | stat.S_IXUSR)

    fake_model = tmp_path / "model.gguf"
    fake_model.write_bytes(b"GGUF")

    with LlamaServerClient(
        server_bin=fake_server,
        model_path=fake_model,
        ctx_size=512,
        seed=42,
        gpu_id=1,
        backend="cuda",
        log_path=tmp_path / "server-gpu.log",
        startup_timeout_s=15.0,
    ) as client:
        assert client.complete("prompt", max_tokens=1, grammar=IPIP_GBNF_GRAMMAR) == "4"

    # 2. llama-perplexity with backend="cuda" must pass --fit on and omit -ngl on BOTH passes
    fake_ppl = tmp_path / "fake-llama-perplexity-gpu"
    fake_ppl.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert '-ngl' not in args and '--n-gpu-layers' not in args, f'Unexpected -ngl in {args}'\n"
        "assert args[args.index('--fit') + 1] == 'on', f'Expected --fit on, got {args}'\n"
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1', f'Expected CUDA_VISIBLE_DEVICES=1'\n"
        "kld_path = Path(args[args.index('--kl-divergence-base') + 1])\n"
        "if '--kl-divergence' in args:\n"
        "    print('Mean PPL(Q) : 11.2 ± 0.1')\n"
        "    print('Mean PPL(base) : 11.0 ± 0.1')\n"
        "    print('Mean KLD: 0.0120 ± 0.0010')\n"
        "else:\n"
        "    kld_path.write_bytes(b'L' * 64)\n"
        "    print('Final estimate: PPL = 11.0 +/- 0.1')\n",
        encoding="utf-8",
    )
    fake_ppl.chmod(fake_ppl.stat().st_mode | stat.S_IXUSR)

    holdout = tmp_path / "holdout-gpu.txt"
    holdout.write_text("word " * 300, encoding="utf-8")
    f16_gguf = tmp_path / "m-gpu-f16.gguf"
    q4_gguf = tmp_path / "m-gpu-Q4_K_M.gguf"
    f16_gguf.write_bytes(b"F16")
    q4_gguf.write_bytes(b"Q4")

    report = _compute_kld_all_quants(
        perplexity_bin=fake_ppl,
        gguf_by_quant={"f16": f16_gguf, "Q4_K_M": q4_gguf},
        quants_ordered=["f16", "Q4_K_M"],
        holdout_eval_path=holdout,
        eval_dir=tmp_path,
        run_name="gpu-kld",
        ctx_size=512,
        gpu_id=1,
        backend="cuda",
        tokenizer=None,
        log_path=tmp_path / "ppl-gpu.log",
    )
    assert report["per_quant"]["f16"]["mean_kld"] == 0.0
    assert report["per_quant"]["Q4_K_M"]["mean_kld"] == pytest.approx(0.012)
