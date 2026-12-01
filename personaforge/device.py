"""Backend resolution helper: CUDA (VRAM threshold check), Apple-silicon MLX, or CPU fallback.

Import-clean: never imports ``torch``, ``mlx`` or any ML stack library at module import time.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import platform
import sys
from pathlib import Path
from typing import Any

VALID_BACKENDS: frozenset[str] = frozenset({"auto", "cuda", "mlx", "cpu"})
DEFAULT_MIN_FREE_MIB: int = 4096


def _append_log(log_path: Path | str | None, message: str) -> None:
    if log_path is None:
        return
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n")
        fh.flush()


def _probe_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _probe_mlx_available() -> bool:
    """True on Apple-silicon macOS when the ``mlx`` + ``mlx_lm`` packages are importable.

    Uses ``importlib.util.find_spec`` so nothing is actually imported (keeps the CLI import-clean).
    """
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        return importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_lm") is not None
    except (ImportError, ValueError):
        return False


def _probe_free_mib(gpu_id: int) -> int | None:
    """Query free GPU VRAM in MiB via ``torch.cuda.mem_get_info`` (returns None on failure)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        count = int(torch.cuda.device_count())
        if count <= 0:
            return None
        # If CUDA_VISIBLE_DEVICES already pinned a single visible GPU, ordinal 0 maps to it.
        device_idx = gpu_id
        if device_idx >= count and count == 1 and os.environ.get("CUDA_VISIBLE_DEVICES"):
            device_idx = 0
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device_idx)
        return int(free_bytes // (1024 * 1024))
    except Exception:
        return None


def resolve_backend(
    *,
    explicit: str = "auto",
    gpu_id: int = 0,
    min_free_mib: int = DEFAULT_MIN_FREE_MIB,
    free_mib: int | None = None,
    cuda_available: bool | None = None,
    mlx_available: bool | None = None,
    log_path: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve execution backend (``'cuda'``, ``'mlx'`` or ``'cpu'``).

    Logic:
    - ``explicit == 'cpu'``: always returns ``'cpu'`` (never probes CUDA/MLX, never raises).
    - ``explicit == 'cuda'``: requires CUDA availability; raises ``RuntimeError`` if unavailable.
    - ``explicit == 'mlx'``: requires Apple silicon + ``mlx``/``mlx_lm``; raises ``RuntimeError``
      if unavailable (never probes CUDA).
    - ``explicit == 'auto'``: chooses ``'cuda'`` iff ``cuda_available`` is True AND
      ``free_mib >= min_free_mib``; otherwise ``'mlx'`` if available; otherwise falls back
      cleanly to ``'cpu'`` without raising.

    Returns ``{'backend': 'cuda'|'mlx'|'cpu', 'free_mib': int|None, 'reason': str}``.
    """
    mode = explicit.strip().lower() if isinstance(explicit, str) else ""
    if mode not in VALID_BACKENDS:
        raise ValueError(
            f"Invalid backend {explicit!r}; expected one of {sorted(VALID_BACKENDS)}"
        )

    if mode == "cpu":
        resolved_free = int(free_mib) if free_mib is not None else None
        result: dict[str, Any] = {
            "backend": "cpu",
            "free_mib": resolved_free,
            "reason": "explicit backend 'cpu' selected",
        }
        _append_log(log_path, f"[device] backend=cpu ({result['reason']})")
        return result

    if mode == "mlx":
        if not (bool(mlx_available) if mlx_available is not None else _probe_mlx_available()):
            msg = (
                "Explicit backend 'mlx' requested, but MLX is not available "
                "(needs Apple-silicon macOS and `pip install -e \".[mlx]\"`)."
            )
            _append_log(log_path, f"[device] ERROR {msg}")
            raise RuntimeError(msg)
        result = {
            "backend": "mlx",
            "free_mib": None,
            "reason": "explicit backend 'mlx' selected (Apple-silicon unified memory)",
        }
        _append_log(log_path, f"[device] backend=mlx ({result['reason']})")
        return result

    is_cuda = bool(cuda_available) if cuda_available is not None else _probe_cuda_available()

    if mode == "cuda":
        if not is_cuda:
            msg = (
                f"Explicit backend 'cuda' requested (gpu_id={gpu_id}), "
                "but CUDA is not available."
            )
            _append_log(log_path, f"[device] ERROR {msg}")
            raise RuntimeError(msg)
        detected_free = int(free_mib) if free_mib is not None else _probe_free_mib(gpu_id)
        free_desc = f"{detected_free} MiB free" if detected_free is not None else "free VRAM unknown"
        result = {
            "backend": "cuda",
            "free_mib": detected_free,
            "reason": f"explicit backend 'cuda' selected on gpu_id={gpu_id} ({free_desc})",
        }
        _append_log(log_path, f"[device] backend=cuda ({result['reason']})")
        return result

    # mode == "auto"
    def _auto_fallback(cuda_reason: str, free: int | None) -> dict[str, Any]:
        is_mlx = bool(mlx_available) if mlx_available is not None else _probe_mlx_available()
        if is_mlx:
            fallback: dict[str, Any] = {
                "backend": "mlx",
                "free_mib": free,
                "reason": f"{cuda_reason}; using MLX (Apple silicon)",
            }
        else:
            fallback = {
                "backend": "cpu",
                "free_mib": free,
                "reason": f"{cuda_reason}; falling back to CPU",
            }
        _append_log(log_path, f"[device] backend={fallback['backend']} ({fallback['reason']})")
        return fallback

    if not is_cuda:
        return _auto_fallback("auto: CUDA unavailable", None)

    detected_free = int(free_mib) if free_mib is not None else _probe_free_mib(gpu_id)
    if detected_free is not None and detected_free >= min_free_mib:
        result = {
            "backend": "cuda",
            "free_mib": detected_free,
            "reason": (
                f"auto: CUDA gpu_id={gpu_id} has {detected_free} MiB free "
                f"(>= {min_free_mib} MiB threshold)"
            ),
        }
        _append_log(log_path, f"[device] backend=cuda ({result['reason']})")
        return result

    if detected_free is None:
        reason = (
            f"auto: CUDA gpu_id={gpu_id} free VRAM could not be queried "
            f"(need >= {min_free_mib} MiB)"
        )
    else:
        reason = (
            f"auto: CUDA gpu_id={gpu_id} has only {detected_free} MiB free "
            f"(< {min_free_mib} MiB threshold)"
        )
    return _auto_fallback(reason, detected_free)


def _safe_append_log(log_path: Path | str | None, message: str) -> None:
    try:
        _append_log(log_path, message)
    except Exception:
        pass


def _read_cuda_reserved_bytes(cuda: Any) -> int | None:
    """Return current PyTorch CUDA caching-allocator reserved bytes, or None."""
    try:
        fn = getattr(cuda, "memory_reserved", None)
        if callable(fn):
            return int(fn())
    except Exception:
        return None
    return None


def release_cuda_memory(log_path: Path | str | None = None) -> int:
    """Best-effort release of Python garbage and PyTorch CUDA cached memory.

    Import-clean and defensive:
    - Never imports ``torch`` eagerly; if ``torch`` is not already in
      ``sys.modules``, only ``gc.collect()`` runs and ``0`` is returned.
    - If ``torch`` is imported but CUDA is unavailable or uninitialized, only
      ``gc.collect()`` runs and ``0`` is returned (never initializes CUDA).
    - Never raises under any failure mode; logs honestly (including
      ``released 0 MiB`` when unmeasurable or nothing was freed).

    Returns the measured released CUDA memory in MiB (``0`` if unavailable or
    not measurable).
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        gc.collect()
        _safe_append_log(log_path, "[vram] released 0 MiB (torch not imported)")
        return 0

    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        gc.collect()
        _safe_append_log(log_path, "[vram] released 0 MiB (torch.cuda unavailable)")
        return 0

    try:
        is_available_fn = getattr(cuda, "is_available", None)
        cuda_available = bool(is_available_fn()) if callable(is_available_fn) else False
    except Exception:
        cuda_available = False

    if not cuda_available:
        gc.collect()
        _safe_append_log(log_path, "[vram] released 0 MiB (CUDA unavailable)")
        return 0

    try:
        is_init_fn = getattr(cuda, "is_initialized", None)
        if callable(is_init_fn) and not bool(is_init_fn()):
            gc.collect()
            _safe_append_log(log_path, "[vram] released 0 MiB (CUDA not initialized)")
            return 0
    except Exception:
        pass

    before_bytes = _read_cuda_reserved_bytes(cuda)
    gc.collect()

    for op_name in ("synchronize", "empty_cache", "ipc_collect"):
        op = getattr(cuda, op_name, None)
        if callable(op):
            try:
                op()
            except Exception:
                pass

    after_bytes = _read_cuda_reserved_bytes(cuda)
    if before_bytes is not None and after_bytes is not None:
        released_mib = max(0, (before_bytes - after_bytes) // (1024 * 1024))
        before_mib = before_bytes // (1024 * 1024)
        after_mib = after_bytes // (1024 * 1024)
        _safe_append_log(
            log_path,
            f"[vram] released {released_mib} MiB (reserved {before_mib} -> {after_mib} MiB)",
        )
        return released_mib

    _safe_append_log(log_path, "[vram] released 0 MiB (CUDA memory not measurable)")
    return 0


def peak_rss_mib() -> float:
    """Process peak resident set size in MiB (``ru_maxrss`` is KiB on Linux, bytes on macOS)."""
    import resource

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 2)


def release_mlx_memory(log_path: Path | str | None = None) -> int:
    """Best-effort release of the MLX Metal buffer cache.

    Import-clean: only acts if ``mlx.core`` is already in ``sys.modules``; never raises.
    Returns the measured released cache memory in MiB (``0`` if unavailable).
    """
    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is None:
        _safe_append_log(log_path, "[mlx] released 0 MiB (mlx not imported)")
        return 0
    try:
        before = int(mx.get_cache_memory())
        mx.clear_cache()
        after = int(mx.get_cache_memory())
    except Exception:
        _safe_append_log(log_path, "[mlx] released 0 MiB (MLX cache not measurable)")
        return 0
    released_mib = max(0, (before - after) // (1024 * 1024))
    _safe_append_log(log_path, f"[mlx] released {released_mib} MiB of Metal buffer cache")
    return released_mib


def mlx_peak_memory_mib() -> float | None:
    """Return MLX peak (unified) memory in MiB if ``mlx.core`` is loaded, else ``None``."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return None
    try:
        return round(int(mx.get_peak_memory()) / (1024 * 1024), 2)
    except Exception:
        return None
