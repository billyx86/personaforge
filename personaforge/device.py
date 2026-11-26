"""Backend resolution helper with auto CUDA VRAM threshold check and CPU fallback.

Import-clean: never imports ``torch`` or any ML stack library at module import time.
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any

VALID_BACKENDS: frozenset[str] = frozenset({"auto", "cuda", "cpu"})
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
    log_path: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve execution backend (``'cuda'`` or ``'cpu'``) with free-VRAM threshold check.

    Logic:
    - ``explicit == 'cpu'``: always returns ``'cpu'`` (never probes CUDA, never raises).
    - ``explicit == 'cuda'``: requires CUDA availability; raises ``RuntimeError`` if unavailable.
    - ``explicit == 'auto'``: chooses ``'cuda'`` iff ``cuda_available`` is True AND
      ``free_mib >= min_free_mib``; otherwise falls back cleanly to ``'cpu'`` without raising.

    Returns ``{'backend': 'cuda'|'cpu', 'free_mib': int|None, 'reason': str}``.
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
    if not is_cuda:
        result = {
            "backend": "cpu",
            "free_mib": None,
            "reason": "auto: CUDA unavailable; falling back to CPU",
        }
        _append_log(log_path, f"[device] backend=cpu ({result['reason']})")
        return result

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
            f"(need >= {min_free_mib} MiB); falling back to CPU"
        )
    else:
        reason = (
            f"auto: CUDA gpu_id={gpu_id} has only {detected_free} MiB free "
            f"(< {min_free_mib} MiB threshold); falling back to CPU"
        )
    result = {
        "backend": "cpu",
        "free_mib": detected_free,
        "reason": reason,
    }
    _append_log(log_path, f"[device] backend=cpu ({result['reason']})")
    return result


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
