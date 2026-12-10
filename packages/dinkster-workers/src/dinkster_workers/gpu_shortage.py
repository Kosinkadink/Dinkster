"""A worker that is short of accelerator memory asks its engine for more.

A process that has created a CUDA context holds several hundred MiB of
device memory until it exits, whatever its allocator frees. The engine can
give that memory back only by stopping the process, so a worker whose own
and its peers' caches are already empty asks the engine to stop the other
idle workers; each one starts again on its next call.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

_request: Callable[[float], int] | None = None


def cuda_initialized() -> bool:
    """Whether this process holds a CUDA context. Never imports torch."""
    torch = sys.modules.get("torch")
    try:
        return torch is not None and bool(torch.cuda.is_initialized())
    except Exception:  # noqa: BLE001 - a torch without CUDA support holds no context
        return False


def install(request: Callable[[float], int] | None) -> Callable[[float], int] | None:
    """Set this process's route to its engine and return the previous one."""
    global _request  # noqa: PLW0603 - one engine conversation serves the process
    previous, _request = _request, request
    return previous


def stop_idle_gpu_workers(timeout: float = 30.0) -> int:
    """Ask the engine to stop the other idle workers that hold a CUDA context.

    Returns how many it stopped, 0 outside a worker or when the engine did
    not answer within ``timeout`` seconds. Blocks the calling thread, so it
    answers 0 at once on the thread that serves the engine conversation.
    """
    request = _request
    return 0 if request is None else request(timeout)
