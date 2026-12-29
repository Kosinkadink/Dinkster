"""Lazy device-policy initialization for the process-owned inference runtime."""

from __future__ import annotations

import importlib
import inspect
import os
import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from functools import wraps
from typing import Any, cast

from dinkster_memory import DEFAULT_INFERENCE_RESERVE_BYTES
from dinkster_schema import Node

_initialization_lock = threading.Lock()


def inference_mode() -> Any:
    """Enter the caller's inference boundary without requiring Torch at import time."""
    try:
        torch = importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return nullcontext()
    mode = cast("dict[str, object]", vars(torch)).get("inference_mode")
    return mode() if callable(mode) else nullcontext()


def _inference_execute(method: Any) -> Any:
    @wraps(method)
    def execute(cls: type[Node], *args: Any, **inputs: Any) -> Any:
        with inference_mode():
            return method(cls, *args, **inputs)

    cast("Any", execute)._dinkster_inference_boundary = True
    return execute


def inference_nodes(nodes: tuple[type[Node], ...]) -> tuple[type[Node], ...]:
    """Scope synchronous inference bodies; async graph orchestration stays outside.

    Apply at a pack's node export. Torch mode is thread-local, so it must not
    span an await or encompass ordinary gradient-capable nodes in other packs.
    """
    for node in nodes:
        method = node.execute
        if inspect.iscoroutinefunction(method) or getattr(
            method, "_dinkster_inference_boundary", False
        ):
            continue
        cast("Any", node).execute = classmethod(_inference_execute(method.__func__))
    return nodes


def _capture_worker_call(fn: Any) -> Any:
    """Capture at submission, then restore the persistent worker even on failure."""
    torch = importlib.import_module("torch")
    inference = torch.is_inference_mode_enabled()
    grad = torch.is_grad_enabled()

    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            with torch.inference_mode(inference), torch.set_grad_enabled(grad):
                return fn(*args, **kwargs)
        finally:
            # A retained traceback must not own the submitted tensors.
            del args, kwargs

    return run


@contextmanager
def _managed_weight_placement() -> Generator[None]:
    """Keep inference weight copies mutation-tracked without changing explicit grad use."""
    torch = importlib.import_module("torch")
    if torch.is_grad_enabled():
        yield
    else:
        with torch.inference_mode(False), torch.no_grad():
            yield


def _extra_reserved_memory() -> int | float:
    """Read the live physical base, excluding working and other jobs' reserves."""
    base = os.environ.get("DINKSTER_ACCELERATOR_HEADROOM_BYTES")
    if base is not None:
        return int(base)
    management = importlib.import_module("dinkster_inference.model_management")
    return cast("int | float", management.EXTRA_RESERVED_VRAM)


def _minimum_inference_memory() -> int | float:
    management = importlib.import_module("dinkster_inference.model_management")
    return DEFAULT_INFERENCE_RESERVE_BYTES + cast("int | float", management.extra_reserved_memory())


def initialize_inference_process() -> None:
    """Select device policy before the runtime's first device probe.

    NVIDIA inference requires dynamic residency. Other devices keep their
    device-specific policy. Importing this helper does not load Torch or inference.
    """
    with _initialization_lock:
        cli_args = importlib.import_module("dinkster_inference.cli_args")
        if sys.modules.get("dinkster_inference.model_management") is None:
            torch = importlib.import_module("torch")
            if os.environ.get("DINKSTER_ACCELERATOR", "auto") == "cpu" or not (
                torch.cuda.is_available()
                or torch.xpu.is_available()
                or torch.backends.mps.is_available()
            ):
                cli_args.args.cpu = True
        try:
            management = importlib.import_module("dinkster_inference.model_management")
        except ModuleNotFoundError as exc:
            if exc.name is None or not exc.name.startswith("dinkster_aimdo"):
                raise
            raise RuntimeError(
                "The inference runtime requires dinkster-aimdo; install a working "
                "dinkster-aimdo package before starting inference."
            ) from exc
        cast("Any", management).capture_worker_call = _capture_worker_call
        cast("Any", management).managed_weight_placement = _managed_weight_placement
        if cli_args.args.cpu or not management.is_nvidia():
            return
        cast("Any", management).extra_reserved_memory = _extra_reserved_memory
        cast("Any", management).minimum_inference_memory = _minimum_inference_memory
        memory = cast("Any", importlib.import_module("dinkster_inference.memory_management"))
        if memory.aimdo_enabled:
            return
        if os.environ.get("COMFY_AIMDO_ARM") == "off":
            raise RuntimeError(
                "NVIDIA inference requires AIMDO dynamic memory; worker bootstrap "
                "was disabled or failed. Restart with a working dinkster-aimdo installation."
            )
        # The worker bootstraps Aimdo before Torch, but only the inference
        # process knows which CUDA devices are visible after device selection.
        try:
            control = importlib.import_module("dinkster_aimdo.control")
            initialized = control.init_devices(
                device.index for device in management.get_all_torch_devices()
            )
        except Exception as exc:
            raise RuntimeError(
                "NVIDIA inference requires AIMDO dynamic memory; device setup failed. "
                "Check the dinkster-aimdo installation and worker bootstrap."
            ) from exc
        if not initialized:
            raise RuntimeError(
                "NVIDIA inference requires AIMDO dynamic memory; device setup failed. "
                "Check the dinkster-aimdo installation and worker bootstrap."
            )
        patcher = cast("Any", importlib.import_module("dinkster_inference.model_patcher"))
        patcher.CoreModelPatcher = patcher.ModelPatcherDynamic
        memory.aimdo_enabled = True


__all__ = ["inference_mode", "inference_nodes", "initialize_inference_process"]
