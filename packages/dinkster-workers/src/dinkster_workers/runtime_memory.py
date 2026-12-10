"""Share accelerator memory with other processes through dinkster-runtime.

A worker started with ``DK_MEMORY_LEDGER_SHM`` naming a shared ledger and with
aimdo off hands the memory decisions of ``dinkster_inference`` to
dinkster-runtime: weights that do not fit are streamed, a job that is short
asks the other processes on the ledger, and between jobs this worker answers
theirs. When the other processes could not give enough, the engine is asked
to stop the idle workers that hold a CUDA context.

The pack imports ``dinkster_inference``, so nothing is installed until a job
arrives after that import. A worker whose environment has no
``dinkster_runtime`` keeps the memory management it already had.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from typing import Any

from . import gpu_shortage

log = logging.getLogger("dinkster.workers.runtime_memory")

LEDGER_ENV = "DK_MEMORY_LEDGER_SHM"

_governor: Any = None
_unavailable = False
_jobs = 0


def _install() -> Any:
    global _unavailable  # noqa: PLW0603 - one attempt serves the process
    if _unavailable or not os.environ.get(LEDGER_ENV) or os.environ.get("COMFY_AIMDO_ARM") != "off":
        return None
    management: Any = sys.modules.get("dinkster_inference.model_management")
    if management is None:
        return None
    try:
        if (
            not hasattr(management, "register_external_cuda_governor")
            or management.get_torch_device().type != "cuda"
        ):
            _unavailable = True
            return None
        runtime: Any = importlib.import_module("dinkster_runtime")
        streamer: Any = importlib.import_module("dinkster_runtime.pytorch_streamer")
        torch: Any = sys.modules["torch"]
        device = management.get_torch_device()
        total_bytes: int = torch.cuda.get_device_properties(device).total_memory
        governor: Any = streamer.install_governor(
            runtime.DinksterBackend(budget_gib=total_bytes / 2**30),
            when_still_short=gpu_shortage.stop_idle_gpu_workers,
        )
    except Exception:  # noqa: BLE001 - the worker keeps its own memory management
        _unavailable = True
        log.warning(
            "%s is set but dinkster-runtime memory sharing could not start; "
            "this worker manages accelerator memory alone",
            LEDGER_ENV,
            exc_info=True,
        )
        return None
    log.info("accelerator memory is shared through the dinkster-runtime ledger")
    return governor


def job_started() -> None:
    """Keep this worker's models until the matching ``job_finished``."""
    global _governor, _jobs  # noqa: PLW0603 - one governor serves the process
    _jobs += 1
    if _governor is None:
        _governor = _install()
    if _governor is not None and _jobs == 1:
        _governor.set_idle(False)


def job_finished() -> None:
    """Let other processes ask for this worker's memory once no job runs."""
    global _jobs  # noqa: PLW0603
    _jobs -= 1
    if _governor is not None and _jobs == 0:
        _governor.set_idle(True)
