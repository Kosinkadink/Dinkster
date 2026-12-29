"""Inference policy failures must not leave a usable static CUDA runtime."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from dinkster_inference_wire import process


def test_worker_bootstraps_with_only_the_inference_allocator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster_workers.aimdo_bootstrap import bootstrap_aimdo

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    control = SimpleNamespace(init=lambda **kwargs: True, lib=SimpleNamespace())

    def import_module(name: str) -> Any:
        if name == "dinkster_aimdo.control":
            return control
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(importlib, "import_module", import_module)
    assert bootstrap_aimdo(True, simple_vram_headroom=1234) == (True, 1234)
    assert "torch" not in sys.modules


@pytest.mark.parametrize(
    ("device", "arm", "failure", "preimported"),
    [
        ("cpu", "off", "missing", False),
        ("other", "off", "missing", False),
        ("cuda", "off", None, False),
        ("cuda", "auto", "runtime-import", False),
        ("cuda", "auto", "missing", False),
        ("cuda", "on", "false", False),
        ("cuda", "auto", "raises", False),
        ("cuda", "auto", None, False),
        ("cuda", "on", None, True),
        ("cuda", None, None, True),
    ],
)
def test_inference_requires_dynamic_cuda_and_retries_failed_setup(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    arm: str | None,
    failure: str | None,
    preimported: bool,
) -> None:
    monkeypatch.setenv("DINKSTER_ACCELERATOR", "auto")
    if arm is None:
        monkeypatch.delenv("COMFY_AIMDO_ARM", raising=False)
    else:
        monkeypatch.setenv("COMFY_AIMDO_ARM", arm)
    available = SimpleNamespace(is_available=lambda: device != "cpu")
    args = SimpleNamespace(cpu=False)
    memory = SimpleNamespace(aimdo_enabled=False)
    static, dynamic = object(), object()
    patcher = SimpleNamespace(CoreModelPatcher=static, ModelPatcherDynamic=dynamic)
    management = ModuleType("dinkster_inference.model_management")
    management.is_nvidia = lambda: device == "cuda"  # type: ignore[attr-defined]
    management.get_all_torch_devices = lambda: (  # type: ignore[attr-defined]
        SimpleNamespace(index=1),
        SimpleNamespace(index=3),
    )
    name = management.__name__
    if preimported:
        monkeypatch.setitem(sys.modules, name, management)
    else:
        monkeypatch.delitem(sys.modules, name, raising=False)
    initialized: list[tuple[int, ...]] = []

    def init_devices(indices: Any) -> bool:
        initialized.append(tuple(indices))
        if failure == "raises":
            raise OSError("device unavailable")
        return failure != "false"

    modules = {
        "torch": SimpleNamespace(
            cuda=available, xpu=available, backends=SimpleNamespace(mps=available)
        ),
        "dinkster_inference.cli_args": SimpleNamespace(args=args),
        name: management,
        "dinkster_inference.memory_management": memory,
        "dinkster_inference.model_patcher": patcher,
        "dinkster_aimdo.control": SimpleNamespace(init_devices=init_devices),
    }

    def import_module(name: str) -> Any:
        if name == "dinkster_aimdo.control" and failure == "missing":
            raise ModuleNotFoundError("dinkster_aimdo.control")
        if name == management.__name__:
            if failure == "runtime-import":
                raise ModuleNotFoundError(name="dinkster_aimdo.host_buffer")
            monkeypatch.setitem(sys.modules, name, management)
        return modules[name]

    monkeypatch.setattr(importlib, "import_module", import_module)
    if device == "cuda" and (arm == "off" or failure is not None):
        # A first failure imports model_management. A second call must still
        # refuse rather than treating that import as successful initialization.
        for _ in range(2):
            with pytest.raises(
                RuntimeError, match="requires (AIMDO dynamic memory|dinkster-aimdo)"
            ):
                process.initialize_inference_process()
            assert not memory.aimdo_enabled
            assert patcher.CoreModelPatcher is static
        failure = None
        monkeypatch.setenv("COMFY_AIMDO_ARM", "auto")
    process.initialize_inference_process()
    if device == "cuda":
        assert memory.aimdo_enabled
        assert patcher.CoreModelPatcher is dynamic
        assert initialized[-1] == (1, 3)
        count = len(initialized)
        process.initialize_inference_process()
        assert len(initialized) == count
    else:
        assert not initialized
        assert not memory.aimdo_enabled
        assert patcher.CoreModelPatcher is static
        assert args.cpu is (device == "cpu")
