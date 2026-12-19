from __future__ import annotations

import sys
from collections.abc import Iterable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from dinkster_inference_wire.process import initialize_inference_process
from dinkster_workers import host


@pytest.mark.parametrize(
    ("policy", "available"), [("off", True), ("auto", False), ("auto", True), ("on", True)]
)
def test_worker_selects_dynamic_weights_only_after_device_setup(
    monkeypatch: pytest.MonkeyPatch, policy: str, available: bool
) -> None:
    devices: list[int] = []

    def init_devices(indices: Iterable[int]) -> bool:
        devices.extend(indices)
        return available

    args = SimpleNamespace(cpu=False, highvram=False, gpu_only=False, novram=False)
    memory = SimpleNamespace(aimdo_enabled=False)
    static, dynamic = object(), object()
    patcher = SimpleNamespace(CoreModelPatcher=static, ModelPatcherDynamic=dynamic)
    modules = {
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        "dinkster_inference.cli_args": SimpleNamespace(args=args),
        "dinkster_inference.model_management": SimpleNamespace(
            is_nvidia=lambda: True,
            get_all_torch_devices=lambda: [SimpleNamespace(index=i) for i in (0, 1)],
        ),
        "dinkster_inference.memory_management": memory,
        "dinkster_inference.model_patcher": patcher,
        "comfy_aimdo.control": SimpleNamespace(init_devices=init_devices),
    }
    monkeypatch.setenv("COMFY_AIMDO_ARM", policy)
    monkeypatch.setenv("DINKSTER_ACCELERATOR", "cuda")
    monkeypatch.delitem(sys.modules, "dinkster_inference.model_management", raising=False)
    monkeypatch.setattr(
        "dinkster_inference_wire.process.importlib",
        SimpleNamespace(import_module=modules.__getitem__),
    )
    initialize_inference_process()
    enabled = policy != "off" and available
    assert devices == ([] if policy == "off" else [0, 1])
    assert memory.aimdo_enabled is enabled
    assert patcher.CoreModelPatcher is (dynamic if enabled else static)


def test_reservation_release_restores_live_aimdo_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    control = Mock()
    monkeypatch.setitem(sys.modules, "comfy_aimdo.control", control)
    monkeypatch.setattr(host, "_accelerator_headroom_base", 0)
    monkeypatch.setattr(host, "_aimdo_headroom_enabled", True)
    monkeypatch.delenv("DINKSTER_ACCELERATOR_HEADROOM_BYTES", raising=False)
    host._handle_aimdo_headroom(3 << 30, 1 << 30)
    host._handle_aimdo_headroom(0, 1 << 30)
    reserved, released = control.set_simple_vram_headroom.call_args_list
    assert reserved.args[0] - released.args[0] == 3 << 30
