"""Inference policy failures must not leave a usable static CUDA runtime."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
from dinkster_inference_wire import process


@pytest.mark.parametrize("entry", ["host", "service"])
@pytest.mark.parametrize(
    "forwarded",
    [
        [],
        [
            "--bf16-unet",
            "--use-ck-attention",
            "--disable-xformers",
            "--disable-comfy-compiler",
            "--disable-cuda-graphs",
            "--deterministic",
            "--force-non-blocking",
            "--async-offload",
            "2",
        ],
    ],
)
def test_worker_entry_parses_only_forwarded_inference_arguments(
    tmp_path: Path, entry: str, forwarded: list[str]
) -> None:
    pytest.importorskip("dinkster_inference")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio, json, os, sys
from pathlib import Path
from dinkster_protocol import Invocation
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import GroupIsolatedWorker, RemoteWorker
from dinkster_workers.service import READY_LINE_PREFIX
entry, forwarded, directory = sys.argv[1], json.loads(sys.argv[2]), Path(sys.argv[3])
names = ('bf16_unet', 'use_ck_attention', 'disable_xformers', 'disable_comfy_compiler',
         'disable_cuda_graphs', 'deterministic', 'force_non_blocking')
manifest = directory / 'dinkster-pack.toml'
manifest.write_text('[pack]\\nname="policy"\\nrequires=["dinkster-inference"]\\n'
                    '[pack.entry]\\nnodes="policy_pack:NODES"\\n')
(directory / 'policy_pack.py').write_text('''
import json, os, sys
from dinkster_schema import Node, NodeSchema, Output, TypeExpr
class Probe(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type='policy.probe',
                          body=(Output('value', TypeExpr.concrete('STRING')),))
    @classmethod
    def execute(cls):
        ready = 'dinkster_inference.model_management' in sys.modules
        from dinkster_inference_wire.process import initialize_inference_process
        initialize_inference_process()
        import torch
        assert torch.cuda.device_count() == 0 and not torch.cuda.is_available()
        from dinkster_inference import cli_args, model_management
        return cls.outputs(value=json.dumps(dict(vars(cli_args.args),
            ready=ready, argv=sys.argv[1:], cpu_mode=model_management.cpu_mode(),
            standalone_reserve=model_management.EXTRA_RESERVED_VRAM,
            extra_reserved=model_management.extra_reserved_memory(),
            minimum_inference=model_management.minimum_inference_memory(),
            headroom=os.environ.get('DINKSTER_ACCELERATOR_HEADROOM_BYTES')), default=list))
NODES = (Probe,)
''')
async def run():
    registry = TypeRegistry()
    register_core_types(registry)
    group = service = worker = None
    try:
        if entry == 'host':
            group = GroupIsolatedWorker('shared', (manifest,), registry, aimdo_arm='off',
                reserve_vram=536870912, comfy_args=tuple(forwarded),
                extra_env={'PYTHONPATH': os.environ.get('PYTHONPATH', '')})
            await group.start()
            worker = group.members['policy']
        else:
            service = await asyncio.create_subprocess_exec(sys.executable, '-m',
                'dinkster_workers.service', '--listen', '127.0.0.1:0', '--manifest', str(manifest),
                '--comfy-args-json', json.dumps(forwarded), stdout=asyncio.subprocess.PIPE,
                env=dict(os.environ, DINKSTER_REMOTE_TOKEN='local-test-token'))
            line = (await asyncio.wait_for(service.stdout.readline(), 30)).decode()
            assert line.startswith(READY_LINE_PREFIX), line
            _, host, port = line[len(READY_LINE_PREFIX):].strip().split(':')
            worker = RemoteWorker(host, int(port), 'local-test-token', registry, name='policy')
            await worker.start()
        result = await worker.invoke(Invocation('probe', 'probe', 'policy.probe', {},
                                               worker.schemas['policy.probe']))
        assert result.error is None, result.error
        observed = json.loads(result.outputs['value'].resolve())
        actual = {name: observed[name] for name in names}
        assert actual == dict.fromkeys(names, bool(forwarded)), observed
        assert observed['async_offload'] == (2 if forwarded else None), observed
        assert observed['reserve_vram'] is None, observed
        assert observed['argv'] == forwarded and observed['cpu_mode'], observed
        assert observed['extra_reserved'] == observed['standalone_reserve'], observed
        assert observed['minimum_inference'] == observed['standalone_reserve'] + 0.8 * 1024**3
        if entry == 'host':
            assert observed['ready'], observed
            assert observed['headroom'] == '536870912', observed
    finally:
        if group is not None:
            await group.close()
        elif worker is not None:
            await worker.close()
        if service is not None and service.returncode is None:
            service.terminate()
            await asyncio.wait_for(service.wait(), 10)
asyncio.run(run())
""",
            entry,
            json.dumps(forwarded),
            str(tmp_path),
        ],
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "-1" if os.name == "nt" else "",
            "DINKSTER_ACCELERATOR": "cpu",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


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
    management.EXTRA_RESERVED_VRAM = 400 * 1024**2  # type: ignore[attr-defined]
    management.extra_reserved_memory = lambda: 400 * 1024**2  # type: ignore[attr-defined]
    management.minimum_inference_memory = (  # type: ignore[attr-defined]
        lambda: 400 * 1024**2 + 0.8 * 1024**3
    )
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
    for base in (15803796685, 17, 0, None):
        if base is None:
            monkeypatch.delenv("DINKSTER_ACCELERATOR_HEADROOM_BYTES", raising=False)
        else:
            monkeypatch.setenv("DINKSTER_ACCELERATOR_HEADROOM_BYTES", str(base))
        expected = base if device == "cuda" and base is not None else 400 * 1024**2
        runtime = cast("Any", management)
        assert runtime.extra_reserved_memory() == expected
        working = 858993459 if device == "cuda" else 0.8 * 1024**3
        assert runtime.minimum_inference_memory() == expected + working


@pytest.mark.parametrize(
    ("inference", "grad"), [(False, True), (False, False), (True, False), (True, True)]
)
def test_managed_weight_placement_tracks_inference_copies_and_preserves_explicit_grad(
    inference: bool, grad: bool
) -> None:
    torch = cast("Any", pytest.importorskip("torch"))
    process.initialize_inference_process()
    management = cast("Any", importlib.import_module("dinkster_inference.model_management"))
    source = torch.tensor([2.0, -5.0], requires_grad=True)

    def modes() -> tuple[bool, bool]:
        return torch.is_inference_mode_enabled(), torch.is_grad_enabled()

    def copy_weight(fail: bool = False) -> Any:
        assert modes() == ((inference, grad) if grad else (False, False))
        weight = source.to(dtype=torch.float64, copy=True)
        if fail:
            raise RuntimeError("placement failed")
        return weight

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker_modes = pool.submit(modes).result(timeout=10)
        with torch.inference_mode(inference), torch.set_grad_enabled(grad):
            with management.managed_weight_placement():
                copy = management.capture_worker_call(copy_weight)
            assert modes() == (inference, grad)
            weight = pool.submit(copy).result(timeout=10)
            with pytest.raises(RuntimeError, match="placement failed"):
                with management.managed_weight_placement():
                    raise RuntimeError("placement failed")
            assert modes() == (inference, grad)
            with pytest.raises(RuntimeError, match="placement failed"):
                pool.submit(copy, True).result(timeout=10)
            assert modes() == (inference, grad)
        assert pool.submit(modes).result(timeout=10) == worker_modes
    assert torch.is_inference(weight) is (inference and grad)
    if not torch.is_inference(weight):
        version = weight._version
        with torch.no_grad():
            weight.add_(3)
        assert weight._version == version + 1
    if grad and not inference:
        weight.sum().backward()
        torch.testing.assert_close(source.grad, torch.ones_like(source), rtol=0, atol=0)
    else:
        assert weight.grad_fn is None and source.grad is None


@pytest.mark.parametrize("keyword", [False, True])
def test_retained_worker_error_releases_call_arguments(keyword: bool) -> None:
    torch = cast("Any", pytest.importorskip("torch"))
    process.initialize_inference_process()
    management = cast("Any", importlib.import_module("dinkster_inference.model_management"))
    tensor = torch.ones(1)
    reference = weakref.ref(tensor)

    def fail(payload: Any) -> None:
        try:
            raise RuntimeError("evaluation failed")
        finally:
            del payload

    call = management.capture_worker_call(fail)
    try:
        if keyword:
            call(payload=tensor)
        else:
            call(tensor)
    except RuntimeError as error:
        retained = error
    else:
        pytest.fail("worker call did not raise")
    del tensor
    assert str(retained) == "evaluation failed"
    assert "fail" in [frame.name for frame in traceback.extract_tb(retained.__traceback__)]
    assert reference() is None
