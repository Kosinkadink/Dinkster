"""Managed workers apply forwarded policy without changing other device reserves."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
arguments = forwarded.copy()
if forwarded:
    mapping = directory / 'model paths.yaml'
    mapping.write_text('desktop:\\n  checkpoints: checkpoints/\\n')
    arguments[1:1] = ['--extra-model-paths-config', str(mapping),
                      '--extra-model-paths-config=' + str(mapping)]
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
                reserve_vram=536870912, comfy_args=tuple(arguments),
                extra_env={'PYTHONPATH': os.environ.get('PYTHONPATH', '')})
            await group.start()
            worker = group.members['policy']
        else:
            service = await asyncio.create_subprocess_exec(sys.executable, '-m',
                'dinkster_workers.service', '--listen', '127.0.0.1:0', '--manifest', str(manifest),
                '--comfy-args-json', json.dumps(arguments), stdout=asyncio.subprocess.PIPE,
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


@pytest.mark.parametrize("device", ["cpu", "other", "cuda"])
@pytest.mark.parametrize("preimported", [False, True])
def test_managed_headroom_tracks_physical_base_without_changing_other_devices(
    monkeypatch: pytest.MonkeyPatch, device: str, preimported: bool
) -> None:
    monkeypatch.setenv("DINKSTER_ACCELERATOR", "auto")
    monkeypatch.setenv("COMFY_AIMDO_ARM", "off")
    reserve = 400 * 1024**2
    management = SimpleNamespace(
        EXTRA_RESERVED_VRAM=reserve,
        extra_reserved_memory=lambda: reserve,
        minimum_inference_memory=lambda: reserve + 0.8 * 1024**3,
        is_nvidia=lambda: device == "cuda",
    )
    name = "dinkster_inference.model_management"
    if preimported:
        monkeypatch.setitem(sys.modules, name, management)
    else:
        monkeypatch.delitem(sys.modules, name, raising=False)
    args = SimpleNamespace(cpu=device == "cpu")
    available = SimpleNamespace(is_available=lambda: device != "cpu")
    modules = {
        "torch": SimpleNamespace(
            cuda=available, xpu=available, backends=SimpleNamespace(mps=available)
        ),
        "dinkster_inference.cli_args": SimpleNamespace(args=args),
        name: management,
    }

    def import_module(module: str) -> Any:
        if module == name:
            monkeypatch.setitem(sys.modules, name, management)
        return modules[module]

    monkeypatch.setattr(importlib, "import_module", import_module)
    process.initialize_inference_process()
    for base in (15803796685, 17, 0, None):
        if base is None:
            monkeypatch.delenv("DINKSTER_ACCELERATOR_HEADROOM_BYTES", raising=False)
        else:
            monkeypatch.setenv("DINKSTER_ACCELERATOR_HEADROOM_BYTES", str(base))
        expected = base if device == "cuda" and base is not None else reserve
        assert management.extra_reserved_memory() == expected
        working = 858993459 if device == "cuda" else 0.8 * 1024**3
        assert management.minimum_inference_memory() == expected + working
        process.initialize_inference_process()
