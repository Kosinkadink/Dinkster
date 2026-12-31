"""Independent signed selections use the real offline producer and installer."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest
from dinkster_store import object_path
from dinkster_supervisor.environment_artifacts import acquire, discover, runtime_inputs
from dinkster_supervisor.environment_channels import write_channel
from dinkster_supervisor.environment_generations import build_generation
from dinkster_supervisor.environment_state import EnvironmentError, interpreter
from dinkster_supervisor.environment_tools import acquire_tools

from tests.fixtures.environments.build import (
    artifact,
    build_base,
    canonical_json,
    channel_json,
    standalone_tree,
    wheel,
)

pytestmark = pytest.mark.usefixtures("signed_channels")


@pytest.fixture
def components(tmp_path, monkeypatch):
    mirror, store, scratch = (tmp_path / name for name in ("mirror", "store", "scratch"))
    scratch.mkdir()
    base = build_base(mirror, scratch, "fixture-cpu")
    release = scratch / "release"
    release.mkdir()
    engine_wheel = wheel(release, "fixture_engine", "0.4.0", 41)
    with zipfile.ZipFile(engine_wheel, "a") as archive:
        archive.writestr("dinkster_schema/__init__.py", "")
        archive.writestr("dinkster_schema/wire.py", "SCHEMA_WIRE_VERSION = 3\n")

    def editor(version):
        compiler = wheel(
            scratch,
            "dinkster_workflow",
            version,
            int(version[-1]),
            requirements=("fixture-engine>=0.4,<0.5",),
        )
        frontend = wheel(scratch, "dinkster_frontend", version, int(version[-1]))
        manifest = {
            "format": "dinkster.frontend/1",
            "repository": "Kosinkadink/Dinkster-Frontend",
            "version": version,
            "engineApi": {"min": 2, "max": 4},
        }
        with zipfile.ZipFile(frontend, "a") as archive:
            archive.writestr("dinkster_frontend/__init__.py", "")
            archive.writestr("dinkster_frontend/manifest.json", json.dumps(manifest))
            archive.writestr("dinkster_frontend/static/index.html", version)
        references = []
        for path in (frontend, compiler):
            row = {
                **artifact(path.name, path.read_bytes()),
                "version": version,
                "url": "https://files.pythonhosted.org/packages/" + path.name,
            }
            cached = object_path(store / "wheels", "sha256:" + row["sha256"]) / path.name
            cached.parent.mkdir(parents=True)
            cached.write_bytes(path.read_bytes())
            references.append(row)
        references[0]["engineApi"] = manifest["engineApi"]
        return references

    original, updated = editor("0.1.1"), editor("0.1.2")
    locked_compiler = {
        **original[1],
        "filename": original[1]["name"],
        "name": "dinkster-workflow",
        "index": "https://pypi.org/simple",
    }
    constraints = (
        f"fixture-base==1.0 --hash=sha256:{base['wheels'][0]['sha256']}\n"
        "fixture-engine==0.4.0 --hash=sha256:"
        f"{hashlib.sha256(engine_wheel.read_bytes()).hexdigest()}\n"
    )
    (release / "constraints.txt").write_text(constraints)
    engine = {
        "format": "dinkster.engine/1",
        "repository": "Kosinkadink/Dinkster",
        "tag": "v0.4.0",
        "version": "0.4.0",
        "commit": "d" * 40,
        "schemaApi": 3,
        "workerProtocol": base["workerProtocol"],
        "frontend": original[0],
        "dependencies": {
            base["variant"]: {
                "base": base["id"],
                "wheels": [
                    *(
                        {
                            key: row[key]
                            for key in (
                                "name",
                                "version",
                                "filename",
                                "sha256",
                                "size",
                                "index",
                                "url",
                            )
                        }
                        for row in base["wheels"]
                    ),
                    locked_compiler,
                ],
            }
        },
        "artifacts": [artifact(path.name, path.read_bytes()) for path in release.iterdir()],
    }
    engine_bytes = canonical_json(engine)
    engine_id = "sha256:" + hashlib.sha256(engine_bytes).hexdigest()
    (release / "release-manifest.json").write_bytes(engine_bytes)
    engine_dir = mirror / "engine" / engine_id[7:]
    engine_dir.mkdir(parents=True)
    for path in release.iterdir():
        (engine_dir / path.name).write_bytes(path.read_bytes())
    base_path = mirror / "base" / base["variant"] / base["id"][7:] / "manifest.json"
    initial = write_channel(
        release, [base_path], channel="stable", output_root=mirror, minimum_desktop_version="0.2.0"
    )
    (mirror / "channels/stable.json").write_bytes(channel_json(initial, "stable"))
    (mirror / "channels/nightly.json").write_bytes(channel_json(initial, "nightly"))
    proof = {
        "engineRelease": engine_id,
        "engineVersions": ">=0.4,<0.5",
        "bases": {base["variant"]: base["id"]},
        "frontend": updated[0]["sha256"],
        "compiler": updated[1]["sha256"],
        "toolsVersions": ">=1,<3",
    }

    def refuse_network(*args, **kwargs):
        raise AssertionError("offline rehearsal attempted network access")

    monkeypatch.setattr(socket, "create_connection", refuse_network)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_network)
    monkeypatch.setattr(socket.socket, "connect", refuse_network)
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    return mirror, store, release, base, base_path, engine, initial, updated, proof


def test_editor_compiler_only_installs_and_rebuilds_without_engine_change(components, tmp_path):
    from dinkster_supervisor.environment_history import capture_software
    from dinkster_supervisor.environment_restore_plan import missing_inputs
    from dinkster_supervisor.environment_update import review_update

    mirror, store, release, base, base_path, engine, initial, updated, proof = components
    before = {path.name: path.read_bytes() for path in release.iterdir()}
    first = discover((str(mirror),), "stable")
    acquire(first, base["variant"], store)
    document = write_channel(
        release,
        [base_path],
        channel="stable",
        output_root=mirror,
        minimum_desktop_version="0.2.0",
        frontend=updated[0],
        compiler=updated[1],
        compiler_wheel=object_path(store / "wheels", "sha256:" + updated[1]["sha256"])
        / updated[1]["name"],
        component_compatibility=proof,
    )
    (mirror / "channels/stable.json").write_bytes(channel_json(document, "stable"))
    selected = discover((str(mirror),), "stable")
    assert selected.engine_bytes == first.engine_bytes
    constraints = acquire(selected, base["variant"], store, offline=True)
    assert "dinkster-workflow==0.1.2 --hash=" in constraints.read_text()
    assert "dinkster-workflow==0.1.1" not in constraints.read_text()
    # An obsolete compiler is neither required nor acquired for an exact rebuild.
    for path in (store / "wheels").rglob("dinkster_workflow-0.1.1-*.whl"):
        path.unlink()
    assert all(row["cached"] for row in runtime_inputs(selected, base["variant"], store))
    for number in (1, 2):
        build_generation(
            root=tmp_path / "project",
            number=number,
            store=store,
            base=base["id"],
            engine_version=engine["version"],
            engine_release=selected.channel.engine_release,
            constraints=constraints,
            variant=base["variant"],
            worker_protocol=engine["workerProtocol"],
            artifact_sources={
                "channel": selected.document,
                "engine": list(selected.engine_sources),
                "base": list(selected.base_sources[base["variant"]]),
            },
        )
        installed = tmp_path / "project/builds" / str(number)
        output = subprocess.check_output(
            [
                str(interpreter(installed)),
                "-I",
                "-c",
                "import fixture_engine,dinkster_workflow,importlib.metadata as m; "
                "print(fixture_engine.VALUE,dinkster_workflow.VALUE,"
                "m.version('dinkster-frontend'),m.version('dinkster-workflow'))",
            ],
            text=True,
        )
        assert output.strip() == "41 2 0.1.2 0.1.2"
        receipt = json.loads((installed / "installed-wheels.json").read_bytes())
        compiler = next(
            row for row in receipt["wheels"] if row["filename"].startswith("dinkster_workflow-")
        )
        assert compiler["sha256"] == updated[1]["sha256"]
        assert compiler["registry"] == updated[1]["url"]
        snapshot = capture_software(installed, inspect_wheel_tags=False)
        assert missing_inputs(snapshot, store, offline=True) == []
    root = tmp_path / "project"
    (root / "current").write_text("2\n", encoding="ascii")
    (root / "store").write_text(str(store))
    (root / "environment.json").write_bytes(canonical_json({"channel": "stable"}))
    approvals = []
    for catalog in (selected, first):
        review = review_update(
            root,
            catalog,
            base["variant"],
            (str(mirror),),
            inputs={"retainedLibraries": {}},
            base=base,
            base_id=base["id"],
        )
        rows = {row["kind"]: row for row in cast("list[dict[str, Any]]", review["components"])}
        assert not rows["engine"]["changed"]
        for kind in ("editor", "compiler"):
            assert rows[kind]["current"]["version"] == "0.1.2"
            assert rows[kind]["target"]["version"] == ("0.1.2" if catalog is selected else "0.1.1")
            assert rows[kind]["downgrade"] is (catalog is first)
        approvals.append(review["approval"])
    assert approvals[0] != approvals[1]
    assert {path.name: path.read_bytes() for path in release.iterdir()} == before
    assert (mirror / "channels/nightly.json").read_bytes() == channel_json(initial, "nightly")


def test_explicit_tools_selection_installs_real_helper_without_engine_payloads(
    components, tmp_path, monkeypatch
):
    import blake3
    import filelock
    from dinkster_library import LibraryClient
    from dinkster_supervisor.environment_tools import library_command
    from PIL import Image

    mirror, store, release, base, base_path, engine, initial, updated, proof = components
    root = Path(__file__).resolve().parents[1]
    tree = tmp_path / "helper"
    standalone_tree(tree / "python")
    site = (
        tree
        / "python"
        / (
            "Lib/site-packages"
            if os.name == "nt"
            else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        )
    )
    site.mkdir(parents=True, exist_ok=True)
    for source in (
        root / "packages/dinkster-library/src/dinkster_library",
        root / "packages/dinkster-supervisor/shared/dinkster_store",
        Path(filelock.__file__).parent,
        Path(blake3.__file__).parent,
        Path(Image.__file__).parent,
    ):
        shutil.copytree(source, site / source.name, ignore=shutil.ignore_patterns("__pycache__"))
    libraries = Path(Image.__file__).parents[1] / "pillow.libs"
    if libraries.is_dir():
        shutil.copytree(libraries, site / libraries.name)
    native = tmp_path / "native.zip"
    with zipfile.ZipFile(native, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in tree.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(tree))
    manifest = {
        "format": "dinkster.tools/1",
        "repository": "Kosinkadink/Dinkster",
        "commit": "e" * 40,
        "version": "2.0.0",
        "builtAt": "2026-12-25T00:00:00Z",
        "label": "2026-12-25-2.0.0",
        "artifacts": [
            artifact(f"dinkster-tools-{platform}.zip", native.read_bytes())
            for platform in ("linux-x86_64", "windows-x86_64", "macos-arm64")
        ],
    }
    data = canonical_json(manifest)
    sha = hashlib.sha256(data).hexdigest()
    label = manifest["label"] + "-" + sha[:8]
    publication = mirror / "tools" / label
    publication.mkdir(parents=True)
    (publication / "tools-manifest.json").write_bytes(data)
    for row in manifest["artifacts"]:
        shutil.copyfile(native, publication / row["name"])
    reference = {
        "manifest": str(publication / "tools-manifest.json"),
        "release": str(publication),
        "sha256": sha,
        "label": label,
    }
    proof["tools"] = sha
    document = write_channel(
        release,
        [base_path],
        channel="stable",
        output_root=mirror,
        minimum_desktop_version="0.2.0",
        tools=reference,
        tools_manifest=data,
        component_compatibility=proof,
    )
    (mirror / "channels/stable.json").write_bytes(channel_json(document, "stable"))
    for path in (mirror / "engine").rglob("*"):
        if path.is_file() and path.name != "release-manifest.json":
            path.unlink()
    project = tmp_path / "project"
    ordinary = {"mirrors": [str(mirror)], "channel": "stable"}
    monkeypatch.setattr(sys, "executable", str(interpreter(tree)))
    current = library_command(project, engine, sources=ordinary, expected_tools=reference)
    assert not (site / "dinkster_library/__pycache__").exists()
    assert not project.exists()
    sources = {"mirrors": [str(mirror)], "channel": document}
    with pytest.raises(EnvironmentError, match="update tools first"):
        library_command(project, engine, sources=sources, acquire=False)
    other = tmp_path / "elsewhere/tools" / label
    with pytest.raises(EnvironmentError, match="proposal changed"):
        library_command(
            project,
            engine,
            sources=sources,
            expected_tools={
                **reference,
                "release": str(other),
                "manifest": str(other / "tools-manifest.json"),
            },
        )
    assert not project.exists()
    selected = library_command(project, engine, sources=sources, expected_tools=reference)
    assert selected != current
    assert Path(selected[0]).is_relative_to(project / "tools")
    assert json.loads((project / "library-tools.json").read_bytes())["sha256"] == sha
    assert library_command(project, engine, sources=sources, acquire=False) == selected
    with LibraryClient(project / "library", command=selected) as helper:
        created = helper.call("projects.register", id="film", name="Film")
        assert helper.call("projects.get", id="film") == created
    assert not list((project / "tools").rglob("dinkster_library/__pycache__"))
    assert (mirror / "channels/nightly.json").read_bytes() == channel_json(initial, "nightly")

    # A retained API 1 helper may predate the launcher's prior-publisher binding.
    pointer = project / "library-tools.json"
    before = pointer.read_bytes()
    retained = next((project / "tools").rglob("dinkster_library/client.py"))
    retained.write_bytes(retained.read_bytes().replace(b'"results.sources",', b""))
    assert library_command(project, engine, sources=ordinary, acquire=False) == current
    with pytest.raises(EnvironmentError, match="update tools first"):
        library_command(project, engine, sources=sources, acquire=False)
    with pytest.raises(EnvironmentError, match="lacks capabilities: results.sources"):
        library_command(project, engine, sources=sources)
    assert pointer.read_bytes() == before


@pytest.mark.parametrize(
    "fault",
    [
        "missing-compiler",
        "missing-proof",
        "compiler-version",
        "compiler-hash",
        "frontend-hash",
        "engine-release",
        "engine-range",
        "unbounded-range",
        "base",
        "missing-base",
        "wheel-bytes",
        "compiler-dependency",
        "unsigned",
    ],
)
def test_editor_independence_refuses_unbound_or_incompatible_inputs(components, fault):
    mirror, store, release, base, base_path, engine, initial, updated, proof = components
    selected = discover((str(mirror),), "stable")
    acquire(selected, base["variant"], store)
    document = {
        **initial,
        "frontend": updated[0],
        "compiler": updated[1],
        "componentCompatibility": copy.deepcopy(proof),
    }
    if fault == "missing-compiler":
        del document["compiler"]
    elif fault == "missing-proof":
        del document["componentCompatibility"]
    elif fault == "compiler-version":
        document["compiler"] = {**updated[1], "version": "0.1.3"}
    elif fault in {
        "compiler-hash",
        "frontend-hash",
        "engine-release",
        "engine-range",
        "unbounded-range",
    }:
        field = {
            "compiler-hash": "compiler",
            "frontend-hash": "frontend",
            "engine-release": "engineRelease",
            "engine-range": "engineVersions",
            "unbounded-range": "engineVersions",
        }[fault]
        document["componentCompatibility"][field] = (
            ">=0.5,<0.6"
            if fault == "engine-range"
            else ">=0.4"
            if fault == "unbounded-range"
            else "0" * 64
        )
    elif fault == "base":
        document["componentCompatibility"]["bases"][base["variant"]] = "sha256:" + "0" * 64
    elif fault == "missing-base":
        document["componentCompatibility"]["bases"] = {}
    elif fault == "wheel-bytes":
        for path in (store / "wheels").rglob("dinkster_workflow-0.1.2-*.whl"):
            path.write_bytes(b"corrupt")
    elif fault == "compiler-dependency":
        path = wheel(
            release.parent, "dinkster_workflow", "0.1.2", 2, requirements=("fixture-engine>=0.5",)
        )
        row = {**updated[1], **artifact(path.name, path.read_bytes())}
        cached = object_path(store / "wheels", "sha256:" + row["sha256"]) / path.name
        cached.parent.mkdir(parents=True)
        cached.write_bytes(path.read_bytes())
        document["compiler"] = row
        document["componentCompatibility"]["compiler"] = row["sha256"]
    if fault != "unsigned":
        row = document.get("compiler", updated[1])
        previous = (mirror / "channels/stable.json").read_bytes()
        with pytest.raises(EnvironmentError):
            write_channel(
                release,
                [base_path],
                channel="stable",
                output_root=mirror,
                minimum_desktop_version="0.2.0",
                frontend=document["frontend"],
                compiler=document.get("compiler"),
                compiler_wheel=object_path(store / "wheels", "sha256:" + row["sha256"])
                / row["name"],
                component_compatibility=document.get("componentCompatibility"),
            )
        assert (mirror / "channels/stable.json").read_bytes() == previous
    channel = mirror / "channels/stable.json"
    channel.write_bytes(
        canonical_json(document) if fault == "unsigned" else channel_json(document, "stable")
    )
    before = {path: path.read_bytes() for path in store.rglob("*") if path.is_file()}
    with pytest.raises(EnvironmentError):
        selected = discover((str(mirror),), "stable")
        acquire(selected, base["variant"], store, offline=True)
    assert {path: path.read_bytes() for path in store.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize(
    "fault", [None, "missing-proof", "tools-hash", "tools-range", "base", "engine-release"]
)
def test_tools_only_selection_uses_same_producer_and_consumer_contract(components, tmp_path, fault):
    mirror, store, release, base, base_path, engine, initial, updated, proof = components
    payloads = {
        f"dinkster-tools-{platform}.zip": platform.encode()
        for platform in ("linux-x86_64", "windows-x86_64", "macos-arm64")
    }
    manifest = {
        "format": "dinkster.tools/1",
        "repository": "Kosinkadink/Dinkster",
        "commit": "e" * 40,
        "version": "2.0.0",
        "builtAt": "2026-12-25T00:00:00Z",
        "label": "2026-12-25-2.0.0",
        "artifacts": [artifact(name, data) for name, data in payloads.items()],
    }
    data = canonical_json(manifest)
    sha = hashlib.sha256(data).hexdigest()
    label = manifest["label"] + "-" + sha[:8]
    tools_dir = mirror / "tools" / label
    tools_dir.mkdir(parents=True)
    (tools_dir / "tools-manifest.json").write_bytes(data)
    for name, payload in payloads.items():
        (tools_dir / name).write_bytes(payload)
    reference = {
        "manifest": str(tools_dir / "tools-manifest.json"),
        "release": str(tools_dir),
        "sha256": sha,
        "label": label,
    }
    proof["tools"] = sha
    if fault == "tools-hash":
        proof["tools"] = "0" * 64
    elif fault == "tools-range":
        proof["toolsVersions"] = ">=1,<2"
    elif fault == "base":
        proof["bases"] = {}
    elif fault == "engine-release":
        proof["engineRelease"] = "sha256:" + "0" * 64
    options: dict[str, Any] = dict(
        channel="stable",
        output_root=mirror,
        minimum_desktop_version="0.2.0",
        tools=reference,
        tools_manifest=data,
        component_compatibility=None if fault == "missing-proof" else proof,
    )
    if fault:
        with pytest.raises(EnvironmentError):
            write_channel(release, [base_path], **options)
        # A valid signature alone cannot bypass the installer's compatibility checks.
        invalid = {**initial, "tools": reference}
        if fault != "missing-proof":
            invalid["componentCompatibility"] = proof
        (mirror / "channels/stable.json").write_bytes(channel_json(invalid, "stable"))
        with pytest.raises(EnvironmentError):
            acquire_tools((str(mirror),), "stable", tmp_path / "tools", download=True)
        assert not (tmp_path / "tools").exists()
        return
    document = write_channel(release, [base_path], **options)
    assert document["engine"] == initial["engine"]
    (mirror / "channels/stable.json").write_bytes(channel_json(document, "stable"))
    # Tools selection needs immutable metadata only, never new engine/base binaries.
    for path in (mirror / "engine").rglob("*"):
        if path.is_file() and path.name != "release-manifest.json":
            path.unlink()
    row = acquire_tools((str(mirror),), "stable", tmp_path / "tools", download=True)
    assert Path(cast("str", row["archive"])).read_bytes() == payloads[cast("str", row["name"])]
    assert (mirror / "channels/nightly.json").read_bytes() == channel_json(initial, "nightly")
