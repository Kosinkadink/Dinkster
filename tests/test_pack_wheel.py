from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import io
import json
import os
import subprocess
import sys
import threading
import zipfile
from dataclasses import replace
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from dinkster_registry import InstallError, LockedPack, Lockfile, artifact_digest
from dinkster_registry.archive_admission import extracted_archive, run_ingest_integrity
from dinkster_workers import load_manifest
from dinkster_workers.doctor import diagnose_static
from dinkster_workers.manifest import add_pack_root_to_import_path
from dinkster_workers.pack_environment import provision_pack
from dinkster_workers.pack_lock import GenerationPackages, PackLock, plan_pack
from dinkster_workers.pack_wheel import (
    PackArchiveError,
    build_pack_archive,
    installed_pack_manifests,
)

from dinkster.generation_packs import generation_pack_specs, stage_generation_packs
from dinkster.installer import http_registry_fetcher
from dinkster.registries import (
    NamedRegistry,
    RegistryConfig,
    StaticPackIndex,
    prepare_registry_pack_locks,
    prepare_registry_sources,
    registry_source_lock,
    resolve_release,
)


def wheel_pack(root: Path, *, requires: str = "demo-core>=2") -> Path:
    package = root / "src" / "demo_nodes"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("NODES = []\nVALUE = 37\n")
    (root / "dinkster-pack.toml").write_text(
        '[pack]\nname = "demo-nodes"\nversion = "1.2.3"\nengine = ">=0.0.2"\n'
        'publisher = "demo"\n'
        f"requires = [{json.dumps(requires)}]\n"
        '[pack.entry]\nnodes = "demo_nodes:NODES"\n'
    )
    (root / "pyproject.toml").write_text('[project]\nname = "demo-nodes"\nversion = "9.9"\n')
    (root / "locales").mkdir()
    (root / "locales" / "en.json").write_bytes(b'{"hello":"world"}\n')
    return root


def test_pinned_sampling_admission_uses_verified_source_and_target_api(tmp_path: Path) -> None:
    from test_installer import _serve_artifacts, _static_indexes, _static_release

    root = tmp_path / "pack"
    package = root / "src/dinkster_core"
    script = package / "sampling/standard_sampling.py"
    script.parent.mkdir(parents=True)
    (package / "__init__.py").write_text("NODES = []\n")
    (root / "dinkster-pack.toml").write_text(
        '[pack]\nname = "dinkster-core"\nversion = "1.2.3"\nengine = ">=0.0.2"\n'
        'publisher = "demo"\n[pack.entry]\nnodes = "dinkster_core:NODES"\n'
    )
    script.write_text('raise RuntimeError("must not import pack code")\n')
    provider = tmp_path / "Lib/site-packages/dinkster_inference"
    provider.mkdir(parents=True)
    samplers = provider / "samplers.py"
    samplers.write_text("class KSampler: pass\n")
    archive = tmp_path / "dinkster_core-1.2.3-py3-none-any.whl"
    build_pack_archive(root, archive)
    legacy = archive.read_bytes()
    pin = LockedPack("dinkster-core", "1.2.3", artifact_digest(legacy), "demo", ())
    registry_source_lock(pin, archive, engine_version="0.0.30", target_prefix=tmp_path)
    worker = tmp_path / "worker"
    (worker / "bin").mkdir(parents=True)
    (worker / "bin/python3").touch()
    (worker / "pyvenv.cfg").write_text("version_info = 3.12.5\n")
    for minor in ("3.13", "3.12"):
        folder = worker / f"lib/python{minor}/site-packages/dinkster_inference"
        folder.mkdir(parents=True)
        (folder / "samplers.py").write_text(samplers.read_text())
        if minor == "3.13":
            with pytest.raises(InstallError, match="samplers.KSampler"):
                registry_source_lock(pin, archive, engine_version="0.0.30", target_prefix=worker)
    registry_source_lock(pin, archive, engine_version="0.0.30", target_prefix=worker)
    samplers.write_text(
        "class CFGGuider: pass\ndef calculate_sigmas(): pass\ndef sampler_object(): pass\n"
    )
    with pytest.raises(InstallError, match="samplers.KSampler"):
        registry_source_lock(pin, archive, engine_version="0.0.30", target_prefix=tmp_path)
    script.write_text('SAMPLING_API = "primitives/1"\n' + script.read_text())
    build_pack_archive(root, archive)
    migrated = replace(pin, artifact_digest=artifact_digest(archive.read_bytes()))
    registry_source_lock(migrated, archive, engine_version="0.0.30", target_prefix=tmp_path)
    samplers.write_text("class KSampler: pass\n")
    with pytest.raises(InstallError, match="samplers.calculate_sigmas"):
        registry_source_lock(migrated, archive, engine_version="0.0.30", target_prefix=tmp_path)

    # Automatic selection can choose the older compatible source; a pin or
    # an installed minimum must never silently downgrade to that release.
    manifest = root / "dinkster-pack.toml"
    manifest.write_text(manifest.read_text().replace("1.2.3", "1.2.4"))
    newer = tmp_path / "dinkster_core-1.2.4-py3-none-any.whl"
    build_pack_archive(root, newer)
    payload = newer.read_bytes()
    latest = replace(pin, version="1.2.4", artifact_digest=artifact_digest(payload))
    releases = [_static_release(pin, legacy), _static_release(latest, payload)]
    files = _static_indexes(releases)
    for path, data in ((archive, legacy), (newer, payload)):
        files[f"/static/wheels/{hashlib.sha256(data).hexdigest()}/{path.name}"] = data
    server = _serve_artifacts(files, [])
    try:
        registry = NamedRegistry("demo", f"http://127.0.0.1:{server.server_port}")
        lock, _ = prepare_registry_sources(
            registry,
            {pin.pack: pin.version},
            tmp_path / "cache",
            engine_version="0.0.30",
            target_prefix=tmp_path,
        )
        assert lock.packs[0].artifact_digest == pin.artifact_digest
        with pytest.raises(InstallError, match="samplers.calculate_sigmas"):
            prepare_registry_sources(
                registry,
                {pin.pack: latest.version},
                tmp_path / "cache",
                engine_version="0.0.30",
                target_prefix=tmp_path,
            )
    finally:
        server.shutdown()
        server.server_close()


def test_managed_catalog_imports_only_declared_pack_dependency_closure(tmp_path: Path) -> None:
    from dinkster_workers.doctor import prepare_catalog

    generation = tmp_path / "generation"
    generation.mkdir()
    entries = []
    artifacts = {}
    definitions = {
        "helper-consumer": ("helper-middle", "from helper_middle import VALUE\n"),
        "helper-middle": ("helper-base", "from helper_base import VALUE\n"),
        "helper-base": (None, "VALUE = 83\n"),
        "helper-unrelated": (None, "VALUE = -17\n"),
    }
    for name, (dependency, source) in definitions.items():
        root = tmp_path / name
        package = root / "src" / name.replace("-", "_")
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(source + "NODES = []\n")
        (root / "dinkster-pack.toml").write_text(
            f'[pack]\nname = "{name}"\nversion = "1.2.3"\n'
            'engine = ">=0.0.2"\npublisher = "demo"\n'
            f'[pack.entry]\nnodes = "{package.name}:NODES"\n'
            + (f'[pack.dependencies]\n{dependency} = ">=1,<2"\n' if dependency else "")
        )
        (root / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "1.2.3"\n')
        archive = tmp_path / f"{package.name}-1.2.3-py3-none-any.whl"
        build_pack_archive(root, archive)
        artifacts[name] = archive
        entries.append(
            LockedPack(
                name, "1.2.3", artifact_digest(archive.read_bytes()), "demo", (name,), "registry"
            )
        )
    stage_generation_packs(generation, Lockfile.of(entries), artifacts)
    specs = generation_pack_specs(generation, tuple(definitions))
    consumer = next(
        spec for spec in specs if load_manifest(spec.manifest).name == "helper-consumer"
    )
    report = prepare_catalog(
        consumer.manifest, interpreter=sys.executable, environment=consumer.env
    )
    assert report.ok, report.findings
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import helper_consumer; from importlib.util import find_spec; "
            "print(helper_consumer.VALUE); print(find_spec('helper_unrelated'))",
        ],
        env={**os.environ, **consumer.env},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == ["83", "None"]

    from dinkster.compose import CompositionError

    for provider_version in (None, "2.0.0"):
        invalid_entries = [entry for entry in entries if entry.pack != "helper-base"]
        if provider_version is not None:
            provider = next(entry for entry in entries if entry.pack == "helper-base")
            invalid_entries.append(replace(provider, version=provider_version))
        (generation / "dinkster.lock").write_text(Lockfile.of(invalid_entries).record_json())
        with pytest.raises(CompositionError, match="has no matching pack"):
            generation_pack_specs(generation, tuple(entry.pack for entry in invalid_entries))


def test_manifest_drives_installable_wheel_and_record(tmp_path: Path) -> None:
    root = wheel_pack(tmp_path / "source")
    destination = tmp_path / "dist" / "demo_nodes-1.2.3-py3-none-any.whl"
    digest = build_pack_archive(root, destination)
    contents = destination.read_bytes()
    assert digest == "sha256:" + hashlib.sha256(contents).hexdigest()
    assert build_pack_archive(root, destination) == digest
    assert destination.read_bytes() == contents
    with zipfile.ZipFile(destination) as archive:
        assert {Path(name).parts[0] for name in archive.namelist()} == {
            "demo_nodes",
            "demo_nodes-1.2.3.dist-info",
        }
        metadata = BytesParser().parsebytes(archive.read("demo_nodes-1.2.3.dist-info/METADATA"))
        assert metadata["Name"] == "demo-nodes"
        assert metadata["Version"] == "1.2.3"
        assert metadata.get_all("Requires-Dist") == ["demo-core>=2"]
        assert (
            archive.read("demo_nodes/dinkster-pack.toml")
            == (root / "dinkster-pack.toml").read_bytes()
        )
        assert archive.read("demo_nodes/locales/en.json") == b'{"hello":"world"}\n'
        record = list(
            csv.reader(io.StringIO(archive.read("demo_nodes-1.2.3.dist-info/RECORD").decode()))
        )
        assert {row[0] for row in record} == set(archive.namelist())
        for name, hash_field, size in record:
            if name.endswith("/RECORD"):
                assert (hash_field, size) == ("", "")
            else:
                data = archive.read(name)
                assert size == str(len(data))
                assert (
                    hash_field
                    == "sha256="
                    + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                )

    environment = tmp_path / "environment"
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(environment)],
        check=True,
        capture_output=True,
    )
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-deps",
            "--no-index",
            str(destination),
        ],
        check=True,
        capture_output=True,
    )
    result = subprocess.check_output(
        [
            str(python),
            "-I",
            "-c",
            "import demo_nodes; from importlib.metadata import version; "
            "print(demo_nodes.VALUE, version('demo-nodes'))",
        ],
        text=True,
    )
    assert result.strip() == "37 1.2.3"
    site_packages = Path(
        subprocess.check_output(
            [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    [(distribution, manifest_path)] = list(installed_pack_manifests(site_packages))
    assert distribution.metadata["Name"] == "demo-nodes"
    assert manifest_path == site_packages / "demo_nodes" / "dinkster-pack.toml"
    assert load_manifest(manifest_path).name == "demo-nodes"
    assert (
        importlib.metadata.Distribution.at(site_packages / "demo_nodes-1.2.3.dist-info").version
        == "1.2.3"
    )
    assert not run_ingest_integrity(contents, len(contents), artifact_digest(contents)).blocked
    with extracted_archive(contents) as extracted:
        manifest = load_manifest(extracted / "dinkster-pack.toml")
        import_path: list[str] = []
        add_pack_root_to_import_path(manifest, import_path)
        assert import_path == [str(extracted.parent)]
        assert (extracted / "locales/en.json").read_bytes() == b'{"hello":"world"}\n'


@pytest.mark.parametrize("layout", ["src", "flat"])
def test_manifest_resource_paths_survive_wheel_packaging(tmp_path: Path, layout: str) -> None:
    root = wheel_pack(tmp_path / "source")
    if layout == "flat":
        (root / "src/demo_nodes").rename(root / "demo_nodes")
        (root / "src").rmdir()
    package_path = "src/demo_nodes" if layout == "src" else "demo_nodes"
    resource = f"{package_path}/starter.json"
    payload = b'{"fixture":37}\n'
    (root / resource).write_bytes(payload)
    manifest_path = root / "dinkster-pack.toml"
    manifest_path.write_text(
        manifest_path.read_text()
        + f'[[pack.blueprints]]\nid = "starter"\nname = "Starter"\nfile = "{resource}"\n'
        + f'[[pack.templates]]\nid = "starter"\nname = "Starter"\nfile = "{resource}"\n'
    )
    original_manifest = manifest_path.read_bytes()
    output = tmp_path / "dist"
    build_pack_archive(root, output)
    wheel = output / "demo_nodes-1.2.3-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read(f"demo_nodes/{resource}") == payload
        assert archive.read("demo_nodes/starter.json") == payload
        assert archive.read("demo_nodes/dinkster-pack.toml") == original_manifest
        files = {name: archive.read(name) for name in archive.namelist()}
    with extracted_archive(wheel.read_bytes()) as extracted:
        manifest = load_manifest(extracted / "dinkster-pack.toml")
        assert [blueprint.id for blueprint in manifest.blueprints] == ["starter"]
        assert [template.id for template in manifest.templates] == ["starter"]

    missing = f"demo_nodes/{resource}"
    del files[missing]
    record_path = "demo_nodes-1.2.3.dist-info/RECORD"
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    writer.writerows(
        row for row in csv.reader(io.StringIO(files[record_path].decode())) if row[0] != missing
    )
    files[record_path] = record.getvalue().encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with pytest.raises(PackArchiveError, match="wheel.resource-path") as refused:
        with extracted_archive(buffer.getvalue()):
            pytest.fail("a wheel with a missing declared resource was admitted")
    assert resource in str(refused.value)
    assert missing in str(refused.value)
    assert "demo_nodes/starter.json" in str(refused.value)

    (root / resource).unlink()
    with pytest.raises(PackArchiveError, match="wheel.resource-path") as refused:
        build_pack_archive(root, tmp_path / "refused")
    assert resource in str(refused.value)
    assert missing in str(refused.value)
    assert not (tmp_path / "refused").exists()
    assert manifest_path.read_bytes() == original_manifest


@pytest.mark.parametrize(
    "change", ["tampered-file", "extra-package", "legacy-zip", "traversal", "platform-tag"]
)
def test_wheel_admission_refuses_bad_records_and_layouts(tmp_path: Path, change: str) -> None:
    root = wheel_pack(tmp_path / "source")
    output = tmp_path / "dist/demo_nodes-1.2.3-py3-none-any.whl"
    build_pack_archive(root, output)
    with zipfile.ZipFile(output) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    if change == "tampered-file":
        files["demo_nodes/__init__.py"] = b"NODES = ['changed']\n"
    elif change == "extra-package":
        files["other/__init__.py"] = b""
    elif change == "traversal":
        files["../outside"] = b"outside"
    elif change == "platform-tag":
        files["demo_nodes-1.2.3.dist-info/WHEEL"] = (
            b"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp314-cp314-win_amd64\n"
        )
        record_path = "demo_nodes-1.2.3.dist-info/RECORD"
        record = io.StringIO()
        writer = csv.writer(record)
        for name, payload in files.items():
            if name != record_path:
                digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=")
                writer.writerow((name, "sha256=" + digest.decode(), len(payload)))
        writer.writerow((record_path, "", ""))
        files[record_path] = record.getvalue().encode()
    else:
        files = {"dinkster-pack.toml": (root / "dinkster-pack.toml").read_bytes()}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    data = buffer.getvalue()
    verdict = run_ingest_integrity(data, len(data), artifact_digest(data))
    assert verdict.blocked
    assert verdict.findings[0].code == "integrity.invalid-archive"
    if change == "platform-tag":
        assert "wheel.platform-tag" in verdict.findings[0].message
    with pytest.raises(PackArchiveError):
        with extracted_archive(data):
            pytest.fail("invalid wheel was extracted")


@pytest.mark.parametrize(
    "problem", ["distribution-name", "import-name", "pth-forbidden", "entry-point-forbidden"]
)
def test_pack_wheel_refuses_invalid_identity_or_execution_hooks(
    tmp_path: Path, problem: str
) -> None:
    root = wheel_pack(tmp_path / "source")
    if problem == "distribution-name":
        (root / "pyproject.toml").write_text('[project]\nname = "other"\n')
    elif problem == "import-name":
        (root / "src" / "other").mkdir()
        (root / "src" / "other" / "__init__.py").write_text("")
    elif problem == "pth-forbidden":
        (root / "src" / "demo_nodes" / "hook.pth").write_text("import os\n")
    else:
        (root / "pyproject.toml").write_text(
            '[project]\nname = "demo-nodes"\n[project.scripts]\nrun = "demo_nodes:run"\n'
        )
    with pytest.raises(PackArchiveError, match=f"wheel.{problem}"):
        build_pack_archive(root, tmp_path / "dist")
    assert not (tmp_path / "dist").exists()


def test_doctor_refuses_pack_requirements_but_accepts_library_names(tmp_path: Path) -> None:
    root = wheel_pack(tmp_path / "source", requires="remote.pack>=2")
    manifest = load_manifest(root / "dinkster-pack.toml")
    report = diagnose_static(root, manifest, published_packs={"remote-pack"})
    assert [f.code for f in report.findings if f.code == "wheel.requires-pack"] == [
        "wheel.requires-pack"
    ]
    library_report = diagnose_static(root, manifest, published_packs={"different-pack"})
    assert not any(f.code == "wheel.requires-pack" for f in library_report.findings)
    (root / "pyproject.toml").write_text('[project]\nname = "different"\n')
    (root / "src" / "demo_nodes").rename(root / "src" / "different")
    report = diagnose_static(root, manifest)
    assert {"wheel.distribution-name", "wheel.import-name"} <= {f.code for f in report.findings}


@pytest.mark.parametrize(
    "publisher,compression", [("demo", zipfile.ZIP_STORED), (None, zipfile.ZIP_DEFLATED)]
)
def test_static_registry_installs_exact_pack_and_library_and_refuses_corruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publisher: str | None,
    compression: int,
) -> None:
    root = wheel_pack(tmp_path / "source")
    (root / "src/demo_nodes/__init__.py").write_text("from demo_core import VALUE\nNODES = []\n")
    output = tmp_path / "output"
    build_pack_archive(root, output)
    pack_file = output / "demo_nodes-1.2.3-py3-none-any.whl"
    if compression == zipfile.ZIP_DEFLATED:
        with zipfile.ZipFile(pack_file) as archive:
            members = [(name, archive.read(name)) for name in reversed(archive.namelist())]
        with zipfile.ZipFile(pack_file, "w", compression=compression) as archive:
            for name, data in members:
                archive.writestr(name, data)
    library_file = output / "demo_core-2.4-py3-none-any.whl"
    with zipfile.ZipFile(library_file, "w") as wheel:
        files = {
            "demo_core/__init__.py": b"VALUE = 83\n",
            "demo_core-2.4.dist-info/METADATA": (
                b"Metadata-Version: 2.3\nName: demo-core\nVersion: 2.4\n\n"
            ),
            "demo_core-2.4.dist-info/WHEEL": (
                b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
            ),
        }
        record = io.StringIO()
        writer = csv.writer(record)
        for name, data in files.items():
            wheel.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            writer.writerow((name, "sha256=" + digest, str(len(data))))
        writer.writerow(("demo_core-2.4.dist-info/RECORD", "", ""))
        wheel.writestr("demo_core-2.4.dist-info/RECORD", record.getvalue())
    routes: dict[str, bytes] = {}
    requested: list[str] = []
    authorization: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested.append(self.path)
            authorization.append(self.headers.get("Authorization"))
            data = routes.get(self.path)
            if data is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header(
                "Content-Type",
                "text/html" if "/simple/" in self.path else "application/octet-stream",
            )
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        wheel_rows = []
        for file in (pack_file, library_file):
            data = file.read_bytes()
            sha256 = hashlib.sha256(data).hexdigest()
            path = f"wheels/{sha256}/{file.name}"
            routes["/static/" + path] = data
            wheel_rows.append(
                {
                    "filename": file.name,
                    "sha256": sha256,
                    "size": len(data),
                    "url": endpoint + "/static/" + path,
                }
            )
        lock_data = json.dumps(
            {
                "format": "dinkster.pack-lock/1",
                "pack": "demo-nodes",
                "variant": "cpu",
                "requiresPython": ">=3.12",
                "requirements": ["demo-core>=2"],
                "indexes": [endpoint + "/static/cpu/simple/"],
                "packages": [{"name": "demo-core", "version": "2.4", "wheels": [wheel_rows[1]]}],
            }
        ).encode()
        lock_digest = artifact_digest(lock_data)
        lock_path = "locks/" + lock_digest.replace(":", "/") + ".json"
        routes["/static/" + lock_path] = lock_data
        base_id = "sha256:" + "b" * 64
        pack_digest = artifact_digest(pack_file.read_bytes())
        release = {
            "wheels": [
                {
                    **wheel_rows[0],
                    "url": str(wheel_rows[0]["url"]).removeprefix(endpoint + "/static/"),
                    "digest": pack_digest,
                    "tags": ["py3-none-any"],
                }
            ],
            "name": "demo-nodes",
            "version": "1.2.3",
            "publisher": publisher,
            "engine": ">=0.0.2",
            "library": False,
            "requires": ["demo-core>=2"],
            "installLocks": {
                "cpu": {
                    "baseId": base_id,
                    "artifactDigest": pack_digest,
                    "digest": lock_digest,
                    "size": len(lock_data),
                    "url": lock_path,
                }
            },
        }
        routes["/static/packs/index.json"] = json.dumps(
            {
                "schemaVersion": 2,
                "items": [
                    {
                        "name": "demo-nodes",
                        "publisher": publisher,
                        "latestVersion": "1.2.3",
                        "library": False,
                        "url": "packs/demo-nodes/index.json",
                    },
                    {
                        "name": "unrelated",
                        "publisher": "demo",
                        "latestVersion": "9.0",
                        "library": False,
                        "url": "packs/unrelated/index.json",
                    },
                ],
            }
        ).encode()
        routes["/static/packs/demo-nodes/index.json"] = json.dumps(
            {
                "schemaVersion": 2,
                "name": "demo-nodes",
                "items": [release],
            }
        ).encode()
        for name, row in zip(("demo-nodes", "demo-core"), wheel_rows, strict=True):
            routes[f"/static/cpu/simple/{name}/"] = (
                f'<a href="{row["url"]}#sha256={row["sha256"]}">{row["filename"]}</a>'
            ).encode()
        monkeypatch.setenv("STATIC_REGISTRY_FIXTURE_TOKEN", "fixture-token")
        registry = NamedRegistry("demo", endpoint, "STATIC_REGISTRY_FIXTURE_TOKEN")
        index = StaticPackIndex()
        entry = resolve_release(
            registry, "demo-nodes", "1.2.3", engine_version="0.0.2", index=index
        )
        assert entry.publisher == (publisher or "")
        entry = registry_source_lock(entry, pack_file, engine_version="0.0.2")
        assert entry.publisher == (publisher or "")
        assert Lockfile.from_record_json(Lockfile.of([entry]).record_json()).packs == (entry,)
        assert (
            registry_source_lock(
                replace(entry, publisher="authenticated-operator"),
                pack_file,
                engine_version="0.0.2",
            ).publisher
            == "authenticated-operator"
        )
        assert (
            http_registry_fetcher(endpoint, token="fixture-token", index=index)(entry)
            == pack_file.read_bytes()
        )
        assert authorization[-2:] == ["Bearer fixture-token", "Bearer fixture-token"]
        paths = prepare_registry_pack_locks(
            RegistryConfig((registry,)),
            Lockfile.of([entry]),
            tmp_path / "locks",
            variant="cpu",
            base_id=base_id,
            selected=registry,
            index=index,
        )
        assert "/static/packs/unrelated/index.json" not in requested
        lock = PackLock.read(paths[0])
        assert [(p.name, p.version) for p in lock.packages] == [
            ("demo-core", "2.4"),
            ("demo-nodes", "1.2.3"),
        ]
        assert [p.wheels[0].sha256 for p in lock.packages] == [
            wheel_rows[1]["sha256"],
            wheel_rows[0]["sha256"],
        ]
        plan = plan_pack(
            lock,
            GenerationPackages.inspect(Path(sys.executable)),
            variant="cpu",
            own_environment_size=0,
        )
        python = provision_pack(
            plan,
            generation_python=Path(sys.executable),
            packs=tmp_path / "generation/packs",
            wheel_store=tmp_path / "wheel-store",
            uv_cache=tmp_path / "uv-cache",
            variant="cpu",
        )
        actual = subprocess.check_output(
            [
                str(python),
                "-I",
                "-c",
                "import demo_nodes; from importlib.metadata import version; "
                "print(demo_nodes.VALUE, version('demo-core'), version('demo-nodes'))",
            ],
            text=True,
        )
        assert actual.strip() == "83 2.4 1.2.3"
        generation = tmp_path / "generation"
        stage_generation_packs(generation, Lockfile.of([entry]), {entry.pack: pack_file})
        (spec,) = generation_pack_specs(generation)
        assert Path(spec.manifest) == (
            generation / "pack-sources/demo-nodes/demo_nodes/dinkster-pack.toml"
        )
        assert spec.python == str(python)
        assert spec.packs is not None and spec.packs[entry.pack].publisher == (publisher or "")
        assert not spec.trust_reserved
        assert requested.count("/static/packs/index.json") == 1
        assert requested.count("/static/packs/demo-nodes/index.json") == 1
        assert str(wheel_rows[1]["url"]).removeprefix(endpoint) in requested
        assert requested and all(path.startswith("/static/") for path in requested)
        from dinkster.compose import CompositionError

        installed_module = Path(spec.manifest).parent / "__init__.py"
        original = installed_module.read_bytes()
        installed_module.write_bytes(b"VALUE = 999\n")
        with pytest.raises(CompositionError, match="artifact digest differs"):
            generation_pack_specs(generation)
        installed_module.write_bytes(original)
        extra = installed_module.parent / "unexpected.py"
        extra.write_bytes(b"VALUE = 999\n")
        with pytest.raises(CompositionError, match="artifact digest differs"):
            generation_pack_specs(generation)
        extra.unlink()
        routes[str(wheel_rows[0]["url"]).removeprefix(endpoint)] = b"corrupt"
        with pytest.raises(InstallError, match="wheel.hash-mismatch"):
            http_registry_fetcher(endpoint)(entry)
        routes["/static/" + lock_path] = b"corrupt"
        with pytest.raises(InstallError, match="published lock bytes differ"):
            prepare_registry_pack_locks(
                RegistryConfig((registry,)),
                Lockfile.of([entry]),
                tmp_path / "bad-locks",
                variant="cpu",
                base_id=base_id,
                selected=registry,
            )
        assert not (tmp_path / "bad-locks").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
