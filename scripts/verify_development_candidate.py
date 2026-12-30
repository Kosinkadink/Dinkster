"""Authenticate a completed declaration preview without publication credentials."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zipfile import ZipFile

from cryptography import x509
from dinkster_supervisor.environment_artifacts import discover, validate_dependency_base
from dinkster_supervisor.environment_downloads import fetch_artifact, read_metadata
from dinkster_supervisor.environment_frontend import (
    frontend_filename,
    select_frontend,
    verify_frontend_wheel,
)
from dinkster_supervisor.environment_tools import tools_reference, validate_tools_manifest
from packaging.utils import parse_wheel_filename
from pypi_attestations import Distribution, GitHubPublisher, Provenance

from scripts.build_release import check_pypi_wheels, check_release, git_head, sha256

ENGINE = "Kosinkadink/Dinkster"
EDITOR = "Kosinkadink/Dinkster-Frontend"
MIRROR = "https://releases.dinkster.org"
PREVIEW = "engine-node-declaration-preview-"


@cache
def github(repo: str, path: str) -> dict:
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/{path}"]))


def check_run(repo: str, source: str, tag: str, run: str) -> None:
    if not re.fullmatch(r"[0-9]+/attempts/[0-9]+", run):
        raise ValueError("expected an exact run and attempt")
    data = github(repo, f"actions/runs/{run}")
    ref = github(repo, f"git/ref/tags/{tag}")["object"]
    if ref["type"] == "tag":
        ref = github(repo, f"git/tags/{ref['sha']}")["object"]
    if (
        ref["type"] != "commit"
        or ref["sha"] != source
        or data["head_repository"]["full_name"] != repo
        or data["head_branch"] != tag
        or data["head_sha"] != source
        or data["path"] != ".github/workflows/release.yml"
        or data["event"] != "push"
        or data["conclusion"] != "success"
        or f"{data['id']}/attempts/{data['run_attempt']}" != run
    ):
        raise ValueError(f"wrong tag, source or unsuccessful release run: {repo}/{run}")


def verify_wheel(wheel: Path, source: str) -> str:
    name, version, *_ = parse_wheel_filename(wheel.name)
    repo = EDITOR if name in {"dinkster-frontend", "dinkster-workflow"} else ENGINE
    environment = "pypi" if name == "dinkster" else f"pypi-{name}"
    raw = read_metadata("https://pypi.org", f"integrity/{name}/{version}/{wheel.name}/provenance")
    bundles = Provenance.model_validate_json(raw).attestation_bundles
    if len(bundles) != 1 or len(bundles[0].attestations) != 1:
        raise ValueError(f"missing or ambiguous PyPI attestation: {name}")
    bundle = bundles[0]
    publisher = GitHubPublisher(repository=repo, workflow="release.yml", environment=environment)
    if bundle.publisher != publisher:
        raise ValueError(f"wrong PyPI publisher: {name}")
    (attestation,) = bundle.attestations
    attestation.verify(publisher, Distribution.from_file(wheel))
    claims = attestation.certificate_claims
    oid = "1.3.6.1.4.1.57264.1."
    ref = claims[oid + "14"]
    tag = ref.removeprefix("refs/tags/")
    # A preview may reuse wheels published by the earlier artifacts-only run.
    allowed = (
        {f"node-declaration-preview-{version}"}
        if repo == EDITOR
        else {PREVIEW + source, "engine-node-declaration-artifacts-" + source}
    )
    workflow = f"https://github.com/{repo}/.github/workflows/release.yml@{ref}"
    cert = x509.load_der_x509_certificate(attestation.verification_material.certificate)
    for key, value in {3: source, 5: repo, 6: ref, 23: environment}.items():
        field = cert.extensions.get_extension_for_oid(x509.ObjectIdentifier(oid + str(key))).value
        encoded = value.encode()
        if key == 23:
            encoded = bytes([12, len(encoded)]) + encoded
        if not isinstance(field, x509.UnrecognizedExtension) or field.value != encoded:
            raise ValueError(f"unexpected certificate claim {key}: {name}")
    prefix = f"https://github.com/{repo}/actions/runs/"
    run = claims[oid + "21"].removeprefix(prefix)
    if (
        tag not in allowed
        or ref != "refs/tags/" + tag
        or claims[oid + "13"] != source
        or claims[oid + "18"] != workflow
        or claims[oid + "21"] != prefix + run
    ):
        raise ValueError(f"wrong wheel provenance: {name}")
    check_run(repo, source, tag, run)
    return claims[oid + "21"]


def release_files(root: Path, kind: str, manifest: dict, raw: bytes) -> dict:
    digest = hashlib.sha256(raw).hexdigest()
    label = f"{manifest['label']}-{digest[:8]}"
    engine = kind == "engine"
    tag = ("main-" if engine else "tools-") + label
    ref = github(ENGINE, f"git/ref/tags/{tag}")["object"]
    annotation = github(ENGINE, f"git/tags/{ref['sha']}")
    commit = manifest["commit"]
    expected = {
        "version": manifest["version"],
        "commit" if engine else "sourceCommit": commit,
        "manifest": digest,
    }
    if (
        ref["type"] != "tag"
        or annotation["tag"] != tag
        or json.loads(annotation["message"]) != expected
        or annotation["object"]["type"] != "commit"
        or annotation["object"]["sha"] != commit
    ):
        raise ValueError(f"release annotation differs: {tag}")
    filename = "release-manifest.json" if engine else "tools-manifest.json"
    files = {row["name"]: row["sha256"] for row in manifest["artifacts"]}
    files[filename] = digest
    sizes = {row["name"]: row["size"] for row in manifest["artifacts"]}
    sizes[filename] = len(raw)
    mirror = f"{MIRROR}/{kind}/{label}"
    release = f"https://github.com/{ENGINE}/releases/download/{tag}"
    for name, checksum in files.items():
        fetch_artifact((mirror,), name, root / name, checksum, sizes[name])
        fetch_artifact(
            (release,), name, root.parent / "github" / kind / name, checksum, sizes[name]
        )
    sums = read_metadata(mirror, "SHA256SUMS")
    if read_metadata(release, "SHA256SUMS") != sums:
        raise ValueError(f"GitHub and mirror disagree: {tag}")
    (root / "SHA256SUMS").write_bytes(sums)
    if sorted((root / "SHA256SUMS").read_text().splitlines()) != sorted(
        f"{h}  {n}" for n, h in files.items()
    ):
        raise ValueError(f"wrong checksums: {tag}")
    rows = json.loads(read_metadata(MIRROR, f"{kind}/index.json"))
    (match,) = [row for row in rows if row["commit"] == commit and row["sha256"] == digest]
    if (
        match["version"] != manifest["version"]
        or match["path"] != f"{kind}/{label}"
        or match["size"] != sum(p.stat().st_size for p in root.iterdir())
    ):
        raise ValueError(f"wrong index entry: {tag}")
    return match


def supervisor_files(path: Path, packages: set[str] | None = None) -> dict[str, bytes]:
    files = {}
    with ZipFile(path) as archive:
        for name in archive.namelist():
            relative = name
            if packages is not None:
                _, separator, relative = name.rpartition("site-packages/")
                if not separator or relative.split("/", 1)[0] not in packages:
                    continue
            if relative.endswith(("/", ".pyc")):
                continue
            # Installers rewrite RECORD and add installation metadata.
            if ".dist-info/" in relative and not relative.endswith("/METADATA"):
                continue
            if relative in files:
                raise ValueError(f"duplicate supervisor file: {relative}")
            files[relative] = archive.read(name)
    return files


def verify_artifact(root: Path, run: str, source: str, name: str) -> str:
    run_id = int(run.split("/")[0])
    artifacts = github(ENGINE, f"actions/runs/{run_id}/artifacts?name={name}")
    (artifact,) = artifacts["artifacts"]
    producer = artifact["workflow_run"]
    if producer["id"] != run_id or producer["head_sha"] != source or artifact["name"] != name:
        raise ValueError(f"wrong producer for {name}")
    path = root.parent / f"{name}.zip"
    with path.open("wb") as target:
        subprocess.run(
            ["gh", "api", f"repos/{ENGINE}/actions/artifacts/{artifact['id']}/zip"],
            stdout=target,
            check=True,
        )
    if "sha256:" + sha256(path) != artifact["digest"]:
        raise ValueError("wrong Actions archive digest")
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(p.name for p in root.iterdir()):
            raise ValueError(f"unexpected artifact contents: {name}")
        for item in root.iterdir():
            if hashlib.sha256(archive.read(item.name)).hexdigest() != sha256(item):
                raise ValueError(f"release differs from build: {item.name}")
    return artifact["digest"]


def verify_supervisor(root: Path, wheel: Path) -> None:
    expected = supervisor_files(wheel)
    if "dinkster_supervisor/__init__.py" not in expected or not any(
        re.fullmatch(r"dinkster_supervisor-[^/]+\.dist-info/METADATA", n) for n in expected
    ):
        raise ValueError("missing supervisor wheel files")
    packages = {name.split("/", 1)[0] for name in expected}
    for item in root.glob("*.zip"):
        if supervisor_files(item, packages) != expected:
            raise ValueError(f"installed supervisor differs from wheel: {item.name}")


def authenticate(root: Path, work: Path, run: str) -> dict:
    source = git_head(root)
    check_run(ENGINE, source, PREVIEW + source, run)
    catalog = discover((MIRROR,), "nightly")
    engine: dict[str, Any] = catalog.engine
    ref = tools_reference(catalog.document["tools"])
    if (
        ref["release"] != f"{MIRROR}/tools/{ref['label']}"
        or ref["manifest"] != ref["release"] + "/tools-manifest.json"
    ):
        raise ValueError("unexpected tools location")
    tools_bytes = read_metadata(ref["release"], "tools-manifest.json")
    tools = validate_tools_manifest(tools_bytes, ref["sha256"])
    if engine["commit"] != source or tools["commit"] != source:
        raise ValueError("Nightly engine and tools must both match the tagged checkout")
    frontend = json.loads((root / "scripts/release_sources.json").read_bytes())
    if select_frontend(engine, catalog.document) != frontend or engine["frontend"] != frontend:
        raise ValueError("selected frontend differs from source pin")
    editor_tag = f"node-declaration-preview-{frontend['version']}"
    editor_source = github(EDITOR, f"git/ref/tags/{editor_tag}")["object"]["sha"]
    wheels = {frontend_filename(frontend): frontend}
    if set(catalog.bases) != set(engine["dependencies"]) or "linux-cpu" not in catalog.bases:
        raise ValueError("incomplete base selection")
    for variant, base in catalog.bases.items():
        selection = engine["dependencies"][variant]
        validate_dependency_base(selection, base)
        (compiler,) = [r for r in selection["wheels"] if r["name"] == "dinkster-workflow"]
        if (
            compiler["version"] != frontend["version"]
            or wheels.setdefault(compiler["filename"], compiler) != compiler
        ):
            raise ValueError("inconsistent compiler pin")
    dist = work / "engine"
    evidence = {
        "releaseRun": run,
        "frontendCommit": editor_source,
        "engine": release_files(dist, "engine", engine, catalog.engine_bytes),
    }
    check_release(dist, 100_000_000)
    for row in engine["artifacts"]:
        if row["name"] in engine["workspaceWheels"]:
            wheels[row["name"]] = row
    producers = {}
    for name, row in wheels.items():
        path = work / name
        url = urlsplit(row["url"])
        if url.scheme != "https" or url.netloc != "files.pythonhosted.org":
            raise ValueError(f"unexpected wheel host: {name}")
        fetch_artifact(
            ("https://files.pythonhosted.org",), url.path[1:], path, row["sha256"], row["size"]
        )
        if name == frontend_filename(frontend):
            verify_frontend_wheel(path, frontend)
        producers[name] = verify_wheel(
            path, source if name in engine["workspaceWheels"] else editor_source
        )
    for name, publication in check_pypi_wheels(list(work.glob("*.whl"))).items():
        if publication["url"] != wheels[name]["url"]:
            raise ValueError(f"unexpected wheel URL: {name}")
    evidence["wheelProducers"] = producers
    evidence["tools"] = release_files(work / "tools", "tools", tools, tools_bytes)
    (supervisor,) = dist.glob("dinkster_supervisor-*.whl")
    evidence["engineArtifact"] = verify_artifact(dist, run, source, "published-engine-release")
    evidence["toolsArtifact"] = verify_artifact(
        work / "tools", run, source, "supervisor-tools-release"
    )
    verify_supervisor(work / "tools", supervisor)
    envelope = read_metadata(MIRROR, "channels/nightly.json")
    if envelope != catalog.channel_envelope:
        raise ValueError("Nightly changed during verification")
    (work / "nightly.json").write_bytes(envelope)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Preview publication RUN_ID/attempts/ATTEMPT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        receipt = authenticate(Path.cwd(), Path(directory), args.run)
        args.output.mkdir()
        for name in ("engine/release-manifest.json", "tools/tools-manifest.json", "nightly.json"):
            path = Path(directory) / name
            (args.output / path.name).write_bytes(path.read_bytes())
        (args.output / "evidence.json").write_text(json.dumps(receipt, indent=2) + "\n")
