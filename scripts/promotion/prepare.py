"""Assemble one complete publication without storage or signing authority."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from dinkster_supervisor.environment_channel_signatures import CHANNEL_ORIGINS, verify_channel
from dinkster_supervisor.environment_channels import engine_publication_names, write_channel
from dinkster_supervisor.environment_downloads import read_metadata
from dinkster_supervisor.environment_state import Channel, write_document
from dinkster_supervisor.environment_tools import tools_reference, validate_tools_manifest
from dinkster_supervisor.security.signatures import canonical
from packaging.version import Version

from scripts.acquire_engine_bases import acquire
from scripts.build_release import sha256
from scripts.promotion.stable import approved_request


def stable_predecessor(request: dict) -> str:
    """Reject a downgrade of any part of the pair before publishing the first wheel."""
    approved_request(request)
    origin = CHANNEL_ORIGINS["stable"]
    envelope = read_metadata(origin, "channels/stable.json")
    current = verify_channel(envelope, "stable")
    channel = Channel.parse(current)
    [path] = [p.path for p in channel.engine_locations if p.kind == "mirror"]
    engine = read_metadata(origin, str(path))
    if "sha256:" + hashlib.sha256(engine).hexdigest() != channel.engine_release:
        raise ValueError("Stable engine differs from signed predecessor")
    ref = tools_reference(current["tools"])
    tools = validate_tools_manifest(
        read_metadata(origin, f"tools/{ref['label']}/tools-manifest.json"), ref["sha256"]
    )
    for previous, proposed in (
        (channel.engine_version, request["engine"]["version"]),
        (tools["version"], request["engine"]["supervisorVersion"]),
        (json.loads(engine)["frontend"]["version"], request["frontend"]["version"]),
    ):
        if Version(proposed) <= Version(str(previous)):
            raise ValueError(f"Stable versions must advance: {previous} -> {proposed}")
    return hashlib.sha256(envelope).hexdigest()


def bases(source: Path, output: Path) -> None:
    pins = json.loads((source / "scripts/base_bundles.json").read_bytes())
    acquire(source, [f"base-{k}-{v}" for k, v in pins.items()], output)


def materialize(cache: Path, root: Path, release: Path) -> None:
    plan = json.loads((cache / "selection.json").read_bytes())
    version = plan["producers"]["engine"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+\.dev\d+", version):
        raise ValueError("invalid Nightly snapshot version")
    snapshot = root / "snapshots" / version
    for key, record in plan["objects"].items():
        path = root / key
        if key.endswith("/"):
            path /= "index.json"
        if not path.resolve().is_relative_to(root.resolve()) or not re.fullmatch(
            "[a-f0-9]{64}", record["sha256"]
        ):
            raise ValueError("inventory escaped the development mirror")
        blob = cache / "objects" / record["sha256"]
        if blob.stat().st_size != record["size"] or sha256(blob) != record["sha256"]:
            raise ValueError(f"snapshot object differs: {key}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.hardlink_to(blob)
    (snapshot / "selection.json").write_bytes(canonical(plan))
    release.mkdir()
    manifest = snapshot / "manifest.json"
    (release / "release-manifest.json").hardlink_to(manifest)
    for row in json.loads(manifest.read_bytes())["artifacts"]:
        name = row["name"]
        if Path(name).name != name or not re.fullmatch("[a-f0-9]{64}", row["sha256"]):
            raise ValueError("invalid engine artifact name")
        (release / name).hardlink_to(cache / "objects" / row["sha256"])
    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(release.iterdir()))
    (release / "SHA256SUMS").write_text(sums, encoding="ascii")


def candidate(
    channel: str, inputs: Path, output: Path, commit: str, minimum: str, predecessor: str | None
) -> str:
    release = inputs / "release"
    nightly = channel == "nightly"
    if output.exists() or not (
        nightly and predecessor is None or re.fullmatch("[a-f0-9]{64}", predecessor or "")
    ):
        raise ValueError("expected a new output and an exact predecessor")
    if nightly:
        materialize(inputs / "cache", output / "dev/v1", release)
    manifest = release / "release-manifest.json"
    engine = json.loads(manifest.read_bytes())
    tools = inputs / "tools"
    path = tools / "tools-manifest.json"
    digest = sha256(path)
    native: dict = validate_tools_manifest(path.read_bytes(), digest)
    if engine["commit"] != commit or native["commit"] != commit:
        raise ValueError("engine and tools must match the selected source")
    base_paths = sorted((inputs / "bases").glob("*/manifest.json"))
    if {p.parent.name for p in base_paths} != engine["dependencies"].keys():
        raise ValueError("incomplete dependency base selection")
    document: dict = write_channel(
        release,
        base_paths,
        channel=channel,
        output_root=output,
        minimum_desktop_version=minimum,
        frontend=engine["frontend"] if nightly else None,
    )
    name, _ = engine_publication_names(engine, "sha256:" + sha256(manifest), channel)
    label = f"{native['label']}-{digest[:8]}"
    origin = "https://nightly.dinkster.org" if nightly else "https://releases.dinkster.org"
    url = f"{origin}/tools/{label}"
    document["tools"] = tools_reference(
        dict(label=label, sha256=digest, release=url, manifest=url + "/tools-manifest.json")
    )
    document.pop("signature")
    document["channel"] = channel
    if nightly:
        document["nightlyDate"] = engine["label"][:10]
    Channel.parse(document)
    shutil.copytree(release, output / "engine" / name)
    shutil.copytree(tools, output / "tools" / label)
    write_document(output / "channels" / f"{channel}.json", document)
    objects = {}
    for path in sorted(output.rglob("*")):
        if not path.is_file():
            continue
        key = path.relative_to(output).as_posix()
        media = "application/json" if path.suffix == ".json" else "application/octet-stream"
        if key.startswith("dev/v1/indexes/") and key.endswith("/index.json"):
            key = key.removesuffix("index.json")
            media = "application/vnd.pypi.simple.v1+json"
        objects[key] = dict(size=path.stat().st_size, sha256=sha256(path), media=media)
    plan = dict(
        format="dinkster.publication/1",
        channel=channel,
        commit=commit,
        engineVersion=engine["version"],
        toolsVersion=native["version"],
        engineManifest=f"engine/{name}/release-manifest.json",
        toolsManifest=f"tools/{label}/tools-manifest.json",
        expectedPredecessor=predecessor,
        objects=objects,
    )
    receipt = output / "publication.json"
    receipt.write_bytes(canonical(plan))
    return sha256(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("bases", "nightly", "stable"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--predecessor")
    parser.add_argument("--minimum-desktop-version", default="0.2.9")
    args = parser.parse_args()
    if args.operation == "bases":
        bases(args.inputs.resolve(), args.output.resolve())
    else:
        print(
            candidate(
                args.operation,
                args.inputs,
                args.output,
                args.commit,
                args.minimum_desktop_version,
                args.predecessor,
            )
        )
