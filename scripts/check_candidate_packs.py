"""Resolve a commit-bound official pack build against development and Stable APIs."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from dinkster_registry import Lockfile, artifact_digest
from dinkster_supervisor.environment_artifacts import discover
from dinkster_supervisor.environment_downloads import fetch_artifact, read_metadata
from dinkster_supervisor.environment_tools import tools_reference
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from dinkster.registries import (
    NamedRegistry,
    StaticPackIndex,
    resolve_compatible_release,
    static_pack_release,
    static_release_wheel,
)
from scripts.build_release import git_head, sha256

REGISTRY = NamedRegistry("", "https://registry.dinkster.org")


class CandidateIndex(StaticPackIndex):
    """Include the wheel under test without writing to the public registry."""

    def __init__(self, row: dict):
        super().__init__()
        self.row = row

    def releases(self, registry, pack, **kwargs):
        published = super().releases(registry, pack, **kwargs)
        for row in published:
            if row["version"] == self.row["version"]:
                if row["engine"] != self.row["engine"] or row["wheels"] != self.row["wheels"]:
                    raise ValueError(f"{pack}: published version differs from candidate")
                return published
        return (*published, self.row)


def minimum(name: str, bounds: SpecifierSet) -> Version:
    if any(s.operator in {"==", "==="} for s in bounds):
        raise ValueError(f"{name}: exact runtime pin")
    floors = [Version(s.version) for s in bounds if s.operator == ">="]
    if len(floors) != 1 or not bounds.contains(floors[0], prereleases=True):
        raise ValueError(f"{name}: missing or excluded minimum: {bounds}")
    return floors[0]


def check_ranges(name: str, engine: str, dependencies: list[str], dev: str) -> Version:
    bounds = SpecifierSet(engine)
    floor = minimum(name, bounds)
    (api,) = [
        r for r in map(Requirement, dependencies) if canonicalize_name(r.name) == "dinkster-api"
    ]
    if api.url or api.marker or not bounds.contains(dev, prereleases=True):
        raise ValueError(f"{name}: invalid API dependency or incompatible development engine")
    if api.specifier != bounds:
        raise ValueError(f"{name}: engine and API ranges differ")
    # Stable 0.0.23 was built from dev1827, before later fixes on the same line.
    if Version("0.0.23.dev1827") < floor < Version("0.0.23") and bounds.contains("0.0.23"):
        raise ValueError(f"{name}: incompatible Stable 0.0.23 not excluded")
    return floor


def published_versions(package: str) -> set[Version]:
    releases = json.loads(read_metadata("https://pypi.org", f"pypi/{package}/json"))["releases"]
    return {
        Version(version)
        for version, files in releases.items()
        if any(row["packagetype"] == "bdist_wheel" and not row["yanked"] for row in files)
    }


def installers(links: Path, api: str, expected: dict[str, str], urls: set[str]) -> None:
    args = [
        "--dry-run",
        "--only-binary=:all:",
        "--find-links",
        str(links),
        f"dinkster-api=={api}",
        *expected,
    ]
    report = links / "pip.json"
    subprocess.run(
        ["uvx", "pip", "--python", sys.executable, "install", "--report", str(report), *args],
        check=True,
    )
    pip = {
        r["metadata"]["name"]: r["metadata"]["version"]
        for r in json.loads(report.read_bytes())["install"]
    }
    # uv requires transitive URL dependencies (such as NVIDIA VFX) to be explicit.
    uv = subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, *args, *sorted(urls)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(uv.stdout)
    uv.check_returncode()
    for name, version in expected.items():
        if pip.get(name) != version or f" + {name}=={version}" not in uv.stdout.splitlines():
            raise ValueError(f"{name}: pip and uv must resolve {version} on API {api}")


def check(nodes: Path, packs: Path, engine: dict, stable: dict, links: Path) -> dict:
    commit = git_head(nodes)
    catalog = Lockfile.from_record_json((packs / "official-packs.lock").read_text())
    projects = {}
    for path in (nodes / "packages").glob("*/pyproject.toml"):
        project = tomllib.loads(path.read_text())["project"]
        projects[project["name"]] = (path.parent, project)
    dev = engine["version"]
    previous = stable["version"]
    selected = {dev: {}, previous: {}}
    urls = {api: set() for api in selected}
    published = published_versions("dinkster-engine") & published_versions("dinkster-api")
    if not {Version(dev), Version(previous)} <= published:
        raise ValueError("selected engine and API wheels must be published")
    results = {}
    for pack in catalog.packs:
        name = pack.pack
        folder, project = projects[name]
        wheel = packs / f"{name.replace('-', '_')}-{pack.version}-py3-none-any.whl"
        if (
            pack.source != f"git:Kosinkadink/dinkster-nodes@{commit}"
            or project["version"] != pack.version
            or artifact_digest(wheel.read_bytes()) != pack.artifact_digest
        ):
            raise ValueError(f"{name}: wrong pack source, version or payload")
        manifest = folder / "dinkster-pack.toml"
        if not manifest.exists():
            shutil.copy(wheel, links)
            continue
        data = tomllib.loads(manifest.read_text())["pack"]
        floor = check_ranges(name, data["engine"], project["dependencies"], dev)
        if floor.is_devrelease and floor not in published:
            raise ValueError(f"{name}: unpublished development minimum {floor}")
        results[name] = {"minimum": str(floor), "version": pack.version}
        if name in engine["defaultPacks"] and Version(pack.version) < Version(
            engine["defaultPacks"][name]
        ):
            raise ValueError(f"{name}: below the signed default minimum")
        # Registry archives bind pack.engine. The ordinary project wheels carry
        # Requires-Dist for the API, so exercise both independent mechanisms.
        subprocess.run(["uv", "build", "--wheel", str(folder), "--out-dir", str(links)], check=True)
        digest = sha256(wheel)
        index = CandidateIndex(
            {
                "name": name,
                "version": pack.version,
                "publisher": pack.publisher,
                "engine": data["engine"],
                "wheels": [
                    {
                        "filename": wheel.name,
                        "sha256": digest,
                        "digest": pack.artifact_digest,
                        "size": wheel.stat().st_size,
                        "url": f"wheels/{digest}/{wheel.name}",
                        "tags": ["py3-none-any"],
                    }
                ],
            }
        )
        for release in (engine, stable):
            api = release["version"]
            chosen = resolve_compatible_release(
                REGISTRY, name, release["defaultPacks"].get(name, "0.0.0"), api, index=index
            )
            if api == dev and chosen.artifact_digest != pack.artifact_digest:
                raise ValueError(f"{name}: registry did not select the development candidate")
            if api == previous and not SpecifierSet(data["engine"]).contains(api, prereleases=True):
                if Version(chosen.version) >= Version(pack.version):
                    raise ValueError(f"{name}: no previous compatible Stable release")
                row = static_pack_release(REGISTRY, name, chosen.version, index=index)
                fallback, _ = static_release_wheel(REGISTRY, row)
                path = fetch_artifact(
                    (REGISTRY.endpoint,),
                    fallback.url.removeprefix(REGISTRY.endpoint + "/"),
                    links / fallback.filename,
                    fallback.sha256,
                    fallback.size,
                )
                if artifact_digest(path.read_bytes()) != chosen.artifact_digest:
                    raise ValueError(f"{name}: invalid fallback wheel")
            if chosen.version == pack.version:
                urls[api].update(d for d in project["dependencies"] if Requirement(d).url)
            selected[api][name] = chosen.version
    if missing := engine["defaultPacks"].keys() - results.keys():
        raise ValueError(f"missing default packs: {sorted(missing)}")
    for api, expected in selected.items():
        if expected:
            installers(links, api, expected, urls[api])
    return {"commit": commit, "packs": results, "resolution": selected}


if __name__ == "__main__":
    nodes, output = map(Path, sys.argv[1:])
    if (
        git_head(nodes)
        != json.loads(Path(".github/ci-siblings.json").read_bytes())["DEFAULT_PACKS_REF"]
    ):
        raise ValueError("nodes checkout differs from the engine pin")
    mirrors = ("https://releases.dinkster.org",)
    stable = discover(mirrors, "stable")
    nightly = discover(mirrors, "nightly")
    receipt = json.loads((output / "evidence.json").read_bytes())
    tools_digest = tools_reference(nightly.document["tools"])["sha256"]
    if (
        nightly.channel_envelope != (output / "nightly.json").read_bytes()
        or nightly.engine["commit"] != git_head(Path.cwd())
        or "sha256:" + receipt["engine"]["sha256"] != nightly.channel.engine_release
        or receipt["tools"]["sha256"] != tools_digest
        or sha256(output / "release-manifest.json") != receipt["engine"]["sha256"]
        or sha256(output / "tools-manifest.json") != tools_digest
    ):
        raise ValueError("signed selection no longer matches candidate")
    with tempfile.TemporaryDirectory() as directory:
        evidence = check(nodes, output / "packs", nightly.engine, stable.engine, Path(directory))
    if read_metadata(mirrors[0], "channels/nightly.json") != nightly.channel_envelope:
        raise ValueError("Nightly changed during pack checks")
    (output / "pack-resolution.json").write_text(json.dumps(evidence, indent=2) + "\n")
    frontend = nightly.engine["frontend"]
    if not isinstance(frontend, dict):
        raise ValueError("missing frontend identity")
    candidate = {
        "channel": "nightly",
        "sourceCommit": nightly.engine["commit"],
        "engineRelease": nightly.channel.engine_release,
        "toolsManifestSha256": tools_digest,
        "frontend": {key: frontend[key] for key in ("version", "sha256")},
    }
    (output / "acceptance-candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")
