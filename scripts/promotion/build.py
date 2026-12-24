"""Stamp a disposable checkout with approved versions; retain the landed source identity."""

import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path

from scripts import build_release as release
from scripts.promotion.stable import approved_request, built_files


def stamp(source: Path, request: dict, frontend: Path) -> Path:
    engine = request["engine"]
    editor = request["frontend"]
    if release.git_head(source) != engine["commit"]:
        raise ValueError("unexpected engine source")
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], cwd=source, check=True)
    built_files(request, "frontend", frontend)
    published = release.check_pypi_wheels(list(frontend.glob("*.whl")))
    manifest = json.loads((frontend / "frontend-manifest.json").read_bytes())
    pin = {k: manifest[k] for k in ("repository", "version", "sha256", "size", "engineApi")}
    pin["url"] = published[manifest["file"]]["url"]
    (source / "scripts/release_sources.json").write_text(json.dumps(pin, indent=2) + "\n")
    pins = {
        "dinkster-api": engine["version"],
        "dinkster-engine": engine["version"],
        "dinkster-frontend": editor["version"],
        "dinkster-workflow": editor["version"],
    }
    for name, path in release.workspace_projects(source).items():
        if name == "dinkster-supervisor":
            version = engine["supervisorVersion"]
        elif release.uses_engine_version(path):
            version = engine["version"]
        else:
            continue
        text = re.sub(
            r'(?m)^version = "[^"]+"$', f'version = "{version}"', path.read_text(), count=1
        )
        for package, target in pins.items():
            text = re.sub(rf'"{package}==[^"]+"', f'"{package}=={target}"', text)
        path.write_text(text)
    lock = source / "uv.lock"
    before = tomllib.loads(lock.read_text())
    subprocess.run(["uv", "lock"], cwd=source, check=True)
    after = tomllib.loads(lock.read_text())

    def externals(data: dict) -> list:
        return [p for p in data["package"] if "registry" in p["source"] and p["name"] not in pins]

    if externals(before) != externals(after):
        raise ValueError("Stable pinning changed unrelated locked dependencies")
    return frontend / manifest["file"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("frontend", type=Path)
    parser.add_argument("bases", type=Path)
    parser.add_argument("dist", type=Path)
    args = parser.parse_args()
    request = approved_request(json.loads(args.request.read_bytes()))
    args.dist.mkdir()
    source = args.source.resolve()
    wheel = stamp(source, request, args.frontend.resolve())
    release.build(
        source,
        args.dist.resolve(),
        "v" + request["engine"]["version"],
        wheel,
        base_manifests=sorted(args.bases.resolve().glob("*/manifest.json")),
    )
    # uv adds its own output-directory marker alongside the wheels.
    marker = args.dist / ".gitignore"
    if marker.exists() and marker.read_bytes() == b"*":
        marker.unlink()
    release.check_release(args.dist, 100_000_000)
    built_files(request, "engine", args.dist)
