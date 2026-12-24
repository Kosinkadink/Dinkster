"""Read-only preparation and resumable publication checks for one approved Stable pair.

Actions owns approval, landed-source verification, builds and all provider writes.
Use prepare before building; preflight lists only missing writes from exact built
files; check exits nonzero until every publication is present. After any uncertain
write outcome, rerun preflight rather than retrying an upload blindly.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile

from scripts.build_release import PUBLISHED_PROJECTS, sha256, wheel_metadata

# Warehouse's conservative default is 100 MiB per file, not 100 decimal MB.
PYPI_MAX_BYTES = 100 * 1024 * 1024
REPOSITORIES = {"engine": "Kosinkadink/Dinkster", "frontend": "Kosinkadink/Dinkster-Frontend"}
FRONTEND_PLATFORMS = ("manylinux_2_28_x86_64", "win_amd64", "macosx_13_0_arm64")
ReadJSON = Callable[[str], Any]


def read_json(url: str) -> Any:
    """Only an explicit 404 means absent; authentication and transport errors stop the run."""
    request = Request(url, headers={"User-Agent": "dinkster-stable", "Accept": "application/json"})
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise


def approved_request(value: dict) -> dict:
    if (
        set(value) != {"format", "engine", "frontend"}
        or value["format"] != "dinkster.stable-request/1"
    ):
        raise ValueError("expected dinkster.stable-request/1 with engine and frontend")
    for role in REPOSITORIES:
        row = value[role]
        expected = {"commit", "version"} | ({"supervisorVersion"} if role == "engine" else set())
        if not isinstance(row, dict) or set(row) != expected:
            raise ValueError(f"invalid {role} request fields")
        if not isinstance(row["commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", row["commit"]):
            raise ValueError(f"{role} requires a full landed source SHA")
        for key in expected - {"commit"}:
            if not isinstance(row[key], str) or not re.fullmatch(
                r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", row[key]
            ):
                raise ValueError(f"{role}.{key} requires X.Y.Z")
    return value


def prepare(request: dict, read: ReadJSON = read_json) -> dict:
    """Return create payloads or verified reusable objects, without mutating either repo."""
    request = approved_request(request)
    message = json.dumps(request, sort_keys=True, separators=(",", ":"))
    notes = (
        f"Stable engine {request['engine']['version']} "
        f"and frontend {request['frontend']['version']}.\n"
        f"Engine source: {request['engine']['commit']}\n"
        f"Frontend source: {request['frontend']['commit']}\n"
        f"Supervisor: {request['engine']['supervisorVersion']}\n"
    )
    result = {}
    for role, repository in REPOSITORIES.items():
        row = request[role]
        tag = f"v{row['version']}"
        base = f"https://api.github.com/repos/{repository}"
        reference = read(f"{base}/git/ref/tags/{tag}")
        annotation = {"tag": tag, "message": message, "object": row["commit"], "type": "commit"}
        if reference is not None:
            obj = reference["object"]
            if reference.get("ref") != f"refs/tags/{tag}" or obj["type"] != "tag":
                raise ValueError(f"{repository}: Stable tag must be an annotated exact ref")
            existing = read(f"{base}/git/tags/{obj['sha']}")
            if (
                existing is None
                or existing["tag"] != tag
                or existing["message"].rstrip("\n") != message
                or existing["object"]["type"] != "commit"
                or existing["object"]["sha"] != row["commit"]
            ):
                raise ValueError(f"{repository}: conflicting tag annotation or source")
        release = read(f"{base}/releases/tags/{tag}")
        payload = {
            "tag_name": tag,
            "target_commitish": row["commit"],
            "name": tag,
            "body": notes,
            "draft": False,
            "prerelease": False,
        }
        if release is not None and (
            reference is None or any(release.get(key) != value for key, value in payload.items())
        ):
            raise ValueError(f"{repository}: conflicting release identity or notes")
        result[role] = {
            "repository": repository,
            "annotation": annotation,
            "ref": {
                "ref": f"refs/tags/{tag}",
                "sha": reference["object"]["sha"] if reference else None,
            },
            "tagStatus": "reuse" if reference else "create",
            "release": payload,
            "releaseStatus": "reuse" if release else "create",
            "releaseID": release["id"] if release else None,
        }
    return {"format": "dinkster.stable-plan/1", "request": request, "repositories": result}


def built_files(request: dict, role: str, directory: Path) -> list[dict]:
    """Bind the source manifest and exact eight-wheel inventory before querying providers."""
    directory = directory.resolve()
    paths = sorted(directory.iterdir())
    if not paths or any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError(f"{role}: expected flat built files without symlinks")
    if any(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", p.name) is None for p in paths):
        raise ValueError(f"{role}: unsafe artifact name")
    row = request[role]
    manifest_name = "release-manifest.json" if role == "engine" else "frontend-manifest.json"
    manifest = json.loads((directory / manifest_name).read_bytes())
    if manifest["commit"] != row["commit"] or manifest["version"] != row["version"]:
        raise ValueError(f"{role}: built source or version differs from approved request")
    if manifest.get("format") != f"dinkster.{role}/1":
        raise ValueError(f"{role}: unsupported build manifest format")
    if role == "engine":
        expected = set()
        for name in PUBLISHED_PROJECTS:
            version = row["supervisorVersion"] if name == "dinkster-supervisor" else row["version"]
            expected.add(f"{name.replace('-', '_')}-{version}-py3-none-any.whl")
    else:
        expected = {f"dinkster_frontend-{row['version']}-py3-none-any.whl"} | {
            f"dinkster_workflow-{row['version']}-py3-none-{platform}.whl"
            for platform in FRONTEND_PLATFORMS
        }
    if {p.name for p in paths if p.suffix == ".whl"} != expected:
        raise ValueError(f"{role}: expected exactly four approved wheels")
    if role == "engine":
        artifacts = manifest["artifacts"]
        names = [artifact["name"] for artifact in artifacts]
        if (
            len(names) != len(set(names))
            or set(manifest["workspaceWheels"]) != expected
            or set(names) | {manifest_name, "SHA256SUMS"} != {p.name for p in paths}
        ):
            raise ValueError("engine: manifest inventory differs from built files")
    else:
        artifacts = [
            {"name": manifest["file"], "sha256": manifest["sha256"], "size": manifest["size"]}
        ]
        if manifest["file"] != f"dinkster_frontend-{row['version']}-py3-none-any.whl":
            raise ValueError("frontend: manifest does not identify the frontend wheel")
        if {p.name for p in paths} != expected | {manifest_name, "SHA256SUMS"}:
            raise ValueError("frontend: unexpected release assets")
    files = []
    for path in paths:
        size = path.stat().st_size
        file = {"name": path.name, "path": str(path), "size": size, "sha256": sha256(path)}
        if path.name in expected:
            name, version = wheel_metadata(path)
            if not path.name.startswith(f"{name.replace('-', '_')}-{version}-"):
                raise ValueError(f"wheel metadata differs from filename: {path.name}")
            if size > PYPI_MAX_BYTES:
                raise ValueError(f"PyPI size cap: {path.name}: {size} > {PYPI_MAX_BYTES} bytes")
            file.update(project=name, version=version, pypiRemainingBytes=PYPI_MAX_BYTES - size)
        files.append(file)
    by_name = {file["name"]: file for file in files}
    for artifact in artifacts:
        actual = by_name.get(artifact["name"])
        if actual is None or any(actual[key] != artifact[key] for key in ("size", "sha256")):
            raise ValueError(f"{role}: artifact differs from build manifest")
    checksums = (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    seen = set()
    for line in checksums:
        digest, separator, name = line.partition("  ")
        if (
            not separator
            or name in seen
            or name not in by_name
            or by_name[name]["sha256"] != digest
        ):
            raise ValueError(f"{role}: invalid SHA256SUMS")
        seen.add(name)
    required_sums = (
        set(by_name) - {"SHA256SUMS"} if role == "engine" else {manifest_name, manifest["file"]}
    )
    if not required_sums <= seen:
        raise ValueError(f"{role}: incomplete SHA256SUMS")
    return files


def preflight(request: dict, engine: Path, frontend: Path, read: ReadJSON = read_json) -> dict:
    request = approved_request(request)
    inventories = {
        role: built_files(request, role, path)
        for role, path in (("engine", engine), ("frontend", frontend))
    }
    plan = prepare(request, read)
    complete = True
    for role, files in inventories.items():
        repo = plan["repositories"][role]
        publications = {}
        for file in files:
            if "project" not in file:
                continue
            key = (file["project"], file["version"])
            if key not in publications:
                publications[key] = read(f"https://pypi.org/pypi/{key[0]}/{key[1]}/json")
            publication = publications[key]
            published = publication["urls"] if publication is not None else []
            allowed = {f["name"] for f in files if (f.get("project"), f.get("version")) == key}
            if len({p["filename"] for p in published}) != len(published) or any(
                p["filename"] not in allowed for p in published
            ):
                raise ValueError(f"PyPI version has unexpected files: {key}")
            matches = [p for p in published if p["filename"] == file["name"]]
            if matches:
                remote = matches[0]
                url = urlsplit(remote["url"])
                if (
                    remote["digests"]["sha256"] != file["sha256"]
                    or remote["size"] != file["size"]
                    or remote.get("yanked")
                    or url.scheme != "https"
                    or url.netloc != "files.pythonhosted.org"
                    or unquote(url.path.rsplit("/", 1)[-1]) != file["name"]
                    or url.query
                    or url.fragment
                ):
                    raise ValueError(f"conflicting PyPI wheel: {file['name']}")
            file["pypiStatus"] = "reuse" if matches else "upload"
        assets = []
        if repo["releaseID"] is not None:
            page = 1
            while True:
                batch = read(
                    f"https://api.github.com/repos/{repo['repository']}/releases/"
                    f"{repo['releaseID']}/assets?per_page=100&page={page}"
                )
                if not isinstance(batch, list):
                    raise ValueError("release asset listing disappeared; rerun preflight")
                assets.extend(batch)
                if len(assets) > len(files):
                    raise ValueError(f"{role}: unexpected GitHub assets")
                if len(batch) < 100:
                    break
                page += 1
        if len({a["name"] for a in assets}) != len(assets) or any(
            a["name"] not in {f["name"] for f in files} for a in assets
        ):
            raise ValueError(f"{role}: unexpected or duplicate GitHub assets")
        by_name = {asset["name"]: asset for asset in assets}
        for file in files:
            asset = by_name.get(file["name"])
            if asset is not None and (
                asset.get("state") != "uploaded"
                or asset["size"] != file["size"]
                or asset.get("digest") != f"sha256:{file['sha256']}"
            ):
                raise ValueError(f"conflicting or unverifiable GitHub asset: {file['name']}")
            file["githubStatus"] = "reuse" if asset else "upload"
        repo["files"] = files
        repo["pypiUpload"] = [f["path"] for f in files if f.get("pypiStatus") == "upload"]
        repo["githubUpload"] = [f["path"] for f in files if f["githubStatus"] == "upload"]
        complete &= (
            not repo["pypiUpload"] and not repo["githubUpload"] and repo["tagStatus"] == "reuse"
        )
    plan["complete"] = complete
    plan["pypiMaxBytes"] = PYPI_MAX_BYTES
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("operation", choices=("prepare", "preflight", "check"))
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--engine-dist", type=Path)
    parser.add_argument("--frontend-dist", type=Path)
    args = parser.parse_args(argv)
    if args.operation != "prepare" and (args.engine_dist is None or args.frontend_dist is None):
        parser.error("preflight and check require --engine-dist and --frontend-dist")
    try:
        request = json.loads(args.request.read_bytes())
        plan = (
            prepare(request)
            if args.operation == "prepare"
            else preflight(request, args.engine_dist, args.frontend_dist)
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 1 if args.operation == "check" and not plan["complete"] else 0
    except (ValueError, OSError, KeyError, TypeError, BadZipFile) as error:
        print(f"Stable promotion refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
