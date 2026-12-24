"""Prepare, check and publish GitHub objects for one approved Stable pair.

Actions owns approval, landed-source verification, builds and PyPI OIDC uploads.
Use prepare before building; preflight lists only missing writes from exact built
files; check exits nonzero until every publication is present. After any uncertain
write outcome, rerun preflight rather than retrying an upload blindly. Explicit
publish-tags and publish-github modes require GH_TOKEN and never replace objects.
Preflight accepts frontend files alone before the engine is built; check and
publish-github always require both distributions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
from zipfile import BadZipFile

from scripts.build_release import PUBLISHED_PROJECTS, sha256, wheel_metadata

# Warehouse's conservative default is 100 MiB per file, not 100 decimal MB.
PYPI_MAX_BYTES = 100 * 1024 * 1024
PYPI_PROJECT_MAX_BYTES = 10_000_000_000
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


def prepare(
    request: dict, read: ReadJSON = read_json, *, roles: tuple[str, ...] = ("engine", "frontend")
) -> dict:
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
    for role in roles:
        repository = REPOSITORIES[role]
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


def preflight(
    request: dict, engine: Path | None, frontend: Path, read: ReadJSON = read_json
) -> dict:
    request = approved_request(request)
    inventories = {
        role: built_files(request, role, path)
        for role, path in (("engine", engine), ("frontend", frontend))
        if path is not None
    }
    plan = prepare(request, read, roles=tuple(inventories))
    plan["scope"] = "frontend" if engine is None else "pair"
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
        budgets = {}
        for project in sorted({f["project"] for f in files if "project" in f}):
            publication = read(f"https://pypi.org/pypi/{project}/json")
            releases = publication["releases"] if publication is not None else {}
            sizes = [item["size"] for rows in releases.values() for item in rows]
            if any(type(size) is not int or size < 0 for size in sizes):
                raise ValueError(f"invalid PyPI project sizes: {project}")
            used = sum(sizes)
            additional = 0
            for file in (f for f in files if f.get("project") == project):
                matches = [
                    p for p in releases.get(file["version"], []) if p["filename"] == file["name"]
                ]
                identical = len(matches) == 1 and (
                    matches[0]["size"] == file["size"]
                    and matches[0]["digests"]["sha256"] == file["sha256"]
                    and not matches[0].get("yanked")
                )
                if bool(matches) != (file["pypiStatus"] == "reuse") or (matches and not identical):
                    raise ValueError(f"PyPI project/version metadata disagrees: {file['name']}")
                additional += 0 if identical else file["size"]
            remaining = PYPI_PROJECT_MAX_BYTES - used - additional
            if remaining < 0:
                raise ValueError(
                    f"PyPI project size cap: {project}: {used} + {additional} "
                    f"> {PYPI_PROJECT_MAX_BYTES} bytes"
                )
            budgets[project] = {
                "usedBytes": used,
                "additionalBytes": additional,
                "remainingBytes": remaining,
                "maxBytes": PYPI_PROJECT_MAX_BYTES,
            }
        repo["pypiProjectBudgets"] = budgets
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


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("refusing authenticated GitHub redirect")


def github_json(url: str, token: str, payload: dict | bytes | None = None) -> Any:
    """One authenticated request, with no redirect, retry, overwrite or deletion path."""
    target = urlsplit(url)
    if target.scheme != "https" or target.netloc not in {"api.github.com", "uploads.github.com"}:
        raise ValueError("refusing credentials outside GitHub")
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "dinkster-stable",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if isinstance(payload, dict):
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    else:
        data = payload
        headers["Content-Type"] = "application/octet-stream"
    try:
        with build_opener(NoRedirect()).open(
            Request(url, data=data, headers=headers), timeout=60
        ) as response:
            return json.load(response)
    except HTTPError as error:
        if payload is None and error.code == 404:
            return None
        raise


def publish(request: dict, operation: str, engine: Path | None, frontend: Path | None) -> dict:
    token = os.environ.get("GH_TOKEN")
    if not token:
        raise ValueError("GitHub publication requires GH_TOKEN")

    def read(url: str) -> Any:
        return (
            github_json(url, token) if urlsplit(url).netloc == "api.github.com" else read_json(url)
        )

    if operation == "publish-tags":
        plan = prepare(request, read)
        for repo in plan["repositories"].values():
            if repo["tagStatus"] == "create":
                base = f"https://api.github.com/repos/{repo['repository']}"
                annotation = github_json(f"{base}/git/tags", token, repo["annotation"])
                github_json(
                    f"{base}/git/refs", token, {"ref": repo["ref"]["ref"], "sha": annotation["sha"]}
                )
        return prepare(request, read)
    if engine is None or frontend is None:
        raise ValueError("GitHub assets require both built directories")
    plan = preflight(request, engine, frontend, read)
    if any(
        repo["pypiUpload"] or repo["tagStatus"] != "reuse" for repo in plan["repositories"].values()
    ):
        raise ValueError("publish tags and complete PyPI OIDC uploads before GitHub assets")
    for repo in plan["repositories"].values():
        if repo["releaseStatus"] == "create":
            github_json(
                f"https://api.github.com/repos/{repo['repository']}/releases",
                token,
                repo["release"],
            )
    plan = preflight(request, engine, frontend, read)
    for role in REPOSITORIES:
        current = plan["repositories"][role]
        for file in current["files"]:
            if file["githubStatus"] != "upload":
                continue
            path = Path(file["path"])
            data = path.read_bytes()
            if (
                path.is_symlink()
                or len(data) != file["size"]
                or hashlib.sha256(data).hexdigest() != file["sha256"]
            ):
                raise ValueError(f"built artifact changed before upload: {file['name']}")
            # A racing upload fails at GitHub's unique asset name; never use a replacement API.
            github_json(
                f"https://uploads.github.com/repos/{current['repository']}/releases/"
                f"{current['releaseID']}/assets?name={quote(file['name'], safe='')}",
                token,
                data,
            )
    return preflight(request, engine, frontend, read)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "operation", choices=("prepare", "preflight", "check", "publish-tags", "publish-github")
    )
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--engine-dist", type=Path)
    parser.add_argument("--frontend-dist", type=Path)
    args = parser.parse_args(argv)
    if args.operation in {"check", "publish-github"} and (
        args.engine_dist is None or args.frontend_dist is None
    ):
        parser.error("this operation requires --engine-dist and --frontend-dist")
    if args.operation == "preflight" and args.frontend_dist is None:
        parser.error("preflight requires --frontend-dist; add --engine-dist for the full pair")
    try:
        request = json.loads(args.request.read_bytes())
        plan = (
            publish(request, args.operation, args.engine_dist, args.frontend_dist)
            if (args.operation.startswith("publish-"))
            else (
                prepare(request)
                if args.operation == "prepare"
                else preflight(request, args.engine_dist, args.frontend_dist)
            )
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 1 if args.operation == "check" and not plan["complete"] else 0
    except (ValueError, OSError, KeyError, TypeError, BadZipFile) as error:
        print(f"Stable promotion refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
