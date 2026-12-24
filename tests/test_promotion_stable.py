"""Exercise Stable publication and recovery through simulated providers only."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import zipfile
from email.message import Message
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts.promotion import stable


class Providers:
    def __init__(self):
        self.documents = {}
        self.calls = []
        self.writes = []
        self.interrupt = None

    def open(self, request, *, timeout):
        if request.get_method() != "GET":
            return self.write(request)
        if urlsplit(request.full_url).netloc == "pypi.org":
            assert not request.has_header("Authorization")
        assert timeout > 0
        url = request.full_url
        self.calls.append(url)
        if url not in self.documents:
            raise HTTPError(url, 404, "absent", Message(), None)
        value = self.documents[url]
        if isinstance(value, Exception):
            raise value
        return io.BytesIO(json.dumps(value).encode())

    def write(self, request):
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer fake-test-token"
        url = request.full_url
        self.writes.append(url)
        base, _, endpoint = url.partition("/repos/")
        repository = "/".join(endpoint.split("/")[:2])
        api = f"https://api.github.com/repos/{repository}"
        payload = request.data
        assert isinstance(payload, bytes)
        if base == "https://uploads.github.com":
            name = parse_qs(urlsplit(url).query)["name"][0]
            key = f"{api}/releases/10/assets?per_page=100&page=1"
            if any(a["name"] == name for a in self.documents[key]):
                raise HTTPError(url, 422, "already exists", Message(), None)
            result = {
                "name": name,
                "size": len(payload),
                "state": "uploaded",
                "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
            }
            self.documents[key].append(result)
        else:
            data = json.loads(payload)
            if url.endswith("/git/tags"):
                sha = hashlib.sha256(payload).hexdigest()[:40]
                result = {
                    "sha": sha,
                    "tag": data["tag"],
                    "message": data["message"],
                    "object": {"sha": data["object"], "type": data["type"]},
                }
                self.documents[f"{api}/git/tags/{sha}"] = result
            elif url.endswith("/git/refs"):
                key = f"{api}/git/ref/{data['ref'].removeprefix('refs/')}"
                if key in self.documents:
                    raise HTTPError(url, 422, "already exists", Message(), None)
                result = {"ref": data["ref"], "object": {"sha": data["sha"], "type": "tag"}}
                self.documents[key] = result
            else:
                assert url.endswith("/releases")
                key = f"{api}/releases/tags/{data['tag_name']}"
                assert key not in self.documents
                result = {**data, "id": 10}
                self.documents[key] = result
                self.documents[f"{api}/releases/10/assets?per_page=100&page=1"] = []
        if self.interrupt and self.interrupt in url:
            self.interrupt = None
            raise OSError("simulated lost response after successful write")
        return io.BytesIO(json.dumps(result).encode())


def identity(path):
    return {
        "name": path.name,
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def manifest(directory, role, request):
    wheels = sorted(directory.glob("*.whl"))
    row = request[role]
    value = {"commit": row["commit"], "version": row["version"]}
    if role == "engine":
        value.update(
            format="dinkster.engine/1",
            workspaceWheels=[p.name for p in wheels],
            artifacts=[identity(p) for p in wheels],
        )
        name = "release-manifest.json"
    else:
        wheel = next(directory.glob("dinkster_frontend-*.whl"))
        file = identity(wheel)
        value.update(
            format="dinkster.frontend/1",
            file=file["name"],
            size=file["size"],
            sha256=file["sha256"],
        )
        name = "frontend-manifest.json"
    path = directory / name
    path.write_text(json.dumps(value))
    checked = [*wheels, path]
    (directory / "SHA256SUMS").write_text(
        "".join(f"{identity(p)['sha256']}  {p.name}\n" for p in checked)
    )


@pytest.fixture
def release(tmp_path, monkeypatch):
    request = {
        "format": "dinkster.stable-request/1",
        "engine": {"commit": "1" * 40, "version": "1.2.3", "supervisorVersion": "0.8.2"},
        "frontend": {"commit": "a" * 40, "version": "2.4.6"},
    }
    engine, frontend = tmp_path / "engine", tmp_path / "frontend"
    for directory, role, projects in (
        (
            engine,
            "engine",
            [
                (name, "py3-none-any")
                for name in ("dinkster", "dinkster-api", "dinkster-engine", "dinkster-supervisor")
            ],
        ),
        (
            frontend,
            "frontend",
            [
                ("dinkster-frontend", "py3-none-any"),
                ("dinkster-workflow", "py3-none-manylinux_2_28_x86_64"),
                ("dinkster-workflow", "py3-none-win_amd64"),
                ("dinkster-workflow", "py3-none-macosx_13_0_arm64"),
            ],
        ),
    ):
        directory.mkdir()
        for project, tag in projects:
            version = "0.8.2" if project == "dinkster-supervisor" else request[role]["version"]
            name = project.replace("-", "_")
            with zipfile.ZipFile(directory / f"{name}-{version}-{tag}.whl", "w") as wheel:
                wheel.writestr(
                    f"{name}-{version}.dist-info/METADATA",
                    f"Metadata-Version: 2.1\nName: {project}\nVersion: {version}\n",
                )
        manifest(directory, role, request)
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request))
    providers = Providers()
    for project in (
        "dinkster",
        "dinkster-api",
        "dinkster-engine",
        "dinkster-supervisor",
        "dinkster-frontend",
        "dinkster-workflow",
    ):
        providers.documents[f"https://pypi.org/pypi/{project}/json"] = {"releases": {}}
    monkeypatch.setattr(stable, "urlopen", providers.open)
    monkeypatch.setattr(stable, "build_opener", lambda *args: providers)
    monkeypatch.setenv("GH_TOKEN", "fake-test-token")
    return request, request_path, engine, frontend, providers


def invoke(release, capsys, operation):
    _, request_path, engine, frontend, _ = release
    code = stable.main(
        [
            operation,
            "--request",
            str(request_path),
            "--engine-dist",
            str(engine),
            "--frontend-dist",
            str(frontend),
        ]
    )
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if captured.out else captured.err


def publish_tags(release, plan):
    request, _, _, _, providers = release
    for role, repo in plan["repositories"].items():
        base = f"https://api.github.com/repos/{repo['repository']}"
        tag = f"v{request[role]['version']}"
        providers.documents[f"{base}/git/ref/tags/{tag}"] = {
            "ref": f"refs/tags/{tag}",
            "object": {"type": "tag", "sha": "b" * 40},
        }
        providers.documents[f"{base}/git/tags/{'b' * 40}"] = {
            "tag": tag,
            "message": json.dumps(request, sort_keys=True, separators=(",", ":")),
            "object": {"type": "commit", "sha": request[role]["commit"]},
        }
        providers.documents[f"{base}/releases/tags/{tag}"] = {**repo["release"], "id": 10}
        providers.documents[f"{base}/releases/10/assets?per_page=100&page=1"] = []


def publish_file(providers, repository, file, *, pypi=True, github=True):
    if pypi and "project" in file:
        url = f"https://pypi.org/pypi/{file['project']}/{file['version']}/json"
        row = {
            "filename": file["name"],
            "size": file["size"],
            "digests": {"sha256": file["sha256"]},
            "yanked": False,
            "url": f"https://files.pythonhosted.org/packages/{file['name']}",
        }
        providers.documents.setdefault(url, {"urls": []})["urls"].append(row)
        project = providers.documents[f"https://pypi.org/pypi/{file['project']}/json"]
        project["releases"].setdefault(file["version"], []).append(copy.deepcopy(row))
    if github:
        url = f"https://api.github.com/repos/{repository}/releases/10/assets?per_page=100&page=1"
        providers.documents[url].append(
            {
                "name": file["name"],
                "size": file["size"],
                "state": "uploaded",
                "digest": f"sha256:{file['sha256']}",
            }
        )


def test_cli_prepares_pair_and_resumes_only_missing_exact_files(release, capsys):
    code, plan = invoke(release, capsys, "prepare")
    assert code == 0
    assert plan["repositories"]["engine"]["annotation"]["object"] == "1" * 40
    assert plan["repositories"]["frontend"]["annotation"]["tag"] == "v2.4.6"
    assert json.loads(plan["repositories"]["engine"]["annotation"]["message"]) == release[0]
    assert plan["repositories"]["engine"]["release"]["body"].startswith(
        "Stable engine 1.2.3 and frontend 2.4.6.\n"
    )
    code, fresh = invoke(release, capsys, "check")
    assert code == 1 and fresh["complete"] is False
    assert fresh["scope"] == "pair" and set(fresh["repositories"]) == {"engine", "frontend"}
    assert sum(len(r["pypiUpload"]) for r in fresh["repositories"].values()) == 8
    publish_tags(release, plan)
    providers = release[-1]
    for repo in fresh["repositories"].values():
        # Interrupted run: one platform of a multi-wheel version and one engine wheel exist.
        file = next(
            f for f in repo["files"] if f.get("project") in {"dinkster-api", "dinkster-workflow"}
        )
        publish_file(providers, repo["repository"], file)
    code, resumed = invoke(release, capsys, "preflight")
    assert code == 0 and resumed["complete"] is False
    for repo in resumed["repositories"].values():
        assert repo["tagStatus"] == repo["releaseStatus"] == "reuse"
        assert len(repo["pypiUpload"]) == 3
        for file in repo["files"]:
            assert file.get("pypiRemainingBytes", 0) >= 0
            publish_file(
                providers,
                repo["repository"],
                file,
                pypi=file.get("pypiStatus") == "upload",
                github=file["githubStatus"] == "upload",
            )
    code, completed = invoke(release, capsys, "check")
    assert code == 0 and completed["complete"] is True
    assert all(
        not r["pypiUpload"] and not r["githubUpload"] for r in completed["repositories"].values()
    )
    assert invoke(release, capsys, "check")[1] == completed


@pytest.mark.parametrize("conflict", ["lightweight", "target", "annotation", "notes", "prerelease"])
def test_conflicting_existing_pair_is_not_reused(release, capsys, conflict):
    plan = invoke(release, capsys, "prepare")[1]
    publish_tags(release, plan)
    documents = release[-1].documents
    base = "https://api.github.com/repos/Kosinkadink/Dinkster-Frontend"
    if conflict == "lightweight":
        documents[f"{base}/git/ref/tags/v2.4.6"]["object"]["type"] = "commit"
    elif conflict == "target":
        documents[f"{base}/git/tags/{'b' * 40}"]["object"]["sha"] = "f" * 40
    elif conflict == "annotation":
        documents[f"{base}/git/tags/{'b' * 40}"]["message"] = "{}"
    else:
        documents[f"{base}/releases/tags/v2.4.6"][
            "body" if conflict == "notes" else "prerelease"
        ] = "different"
    code, error = invoke(release, capsys, "preflight")
    assert code == 2 and "refused" in error


@pytest.mark.parametrize("conflict", ["hash", "size", "yanked", "extra", "asset", "no-digest"])
def test_conflicting_partial_publication_never_yields_an_upload_plan(release, capsys, conflict):
    plan = invoke(release, capsys, "preflight")[1]
    publish_tags(release, plan)
    repo = plan["repositories"]["frontend"]
    file = next(f for f in repo["files"] if f.get("project") == "dinkster-workflow")
    providers = release[-1]
    publish_file(providers, repo["repository"], file)
    pypi = providers.documents["https://pypi.org/pypi/dinkster-workflow/2.4.6/json"]["urls"][0]
    if conflict == "hash":
        pypi["digests"]["sha256"] = "0" * 64
    elif conflict == "size":
        pypi["size"] += 1
    elif conflict == "yanked":
        pypi["yanked"] = True
    elif conflict == "extra":
        pypi["filename"] = "unexpected.whl"
    else:
        asset = providers.documents[
            f"https://api.github.com/repos/{repo['repository']}/releases/10/assets?per_page=100&page=1"
        ][0]
        asset["digest"] = None if conflict == "no-digest" else "sha256:" + "f" * 64
    code, error = invoke(release, capsys, "preflight")
    assert code == 2 and "refused" in error
    assert invoke(release, capsys, "publish-github")[0] == 2
    assert not providers.writes


@pytest.mark.parametrize("mutation", ["source", "version", "bytes", "missing-wheel", "extra-file"])
def test_local_build_conflicts_fail_before_provider_access(release, capsys, mutation):
    request, _, engine, _, providers = release
    path = engine / "release-manifest.json"
    if mutation in {"source", "version"}:
        value = json.loads(path.read_bytes())
        value["commit" if mutation == "source" else "version"] = "wrong"
        path.write_text(json.dumps(value))
    elif mutation == "bytes":
        wheel = next(engine.glob("*.whl"))
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("changed", "changed")
    elif mutation == "missing-wheel":
        next(engine.glob("*.whl")).rename(engine / "wheel.not-a-wheel")
    else:
        (engine / "unexpected").write_text("extra")
    assert request["engine"]["commit"] == "1" * 40
    code, _ = invoke(release, capsys, "preflight")
    assert code == 2 and providers.calls == []


def test_exact_pypi_cap_includes_boundary_and_rejects_one_more_byte(release, capsys):
    request, _, engine, _, providers = release
    wheel = next(engine.glob("dinkster_api-*.whl"))
    # Add an uncompressed entry of exactly the size needed to reach 100 MiB.
    overhead = 2 * len("padding") + 30 + 46
    padding = 104857600 - wheel.stat().st_size - overhead
    with zipfile.ZipFile(wheel, "a") as archive:
        with archive.open("padding", "w") as handle:
            block = b"\0" * 1048576
            while padding:
                chunk = block[: min(padding, len(block))]
                handle.write(chunk)
                padding -= len(chunk)
    assert wheel.stat().st_size == 104857600
    manifest(engine, "engine", request)
    code, plan = invoke(release, capsys, "preflight")
    assert code == 0 and plan["pypiMaxBytes"] == 104857600
    file = next(f for f in plan["repositories"]["engine"]["files"] if f["name"] == wheel.name)
    assert file["pypiRemainingBytes"] == 0
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.comment = b"x"
    manifest(engine, "engine", request)
    providers.calls.clear()
    code, error = invoke(release, capsys, "preflight")
    assert code == 2 and "104857601 > 104857600" in error
    assert providers.calls == []


def test_provider_failure_is_not_treated_as_absence(release, capsys):
    url = "https://api.github.com/repos/Kosinkadink/Dinkster/git/ref/tags/v1.2.3"
    release[-1].documents[url] = HTTPError(url, 403, "forbidden", Message(), None)
    code, error = invoke(release, capsys, "prepare")
    assert code == 2 and "403" in error


@pytest.mark.parametrize(
    "role,key,value",
    [
        ("engine", "commit", "main"),
        ("frontend", "version", "2.4.6.dev1"),
        ("engine", "supervisorVersion", "0.08.2"),
    ],
)
def test_request_rejects_unpinned_sources_and_nonstable_versions(release, capsys, role, key, value):
    request = copy.deepcopy(release[0])
    request[role][key] = value
    release[1].write_text(json.dumps(request))
    assert invoke(release, capsys, "prepare")[0] == 2
    assert release[-1].calls == []


def test_resume_after_first_tag_without_either_release(release, capsys):
    plan = invoke(release, capsys, "prepare")[1]
    publish_tags(release, plan)
    documents = release[-1].documents
    # Keep only the engine's annotated tag; every later write was interrupted.
    for url in list(documents):
        if "Dinkster-Frontend" in url or "/releases/" in url:
            del documents[url]
    code, plan = invoke(release, capsys, "preflight")
    assert code == 0 and plan["complete"] is False
    assert plan["repositories"]["engine"]["tagStatus"] == "reuse"
    assert plan["repositories"]["frontend"]["tagStatus"] == "create"
    assert all(r["releaseStatus"] == "create" for r in plan["repositories"].values())


@pytest.mark.parametrize(
    "role,project", [("frontend", "dinkster-workflow"), ("engine", "dinkster-engine")]
)
def test_total_project_budget_counts_all_releases_and_only_missing_bytes(
    release, capsys, role, project
):
    plan = invoke(release, capsys, "preflight")[1]
    providers = release[-1]
    files = [f for f in plan["repositories"][role]["files"] if f.get("project") == project]
    total = sum(f["size"] for f in files)
    # A yanked historical release still consumes storage; empty deleted releases do not.
    historical = {"filename": "old.whl", "size": 10_000_000_000 - total, "yanked": True}
    versions = providers.documents[f"https://pypi.org/pypi/{project}/json"]["releases"]
    versions.update({"0.0.1": [historical], "0.0.2": []})
    publish_file(providers, plan["repositories"][role]["repository"], files[0], github=False)
    code, plan = invoke(release, capsys, "preflight")
    assert code == 0
    budget = plan["repositories"][role]["pypiProjectBudgets"][project]
    assert budget == {
        "usedBytes": 10_000_000_000 - total + files[0]["size"],
        "additionalBytes": total - files[0]["size"],
        "remainingBytes": 0,
        "maxBytes": 10_000_000_000,
    }
    current = versions[files[0]["version"]][0]
    current["digests"]["sha256"] = "0" * 64
    code, error = invoke(release, capsys, "preflight")
    assert code == 2 and "project/version metadata disagrees" in error
    current["digests"]["sha256"] = files[0]["sha256"]
    historical["size"] += 1
    code, error = invoke(release, capsys, "publish-github")
    assert code == 2 and "PyPI project size cap" in error
    assert not providers.writes


def oidc_upload(release, plan):
    for repo in plan["repositories"].values():
        for file in repo["files"]:
            if file.get("pypiStatus") == "upload":
                publish_file(release[-1], repo["repository"], file, github=False)


def test_github_write_modes_publish_exact_pair_and_rerun_without_writes(release, capsys):
    providers = release[-1]
    code, tags = invoke(release, capsys, "publish-tags")
    assert code == 0 and all(r["tagStatus"] == "reuse" for r in tags["repositories"].values())
    assert len(providers.writes) == 4
    assert invoke(release, capsys, "publish-tags")[0] == 0
    assert len(providers.writes) == 4
    plan = invoke(release, capsys, "preflight")[1]
    assert invoke(release, capsys, "publish-github")[0] == 2
    assert len(providers.writes) == 4
    oidc_upload(release, plan)
    code, published = invoke(release, capsys, "publish-github")
    assert code == 0 and published["complete"] is True
    expected_assets = sum(len(r["files"]) for r in plan["repositories"].values())
    assert len(providers.writes) == 4 + 2 + expected_assets
    previous = list(providers.writes)
    assert invoke(release, capsys, "publish-github")[1] == published
    assert providers.writes == previous


@pytest.mark.parametrize("endpoint", ["/git/refs", "/releases", "/assets?"])
def test_lost_write_response_stops_and_resume_reads_success_without_retry(
    release, capsys, endpoint
):
    providers = release[-1]
    operation = "publish-tags"
    if endpoint != "/git/refs":
        assert invoke(release, capsys, operation)[0] == 0
        oidc_upload(release, invoke(release, capsys, "preflight")[1])
        operation = "publish-github"
    providers.interrupt = endpoint
    code, error = invoke(release, capsys, operation)
    assert code == 2 and "lost response" in error
    interrupted_url = providers.writes[-1]
    assert providers.writes.count(interrupted_url) == 1
    code, plan = invoke(release, capsys, operation)
    assert code == 0
    assert providers.writes.count(interrupted_url) == 1
    if operation == "publish-github":
        assert plan["complete"] is True


def test_conflict_in_second_repository_prevents_all_tag_writes(release, capsys):
    plan = invoke(release, capsys, "prepare")[1]
    publish_tags(release, plan)
    providers = release[-1]
    for url in list(providers.documents):
        if "/repos/Kosinkadink/Dinkster/" in url:
            del providers.documents[url]
    base = "https://api.github.com/repos/Kosinkadink/Dinkster-Frontend"
    providers.documents[f"{base}/git/tags/{'b' * 40}"]["message"] = "conflicting approval"
    assert invoke(release, capsys, "publish-tags")[0] == 2
    assert not providers.writes


def test_write_mode_requires_token_without_contacting_providers(release, capsys, monkeypatch):
    monkeypatch.delenv("GH_TOKEN")
    code, error = invoke(release, capsys, "publish-tags")
    assert code == 2 and "requires GH_TOKEN" in error
    assert not release[-1].calls and not release[-1].writes


@pytest.mark.parametrize("conflict", ["budget", "wheel", "source"])
def test_frontend_only_preflight_checks_budget_and_drift_without_engine(release, capsys, conflict):
    _, request_path, engine, frontend, providers = release
    # An unusable engine build must not prevent the earlier frontend publication step.
    (engine / "release-manifest.json").write_text("not built yet")
    arguments = ["preflight", "--request", str(request_path), "--frontend-dist", str(frontend)]
    assert stable.main(arguments) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["scope"] == "frontend" and set(plan["repositories"]) == {"frontend"}
    repo = plan["repositories"]["frontend"]
    assert len(repo["pypiUpload"]) == 4
    files = [f for f in repo["files"] if f.get("project") == "dinkster-workflow"]
    assert repo["pypiProjectBudgets"]["dinkster-workflow"]["additionalBytes"] == sum(
        f["size"] for f in files
    )
    if conflict == "budget":
        providers.documents["https://pypi.org/pypi/dinkster-workflow/json"]["releases"] = {
            "0.0.1": [{"filename": "old.whl", "size": 10_000_000_000}]
        }
    elif conflict == "wheel":
        publish_file(providers, repo["repository"], files[0], github=False)
        providers.documents["https://pypi.org/pypi/dinkster-workflow/2.4.6/json"]["urls"][0][
            "digests"
        ]["sha256"] = "0" * 64
    else:
        path = frontend / "frontend-manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["commit"] = "f" * 40
        path.write_text(json.dumps(manifest))
    assert stable.main(arguments) == 2
    captured = capsys.readouterr()
    assert not captured.out and "refused" in captured.err
    assert not providers.writes
    assert not any("/repos/Kosinkadink/Dinkster/" in url for url in providers.calls)
    pypi_calls = [url for url in providers.calls if url.startswith("https://pypi.org/")]
    assert all("/dinkster-frontend/" in url or "/dinkster-workflow/" in url for url in pypi_calls)


@pytest.mark.parametrize("operation", ["check", "publish-github"])
def test_pair_completion_and_publication_require_engine_files(release, capsys, operation):
    _, request_path, _, frontend, providers = release
    with pytest.raises(SystemExit) as error:
        stable.main([operation, "--request", str(request_path), "--frontend-dist", str(frontend)])
    assert error.value.code == 2
    assert "requires --engine-dist and --frontend-dist" in capsys.readouterr().err
    assert not providers.calls and not providers.writes
