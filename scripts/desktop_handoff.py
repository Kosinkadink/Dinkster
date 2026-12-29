"""Authenticate one frozen Desktop build and return offers, never publish assets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from dinkster_supervisor import environment_channel_signatures
from dinkster_supervisor.security.signatures import canonical, parse_signed_json, verify_envelope
from packaging.version import Version

from scripts.build_release import sha256
from scripts.desktop_offers import MAX_SAFE, REPOSITORY, VERSION, desktop_minimum, desktop_offers

SIGNER = "Kosinkadink/Dinkster"
WORKFLOW = ".github/workflows/desktop-offers.yml"
PREPARE = ".github/workflows/publish-desktop.yml"
BASELINES = {"stable": "desktop-v0.2.9", "rc": "desktop-v0.2.5-rc.2"}
NOTICE = "Desktop upload "


def api(path: str, repository: str = REPOSITORY):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{repository}/{path}"]))


def pages(path: str):
    page = 1
    while True:
        rows = api(f"{path}?per_page=100&page={page}")
        if not isinstance(rows, list):
            raise ValueError("invalid GitHub page")
        yield from rows
        if len(rows) < 100:
            return
        page += 1


def download(path: str, target: Path, repository: str = REPOSITORY) -> None:
    command = ["gh", "api", f"repos/{repository}/{path}"]
    if path.startswith("contents/"):
        command.extend(["-H", "Accept: application/vnd.github.raw+json"])
    elif path.startswith("releases/assets/"):
        command.extend(["-H", "Accept: application/octet-stream"])
    with target.open("xb") as stream:
        subprocess.run(command, stdout=stream, check=True)


def positive(value: object) -> int:
    if type(value) is not int or not 0 < value <= MAX_SAFE:
        raise ValueError("expected a positive safe integer")
    return value


def check_rc_baselines(ledger: Path) -> None:
    floor = None
    for number in range(1, len(list(ledger.glob("*.json"))) + 1):
        row: dict = parse_signed_json((ledger / f"{number}.json").read_bytes())
        if row["channel"] != "rc" or positive(row["release"]) != number:
            raise ValueError("unexpected Desktop RC counter")
        manual = row.get("manualBaseline", False)
        minimum = desktop_minimum(
            row["tag"], "rc", row["minimumDesktop"], manual, row.get("maximumDesktopExclusive")
        )
        if floor is not None and minimum < floor:
            raise ValueError(f"Desktop minimum predates manual RC baseline {floor}")
        if manual:
            floor = minimum


def approval(directory: Path, channel: str, digest: str) -> dict:
    if channel not in BASELINES:
        raise ValueError("unknown Desktop channel")
    # Reserve a number before signing. A retry cannot select an older approval.
    ledger = directory / channel
    paths = {p.name for p in ledger.glob("*.json")}
    count = len(paths)
    if not count or paths != {f"{i}.json" for i in range(1, count + 1)}:
        raise ValueError("missing Desktop approval history")
    raw = (ledger / f"{count}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("dispatch does not match reviewed Desktop policy")
    policy: dict = parse_signed_json(raw)
    previous = policy["previous"]
    if not isinstance(previous, dict):
        raise ValueError("missing Desktop predecessor")
    if count == 1:
        if canonical(previous) != canonical(dict(release=0, tag=BASELINES[channel])):
            raise ValueError("expected explicit unsigned Desktop baseline")
    else:
        prior = parse_signed_json((ledger / f"{count - 1}.json").read_bytes())
        if (
            prior["release"] != count - 1
            or prior["channel"] != channel
            or positive(previous["release"]) != count - 1
            or any(previous[k] != prior[k] for k in ("tag", "sourceCommit"))
        ):
            raise ValueError("previous Desktop issuance differs from approval history")
    if policy["channel"] != channel or positive(policy["release"]) != count:
        raise ValueError("unexpected Desktop counter")
    if channel == "rc":
        check_rc_baselines(ledger)
    return policy


def previous_release(policy: dict, root: Path) -> int:
    channel = policy["channel"]
    previous = policy["previous"]
    releases = []
    for row in pages("releases"):
        tag = row["tag_name"]
        if row["draft"] or not re.fullmatch(f"desktop-v{VERSION}", tag):
            continue
        if ("-rc." in tag) != (channel == "rc"):
            continue
        if row["prerelease"] != (channel == "rc"):
            raise ValueError("Desktop release channel mismatch")
        releases.append(row)
    latest = max(releases, key=lambda r: Version(r["tag_name"][9:]))
    tag = previous["tag"]
    published = latest["tag_name"] == tag
    if (
        not re.fullmatch(f"desktop-v{VERSION}", tag)
        or ("-rc." in tag) != (channel == "rc")
        or Version(latest["tag_name"][9:]) > Version(tag[9:])
        or Version(tag[9:]) >= Version(policy["tag"][9:])
        or (channel == "stable" and api("releases/latest")["id"] != latest["id"])
    ):
        raise ValueError("Desktop predecessor moved or candidate is not newer")
    prefix = f"desktop-{channel}-"
    if previous["release"] == 0:
        if (
            not published
            or tag != BASELINES[channel]
            or any(a["name"].startswith(prefix) for r in releases for a in r["assets"])
        ):
            raise ValueError("expected an unsigned Desktop baseline")
        return 0

    targets = (("windows", "x64"), ("linux", "x64"), ("macos", "arm64"))
    names = {f"{prefix}{platform}-{arch}.json" for platform, arch in targets}
    if set(previous["sha256"]) != names:
        raise ValueError("incomplete last-issued Desktop identity")
    if not published:
        archive = root / "previous.zip"
        download(f"actions/artifacts/{positive(previous['artifactId'])}/zip", archive, SIGNER)
        if sha256(archive) != previous["artifactSha256"]:
            raise ValueError("changed last-issued Desktop ZIP")
        with zipfile.ZipFile(archive) as bundle:
            if sorted(bundle.namelist()) != sorted(names):
                raise ValueError("unexpected last-issued Desktop inventory")
            for entry in bundle.infolist():
                if entry.file_size > 128 * 1024:
                    raise ValueError("oversized Desktop predecessor")
                (root / entry.filename).write_bytes(bundle.read(entry))
    common = None
    for platform, arch in targets:
        name = f"{prefix}{platform}-{arch}.json"
        if published:
            (asset,) = [a for a in latest["assets"] if a["name"] == name]
            if positive(asset["size"]) > 128 * 1024:
                raise ValueError("oversized Desktop predecessor")
            download(f"releases/assets/{positive(asset['id'])}", root / name)
        data = (root / name).read_bytes()
        offer = verify_envelope(data, environment_channel_signatures.CHANNEL_KEYS)
        identity = {k: offer[k] for k in ("release", "commit", "notes", "compatibility")}
        if (
            len(data) > 128 * 1024
            or hashlib.sha256(data).hexdigest() != previous["sha256"][name]
            or offer["commit"] != previous["sourceCommit"]
            or positive(offer["release"]) != previous["release"]
            or canonical(parse_signed_json(data)) != data
            or offer["format"] != "dinkster.desktop/1"
            or offer["repository"] != REPOSITORY
            or offer["channel"] != channel
            or offer["version"] != tag[9:]
            or offer["platform"] != platform
            or offer["arch"] != arch
            or (common is not None and canonical(common) != canonical(identity))
        ):
            raise ValueError("mixed Desktop predecessors")
        common = identity
    return previous["release"]


def verify_upload(policy: dict) -> None:
    pin = policy["prepare"]
    run_id, attempt, job_id, artifact_id = (
        positive(pin[k]) for k in ("runId", "runAttempt", "jobId", "artifactId")
    )
    run = api(f"actions/runs/{run_id}")
    job = api(f"actions/jobs/{job_id}")
    artifact = api(f"actions/artifacts/{artifact_id}")
    source = policy["sourceCommit"]
    tag = policy["tag"]
    check = f"check-runs/{job_id}"
    repo = run["repository"]
    link = artifact["workflow_run"]
    if (
        pin["workflow"] != PREPARE
        or pin["workflowCommit"] != source
        or api(f"commits/refs%2Ftags%2F{tag}")["sha"] != source
        or repo["full_name"] != REPOSITORY
        or run["head_repository"]["full_name"] != REPOSITORY
        or run["head_repository"]["id"] != repo["id"]
        or run["id"] != run_id
        or run["path"] != PREPARE
        or run["event"] != "workflow_dispatch"
        or run["head_branch"] != "main"
        or any(
            row["run_attempt"] != attempt
            or row["head_sha"] != source
            or row["status"] != "completed"
            or row["conclusion"] != "success"
            for row in (run, job)
        )
        or job["id"] != job_id
        or job["run_id"] != run_id
        or job["name"] != "sign"
        or job["url"] != f"https://api.github.com/repos/{REPOSITORY}/actions/jobs/{job_id}"
        or job["check_run_url"] != f"https://api.github.com/repos/{REPOSITORY}/{check}"
        or artifact["id"] != artifact_id
        or artifact["name"] != "desktop-release-assets"
        or link["id"] != run_id
        or link["repository_id"] != repo["id"]
        or link["head_repository_id"] != repo["id"]
        or link["head_sha"] != source
        or artifact["digest"] != f"sha256:{pin['artifactSha256']}"
        or artifact["expired"] is not False
        or datetime.fromisoformat(artifact["expires_at"]) <= datetime.now(UTC)
    ):
        raise ValueError("unapproved Desktop producer or expired artifact")
    notices = [
        a["message"]
        for a in pages(f"{check}/annotations")
        if a["annotation_level"] == "notice" and a["message"].startswith(NOTICE)
    ]
    expected = dict(
        artifactId=artifact_id, artifactSha256=pin["artifactSha256"], sourceCommit=source, tag=tag
    )
    if notices != [NOTICE + canonical(expected).decode()]:
        raise ValueError("missing or ambiguous Desktop job upload")


def prepare(policy: dict, root: Path) -> None:
    tag, source, channel = policy["tag"], policy["sourceCommit"], policy["channel"]
    if (
        not re.fullmatch(f"desktop-v{VERSION}", tag)
        or not re.fullmatch("[a-f0-9]{40}", source)
        or channel != ("rc" if "-rc." in tag else "stable")
    ):
        raise ValueError("invalid Desktop source")
    verify_upload(policy)
    pin = policy["prepare"].copy()
    pin.pop("jobId")
    digest = pin.pop("recordSha256")
    archive = root / "desktop.zip"
    download(f"actions/artifacts/{pin['artifactId']}/zip", archive)
    if sha256(archive) != pin["artifactSha256"]:
        raise ValueError("changed Desktop Actions ZIP")
    feed = "latest" if channel == "stable" else "rc"
    version = tag[9:]
    setup = f"release/Dinkster-{version}-Setup.exe"
    pending = {
        setup,
        f"{setup}.blockmap",
        "release/desktop-release.json",
        "release/SHA256SUMS",
        f"release/{feed}.yml",
        f"linux-release/Dinkster-{version}-linux-x86_64.AppImage",
        "linux-release/desktop-linux-release.json",
        f"linux-release/{feed}-linux.yml",
        f"macos-release/Dinkster-{version}-macos-arm64.zip",
        "macos-release/desktop-macos-release.json",
    }
    files = {}
    with zipfile.ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            name = entry.orig_filename
            if (
                name not in pending
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                or not 0 < entry.file_size <= 4 * 1024**3
                or (name.endswith(".json") and entry.file_size > 1024**2)
            ):
                raise ValueError("unexpected Desktop archive member")
            pending.remove(name)
            path = root / name
            path.parent.mkdir(exist_ok=True)
            with bundle.open(entry) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            files[name] = dict(size=path.stat().st_size, sha256=sha256(path))
    record = dict(
        **pin,
        repository=REPOSITORY,
        artifactName="desktop-release-assets",
        sourceCommit=source,
        tag=tag,
        files=files,
    )
    if pending or hashlib.sha256(canonical(record)).hexdigest() != digest:
        raise ValueError("unapproved Desktop preparation record")
    sums = root / "release/SHA256SUMS"
    expected = [f"{value}  {name}" for name, value in policy["approvedArchives"].items()]
    if sums.stat().st_size > 1024 or sorted(sums.read_text().splitlines()) != sorted(expected):
        raise ValueError("Desktop checksums differ from approved installers")
    for field, path in (
        ("frontend", "scripts/frontend-release.json"),
        ("tools", "packages/desktop/src/environment-tools-release.json"),
    ):
        download(f"contents/{path}?ref={source}", root / field)
    previous = previous_release(policy, root)
    if positive(policy["release"]) != previous + 1:
        raise ValueError("unexpected Desktop counter")
    (root / "previous").write_bytes(canonical({channel: previous}))


def sign(policy: dict, root: Path) -> None:
    key = load_pem_private_key(os.environ.pop("DINKSTER_CHANNEL_SIGNING_KEY").encode(), None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("expected Ed25519 channel authority")
    offers = desktop_offers(
        root,
        key,
        tag=policy["tag"],
        channel=policy["channel"],
        commit=policy["sourceCommit"],
        release=policy["release"],
        previous_releases=json.loads((root / "previous").read_bytes()),
        minimum_desktop=policy["minimumDesktop"],
        manual_baseline=policy.get("manualBaseline", False),
        maximum_desktop_exclusive=policy.get("maximumDesktopExclusive"),
        notes=policy["notes"],
        windows_subject=policy["windowsSubject"],
        apple_team=policy["appleTeam"],
        approved_archives=policy["approvedArchives"],
        frontend=parse_signed_json((root / "frontend").read_bytes()),
        tools=parse_signed_json((root / "tools").read_bytes()),
    )
    output = root / "offers"
    output.mkdir()
    for name, data in offers.items():
        (output / name).write_bytes(data)


def announce(policy: dict, root: Path) -> None:
    fields = dict(
        artifactId=positive(int(os.environ["UPLOAD_ID"])),
        artifactSha256=os.environ["UPLOAD_SHA256"],
        sourceCommit=policy["sourceCommit"],
        tag=policy["tag"],
        channel=policy["channel"],
        release=policy["release"],
        prepareSha256=policy["prepare"]["recordSha256"],
    )
    if not re.fullmatch("[0-9a-f]{64}", os.environ["UPLOAD_SHA256"]):
        raise ValueError("invalid Desktop upload digest")
    files = {
        p.name: dict(size=p.stat().st_size, sha256=sha256(p)) for p in (root / "offers").iterdir()
    }
    record = dict(
        **fields,
        files=files,
        repository=SIGNER,
        artifactName="desktop-offers",
        workflow=WORKFLOW,
        workflowCommit=os.environ["GITHUB_SHA"],
        runId=int(os.environ["GITHUB_RUN_ID"]),
        runAttempt=int(os.environ["GITHUB_RUN_ATTEMPT"]),
    )
    print(f"::notice::{NOTICE}{canonical(fields).decode()}")
    print(f"::notice::Desktop record {hashlib.sha256(canonical(record)).hexdigest()}")
    issued: dict = {
        k: fields[k] for k in ("tag", "sourceCommit", "release", "artifactId", "artifactSha256")
    }
    issued["sha256"] = {name: row["sha256"] for name, row in files.items()}
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        print(
            "Last issued Desktop identity\n```json",
            json.dumps(issued, indent=2),
            "```",
            sep="\n",
            file=summary,
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["check-rc"]:
        check_rc_baselines(Path(".github/desktop-approvals/rc"))
        sys.exit(0)
    policy = approval(
        Path(".github/desktop-approvals"), os.environ["CHANNEL"], os.environ["APPROVAL_SHA256"]
    )
    step = sys.argv[1]
    {"prepare": prepare, "sign": sign, "announce": announce}[step](
        policy, Path(os.environ["RUNNER_TEMP"]) / "desktop-handoff"
    )
    if step == "prepare" and api("commits/main", SIGNER)["sha"] != os.environ["GITHUB_SHA"]:
        raise ValueError("stale Dinkster workflow")
