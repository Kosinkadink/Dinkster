"""Release channel authentication does not depend on its mirror or mutable selections."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_supervisor.environment_channel_signatures import sign_channel, verify_channel
from dinkster_supervisor.environment_state import EnvironmentError
from dinkster_supervisor.security.signatures import verify_envelope

from scripts import desktop_handoff as handoff
from scripts.desktop_offers import desktop_offers
from tests.fixtures.environments.build import KEY, KEYS


def _payload() -> dict[str, object]:
    return {
        "format": "dinkster.channel/1",
        "channel": "nightly",
        "engine": {"version": "0.0.8.dev17", "release": "sha256:" + "3" * 64},
        "minimumDesktopVersion": "0.2.5",
        "extensions": {"\U00010000": "\u00e9\n", "\ue000": 9_007_199_254_740_991},
    }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _signed(payload: dict[str, object], key: Ed25519PrivateKey) -> tuple[bytes, dict[str, bytes]]:
    public = key.public_key().public_bytes_raw()
    key_id = "sha256:" + hashlib.sha256(public).hexdigest()
    envelope = {
        "signed": payload,
        "signatures": [
            {
                "keyId": key_id,
                "signature": base64.b64encode(key.sign(_canonical(payload))).decode("ascii"),
            }
        ],
    }
    return _canonical(envelope), {key_id: public}


def test_channel_signatures_cover_received_fields_and_do_not_mutate_selection():
    key = Ed25519PrivateKey.generate()
    payload = _payload()
    independent, keys = _signed(payload, key)
    assert sign_channel(payload, "nightly", key) == independent
    verified = verify_channel(independent, "nightly", keys=keys)
    assert verified == payload
    overlay = {**verified, "frontend": {"version": "0.2.7"}}
    assert verify_channel(independent, "nightly", keys=keys) == payload
    assert overlay != payload
    assert payload == _payload()
    # No built-in test key or feed-provided key authorizes the same bytes.
    with pytest.raises(EnvironmentError):
        verify_channel(independent, "nightly")


@pytest.mark.parametrize(
    "attack",
    [
        "wrong-channel",
        "tampered-engine",
        "unknown-key",
        "unsigned",
        "duplicate-field",
        "pretty-json",
    ],
)
def test_channel_authentication_refuses_substitution_and_ambiguous_metadata(attack: str):
    key = Ed25519PrivateKey.generate()
    payload = _payload()
    data, keys = _signed(payload, key)
    channel = "nightly"
    if attack == "wrong-channel":
        channel = "stable"
    elif attack == "tampered-engine":
        data = data.replace(b"0.0.8.dev17", b"0.0.8.dev18")
    elif attack == "unknown-key":
        data, _ = _signed(payload, Ed25519PrivateKey.generate())
    elif attack == "unsigned":
        data = _canonical(payload)
    elif attack == "duplicate-field":
        data = data.replace(b'"channel":"nightly"', b'"channel":"stable","channel":"nightly"')
    elif attack == "pretty-json":
        data = json.dumps(json.loads(data), indent=2).encode("ascii")
    with pytest.raises(EnvironmentError):
        verify_channel(data, channel, keys=keys)


@pytest.mark.parametrize("number", [1.5, 9_007_199_254_740_992])
def test_channel_signer_refuses_numbers_that_readers_cannot_canonicalize_identically(
    number: object,
):
    payload = {**_payload(), "extension": number}
    with pytest.raises(EnvironmentError):
        sign_channel(payload, "nightly", Ed25519PrivateKey.generate())


def _native_set(tmp_path: Path, version: str):
    subject = "CN=Example, O=Example Inc"
    frontend: dict[str, object] = {
        "version": "0.2.1",
        "sha256": "f" * 64,
        "engineApi": {"min": 1, "max": 3},
    }
    tools: dict[str, object] = {"manifest": {"sha256": "a" * 64, "size": 762}, "commit": "c" * 40}
    approved: dict[str, str] = {}
    for folder, suffix, fields in [
        (
            "release",
            "-Setup.exe",
            {"publisher": subject},
        ),
        (
            "linux-release",
            "-linux-x86_64.AppImage",
            {
                "platform": {"os": "linux", "arch": "x64"},
            },
        ),
        (
            "macos-release",
            "-macos-arm64.zip",
            {
                "platform": {"os": "macos", "arch": "arm64"},
                "signed": True,
                "notarized": True,
                "team": "ABC1234567",
                "signer": "Developer ID Application: Example (ABC1234567)",
                "apple": {"status": "Accepted"},
            },
        ),
    ]:
        directory = tmp_path / folder
        directory.mkdir()
        name = f"Dinkster-{version}{suffix}"
        data = name.encode()
        approved[name] = hashlib.sha256(data).hexdigest()
        (directory / name).write_bytes(data)
        (directory / f"desktop-{folder}.json").write_text(
            json.dumps(
                {
                    **fields,
                    "frontend": frontend,
                    "tools": tools,
                    "repository": "Kosinkadink/Dinkster-Desktop",
                    "commit": "b" * 40,
                    "version": version,
                    "archive": name,
                    "sha256": approved[name],
                    "size": len(data),
                }
            )
        )

    return subject, frontend, tools, approved


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize(("channel", "version"), [("stable", "1.2.3"), ("rc", "1.2.3-rc.2")])
def test_desktop_offers_bind_the_approved_native_set(tmp_path: Path, channel: str, version: str):
    subject, frontend, tools, approved = _native_set(tmp_path, version)
    previous = {channel: 16, "rc" if channel == "stable" else "stable": 25}
    maximum = "1.2.3" if channel == "rc" else None

    def produce(requested: str, release: int = 17, *, minimum="1.2.2", manual=False):
        return desktop_offers(
            tmp_path,
            KEY,
            tag=f"desktop-v{version}",
            channel=requested,
            commit="b" * 40,
            release=release,
            previous_releases=previous,
            minimum_desktop=minimum,
            manual_baseline=manual,
            maximum_desktop_exclusive=maximum,
            notes="Release notes",
            frontend=frontend,
            tools=tools,
            windows_subject=subject,
            apple_team="ABC1234567",
            approved_archives=approved,
        )

    offers = produce(channel)
    assert set(offers) == {
        f"desktop-{channel}-{target}.json"
        for target in (
            "linux-x64",
            "macos-arm64",
            "windows-x64",
        )
    }
    for filename, data in offers.items():
        payload = verify_envelope(data, KEYS)
        assert payload["compatibility"] == {
            "minimumDesktop": "1.2.2",
            "maximumDesktopExclusive": maximum,
            "homeProtocol": 1,
            "desktopState": 1,
            "frontend": {"version": "0.2.1", "sha256": "f" * 64},
            "tools": {"manifestSha256": "a" * 64},
        }
        assert filename == f"desktop-{channel}-{payload['platform']}-{payload['arch']}.json"
        assert payload["sha256"] == approved[str(payload["archive"])]
        with pytest.raises(EnvironmentError):
            verify_channel(data, "stable")
    with pytest.raises(ValueError, match="approval"):
        produce("rc" if channel == "stable" else "stable", 26)
    with pytest.raises(ValueError, match="approval"):
        produce(channel, 16)
    with pytest.raises(ValueError, match="approval"):
        produce(channel, minimum=version)
    with pytest.raises(ValueError, match="approval"):
        produce(channel, manual=True)
    with pytest.raises(ValueError, match="approval"):
        produce(channel, minimum=version, manual=json.loads("1"))
    for folder in ("release", "linux-release", "macos-release"):
        receipt = tmp_path / folder / f"desktop-{folder}.json"
        original = receipt.read_bytes()
        for field, changed in (
            ("frontend", {**frontend, "engineApi": {"min": True, "max": 3}}),
            ("tools", {**tools, "commit": "d" * 40}),
        ):
            metadata = json.loads(original)
            del metadata[field]
            receipt.write_text(json.dumps(metadata))
            with pytest.raises(ValueError, match=field):
                produce(channel)
            receipt.write_text(json.dumps({**metadata, field: changed}))
            with pytest.raises(ValueError, match=field):
                produce(channel)
        receipt.write_bytes(original)
    windows = tmp_path / "release/desktop-release.json"
    original = windows.read_bytes()
    windows.write_text(json.dumps({**json.loads(original), "publisher": "CN=Example, O=Other"}))
    with pytest.raises(ValueError, match="Authenticode"):
        produce(channel)
    windows.write_bytes(original)
    # A replacement with a matching replacement receipt is still unauthorized.
    mac = tmp_path / "macos-release/desktop-macos-release.json"
    row = json.loads(mac.read_bytes())
    replacement = b"other installer"
    (mac.parent / row["archive"]).write_bytes(replacement)
    row.update(size=len(replacement), sha256=hashlib.sha256(replacement).hexdigest())
    mac.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="macos installer"):
        produce(channel)


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize(("channel", "version"), [("stable", "1.2.3"), ("rc", "1.2.3-rc.2")])
def test_desktop_transfer_and_last_issuance(tmp_path, monkeypatch, capsys, channel, version):
    source, tag = "b" * 40, f"desktop-v{version}"
    subject, frontend, tools, approved = _native_set(tmp_path, version)
    feed = "latest" if channel == "stable" else "rc"
    (tmp_path / f"release/{feed}.yml").write_bytes(b"windows")
    (tmp_path / f"linux-release/{feed}-linux.yml").write_bytes(b"linux")
    (tmp_path / f"release/Dinkster-{version}-Setup.exe.blockmap").write_bytes(b"map")
    (tmp_path / "release/SHA256SUMS").write_text(
        "".join(f"{value}  {name}\n" for name, value in approved.items())
    )
    frozen = tmp_path / "frozen.zip"
    files = {}
    with zipfile.ZipFile(frozen, "w") as bundle:
        for path in tmp_path.glob("*release/*"):
            name = path.relative_to(tmp_path).as_posix()
            bundle.write(path, name)
            files[name] = dict(size=path.stat().st_size, sha256=handoff.sha256(path))
    upload = dict(
        artifactId=31, artifactSha256=handoff.sha256(frozen), sourceCommit=source, tag=tag
    )
    pin = dict(
        workflow=handoff.PREPARE,
        workflowCommit=source,
        runId=11,
        runAttempt=2,
        artifactId=31,
        artifactSha256=handoff.sha256(frozen),
    )
    record = dict(
        **pin,
        repository=handoff.REPOSITORY,
        artifactName="desktop-release-assets",
        files=files,
        sourceCommit=source,
        tag=tag,
    )
    baseline = handoff.BASELINES[channel]
    policy: dict = dict(
        channel=channel,
        release=1,
        tag=tag,
        sourceCommit=source,
        previous=dict(tag=baseline, release=0),
        minimumDesktop="1.2.2",
        notes="test",
        windowsSubject=subject,
        appleTeam="ABC1234567",
        approvedArchives=approved,
        prepare=dict(**pin, jobId=21, recordSha256=hashlib.sha256(_canonical(record)).hexdigest()),
    )
    if channel == "rc":
        policy.update(manualBaseline=True, minimumDesktop=version)
    ledger = tmp_path / channel
    ledger.mkdir()
    first = ledger / "1.json"
    first.write_bytes(_canonical(policy))
    assert handoff.approval(tmp_path, channel, handoff.sha256(first)) == policy
    repo = dict(id=12, full_name=handoff.REPOSITORY)
    success = dict(status="completed", conclusion="success", run_attempt=2, head_sha=source)
    job = dict(
        **success,
        id=21,
        name="sign",
        run_id=11,
        url=f"https://api.github.com/repos/{handoff.REPOSITORY}/actions/jobs/21",
        check_run_url=f"https://api.github.com/repos/{handoff.REPOSITORY}/check-runs/21",
    )
    notices = [
        dict(annotation_level="notice", message="Desktop upload " + _canonical(upload).decode())
    ]
    latest: dict = dict(
        tag_name=baseline, prerelease=channel == "rc", draft=False, id=44, assets=[]
    )
    responses: dict = {
        "actions/runs/11": dict(
            **success,
            id=11,
            repository=repo,
            head_repository=repo,
            event="workflow_dispatch",
            head_branch="main",
            path=handoff.PREPARE,
        ),
        "actions/jobs/21": job,
        "actions/artifacts/31": dict(
            id=31,
            name="desktop-release-assets",
            expired=False,
            expires_at="2099-01-01T00:00:00Z",
            digest="sha256:" + handoff.sha256(frozen),
            workflow_run=dict(id=11, repository_id=12, head_repository_id=12, head_sha=source),
        ),
        f"commits/refs%2Ftags%2F{tag}": dict(sha=source),
        "check-runs/21/annotations?per_page=100&page=1": notices,
        "releases?per_page=100&page=1": [latest],
        "releases/latest": latest,
    }
    monkeypatch.setattr(handoff, "api", responses.__getitem__)
    downloads = {"actions/artifacts/31/zip": frozen}
    for path, value in (
        ("scripts/frontend-release.json", frontend),
        ("packages/desktop/src/environment-tools-release.json", tools),
    ):
        local = tmp_path / Path(path).name
        local.write_bytes(_canonical(value))
        downloads[f"contents/{path}?ref={source}"] = local
    monkeypatch.setattr(
        handoff, "download", lambda path, target, *args: shutil.copyfile(downloads[path], target)
    )
    responses["actions/runs/11"]["head_branch"] = tag
    with pytest.raises(ValueError, match="producer"):
        handoff.verify_upload(policy)
    responses["actions/runs/11"]["head_branch"] = "main"
    tagged = responses[f"commits/refs%2Ftags%2F{tag}"]
    tagged["sha"] = "d" * 40
    with pytest.raises(ValueError, match="producer"):
        handoff.verify_upload(policy)
    tagged["sha"] = source
    job["run_attempt"] = 1
    with pytest.raises(ValueError, match="producer"):
        handoff.verify_upload(policy)
    job["run_attempt"] = 2
    notices.append(notices[0])
    with pytest.raises(ValueError, match="ambiguous"):
        handoff.verify_upload(policy)
    notices.pop()
    root = tmp_path / "handoff"
    root.mkdir()
    handoff.prepare(policy, root)
    monkeypatch.setenv(
        "DINKSTER_CHANNEL_SIGNING_KEY",
        KEY.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
    )
    handoff.sign(policy, root)
    returned = tmp_path / "returned.zip"
    with zipfile.ZipFile(returned, "w") as bundle:
        for path in (root / "offers").iterdir():
            signed = verify_envelope(path.read_bytes(), KEYS)
            assert signed["release"] == 1
            compatibility = signed["compatibility"]
            assert isinstance(compatibility, dict)
            assert compatibility["minimumDesktop"] == policy["minimumDesktop"]
            bundle.write(path, path.name)
    summary = tmp_path / "summary"
    for key, value in dict(
        GITHUB_SHA="c" * 40,
        GITHUB_RUN_ID="101",
        GITHUB_RUN_ATTEMPT="1",
        GITHUB_STEP_SUMMARY=str(summary),
        UPLOAD_ID="55",
        UPLOAD_SHA256=handoff.sha256(returned),
    ).items():
        monkeypatch.setenv(key, value)
    handoff.announce(policy, root)
    notice, digest = capsys.readouterr().out.splitlines()
    binding = dict(
        artifactId=55,
        artifactSha256=handoff.sha256(returned),
        sourceCommit=source,
        tag=tag,
        channel=channel,
        release=1,
        prepareSha256=policy["prepare"]["recordSha256"],
    )
    assert notice == "::notice::Desktop upload " + _canonical(binding).decode()
    result = dict(
        **binding,
        workflow=handoff.WORKFLOW,
        workflowCommit="c" * 40,
        runId=101,
        runAttempt=1,
        repository=handoff.SIGNER,
        artifactName="desktop-offers",
        files={
            p.name: dict(size=p.stat().st_size, sha256=handoff.sha256(p))
            for p in (root / "offers").iterdir()
        },
    )
    assert digest == "::notice::Desktop record " + hashlib.sha256(_canonical(result)).hexdigest()
    previous = json.loads(summary.read_text().split("```json\n")[1].split("```")[0])
    second = ledger / "2.json"
    candidate = "desktop-v1.2.4" + ("-rc.1" if channel == "rc" else "")
    second.write_bytes(
        _canonical(
            {
                **policy,
                "previous": previous,
                "release": 2,
                "tag": candidate,
                "manualBaseline": False,
            }
        )
    )
    with pytest.raises(ValueError, match="dispatch"):
        handoff.approval(tmp_path, channel, handoff.sha256(first))
    next_policy = handoff.approval(tmp_path, channel, handoff.sha256(second))
    downloads["actions/artifacts/55/zip"] = returned
    assert handoff.previous_release(next_policy, root) == 1
    latest["tag_name"] = tag
    for i, path in enumerate((root / "offers").iterdir(), 1):
        latest["assets"].append(dict(id=i, name=path.name, size=path.stat().st_size))
        downloads[f"releases/assets/{i}"] = path
    assert handoff.previous_release(next_policy, tmp_path) == 1
    next_policy["previous"]["sha256"][f"desktop-{channel}-linux-x64.json"] = "0" * 64
    with pytest.raises(ValueError, match="mixed"):
        handoff.previous_release(next_policy, tmp_path)


def test_rc_approval_preserves_manual_floor_across_automatic_updates(tmp_path):
    ledger = tmp_path / "rc"
    ledger.mkdir()
    previous = dict(tag=handoff.BASELINES["rc"], release=0)
    for release in range(1, 6):
        version = f"0.2.10-rc.{release}"
        identity = dict(tag=f"desktop-v{version}", release=release, sourceCommit="a" * 40)
        policy = dict(**identity, channel="rc", previous=previous, minimumDesktop="0.2.9")
        if release == 3:
            policy.update(manualBaseline=True, minimumDesktop=version)
        path = ledger / f"{release}.json"
        if release > 3:
            policy["minimumDesktop"] = "0.2.10-rc.2"
            path.write_bytes(_canonical(policy))
            with pytest.raises(ValueError, match="manual RC baseline"):
                handoff.approval(tmp_path, "rc", handoff.sha256(path))
            policy["minimumDesktop"] = "0.2.10-rc.3"
        path.write_bytes(_canonical(policy))
        assert handoff.approval(tmp_path, "rc", handoff.sha256(path)) == policy
        previous = identity
