"""Offline publication preserves immutable bytes and advances one authorized channel."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from dinkster_supervisor.environment_channel_signatures import sign_channel, verify_channel
from dinkster_supervisor.environment_tools import TOOLS_ARCHIVES
from dinkster_supervisor.security.signatures import canonical

from scripts.promotion import mirror


def record(data: bytes, media: str = "application/octet-stream") -> dict:
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "media": media}


def prepare(root: Path, channel: str, predecessor: str | None = None) -> dict:
    records = {}

    def put(key: str, value: bytes | dict, media: str = "application/octet-stream") -> dict:
        data = canonical(value) if isinstance(value, dict) else value
        path = root / (key + "index.json" if key.endswith("/") else key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        records[key] = record(data, "application/json" if isinstance(value, dict) else media)
        return records[key]

    commit = "a" * 40
    engine = {
        "format": "dinkster.engine/1",
        "repository": "Kosinkadink/Dinkster",
        "version": "0.0.24",
        "commit": commit,
        "workerProtocol": 14,
        "artifacts": [{"name": "constraints.txt", **record(b"locked inputs\n")}],
    }
    engine_hash = hashlib.sha256(canonical(engine)).hexdigest()
    engine_key = f"engine/{engine_hash}/release-manifest.json"
    put(engine_key, engine)
    put(f"engine/{engine_hash}/constraints.txt", b"locked inputs\n")
    tools = {
        "format": "dinkster.tools/1",
        "repository": "Kosinkadink/Dinkster",
        "version": "0.0.19",
        "label": "2026-12-24-0.0.19",
        "commit": commit,
        "builtAt": "2026-12-24T00:00:00Z",
        "artifacts": [{"name": name, **record(name.encode())} for name in sorted(TOOLS_ARCHIVES)],
    }
    tools_hash = hashlib.sha256(canonical(tools)).hexdigest()
    label = f"2026-12-24-0.0.19-{tools_hash[:8]}"
    tools_key = f"tools/{label}/tools-manifest.json"
    put(tools_key, tools)
    for name in sorted(TOOLS_ARCHIVES):
        put(f"tools/{label}/{name}", name.encode())
    public = (
        "https://releases.dinkster.org" if channel == "stable" else "https://nightly.dinkster.org"
    )
    if channel == "nightly":
        wheel = b"offline wheel bytes"
        wheel_hash = hashlib.sha256(wheel).hexdigest()
        filename = "dinkster-0.0.24-py3-none-any.whl"
        wheel_key = f"dev/v1/objects/{wheel_hash}/{filename}"
        put(wheel_key, wheel)
        page = canonical(
            {
                "files": [
                    dict(
                        filename=filename,
                        url=public + "/" + wheel_key,
                        size=len(wheel),
                        hashes={"sha256": wheel_hash},
                    )
                ]
            }
        )
        put("dev/v1/indexes/0.0.24/simple/dinkster/", page, "application/vnd.pypi.simple.v1+json")
        for number in range(33):
            put(f"dev/v1/snapshots/0.0.24/evidence-{number}.json", {"evidence": number})
        put(
            "dev/v1/snapshots/0.0.24/selection.json",
            {
                "format": "dinkster.staging/1",
                "producers": {
                    "engine": {"commit": commit, "version": "0.0.24", "supervisor": "0.0.19"}
                },
                "objects": {
                    key.removeprefix("dev/v1/"): row
                    for key, row in records.items()
                    if key.startswith("dev/v1/")
                },
            },
        )
    channel_doc = {
        "format": "dinkster.channel/1",
        "channel": channel,
        "minimumDesktopVersion": "0.2.5",
        "engine": {
            "version": "0.0.24",
            "release": "sha256:" + engine_hash,
            "locations": [{"type": "mirror", "path": engine_key}],
        },
        "tools": {
            "label": label,
            "sha256": tools_hash,
            "release": f"{public}/tools/{label}",
            "manifest": f"{public}/{tools_key}",
        },
        "base": {
            "linux-cpu": {
                "id": "sha256:" + "b" * 64,
                "locations": [
                    {"type": "mirror", "path": "base/linux-cpu/" + "b" * 64 + "/manifest.json"}
                ],
            }
        },
    }
    put(f"channels/{channel}.json", channel_doc)
    plan = {
        "format": "dinkster.publication/1",
        "channel": channel,
        "commit": commit,
        "engineVersion": "0.0.24",
        "toolsVersion": "0.0.19",
        "engineManifest": engine_key,
        "toolsManifest": tools_key,
        "expectedPredecessor": predecessor,
        "objects": records,
    }
    (root / "publication.json").write_bytes(canonical(plan))
    return plan


def error(status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": str(status)},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "simulated",
    )


class Store:
    def __init__(self):
        self.objects = {}
        self.writes = []
        self.reads = []
        self.fail = None
        self.race = None
        self.public_fault: Callable[[str, bytes, str], tuple[bytes, str, int]] | None = None

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise error(404)
        data, media = self.objects[Key]
        return {
            "Body": io.BytesIO(data),
            "ContentType": media,
            "ETag": '"' + hashlib.md5(data, usedforsecurity=False).hexdigest() + '"',
        }

    def put_object(self, **kwargs):
        key = kwargs["Key"]
        if self.race and key.startswith("channels/"):
            self.objects[key] = self.race
        present = self.objects.get(key)
        if kwargs.get("IfNoneMatch") == "*":
            if present:
                raise error(412)
        else:
            assert kwargs.get("IfMatch")
            if not present or kwargs["IfMatch"] != (
                '"' + hashlib.md5(present[0], usedforsecurity=False).hexdigest() + '"'
            ):
                raise error(412)
        body = kwargs["Body"]
        data = body if isinstance(body, bytes) else body.read()
        self.objects[key] = data, kwargs["ContentType"]
        self.writes.append(key)
        if self.fail == key:
            self.fail = None
            raise TimeoutError("response lost after durable write")

    def connection(self, host, timeout):
        store = self

        class Connection:
            def request(self, method, path, headers):
                assert method == "GET" and headers == {"Cache-Control": "no-cache"}
                self.key = path[1:]
                store.reads.append((host, self.key))

            def getresponse(self):
                data, media = store.objects[self.key]
                status = 200
                if store.public_fault:
                    data, media, status = store.public_fault(self.key, data, media)
                headers = Message()
                headers["Content-Type"] = media
                return SimpleNamespace(status=status, headers=headers, read=io.BytesIO(data).read)

            def close(self):
                pass

        return Connection()


@pytest.fixture
def publication(tmp_path, monkeypatch):
    # No test can accidentally use HTTP, production credentials or a production key.
    private_keys = {channel: Ed25519PrivateKey.generate() for channel in mirror.HOSTS}
    trusted = {}
    for channel in mirror.HOSTS:
        key = private_keys[channel]
        public = key.public_key().public_bytes_raw()
        key_id = "sha256:" + hashlib.sha256(public).hexdigest()
        trusted[key_id] = public
        monkeypatch.setattr(
            mirror.channel_signatures,
            "CHANNEL_KEYS" if channel == "stable" else "NIGHTLY_CHANNEL_KEYS",
            {key_id: public},
            raising=False,
        )
        prefix = "DINKSTER_" + channel.upper() + "_"
        values = {
            "R2_ACCOUNT_ID": "1" * 32,
            "R2_BUCKET": channel + "-test",
            "R2_ACCESS_KEY_ID": channel + "-access",
            "R2_SECRET_ACCESS_KEY": channel + "-secret",
            "CHANNEL_KEY_ID": key_id,
            "CHANNEL_SIGNING_KEY": key.private_bytes(
                Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()
            ).decode(),
        }
        for name, value in values.items():
            monkeypatch.setenv(prefix + name, value)
    store = Store()

    def client(service, **kwargs):
        assert service == "s3"
        assert kwargs["aws_access_key_id"] == kwargs["aws_secret_access_key"].replace(
            "secret", "access"
        )
        assert kwargs["config"].retries == {"total_max_attempts": 1}
        return store

    monkeypatch.setattr(mirror.boto3, "client", client)
    monkeypatch.setattr(mirror.http.client, "HTTPSConnection", store.connection)
    return tmp_path, store, private_keys["nightly"], trusted


def run(root: Path, channel: str) -> str:
    approved = hashlib.sha256((root / "publication.json").read_bytes()).hexdigest()
    return mirror.publish(root, channel, approved)


@pytest.mark.parametrize("channel", ["stable", "nightly"])
def test_publication_and_rerun_preserve_bytes_and_publish_only_authorized_channel(
    publication, channel
):
    root, store, _, keys = publication
    plan = prepare(root, channel)
    identity = run(root, channel)
    channel_key = f"channels/{channel}.json"
    published = store.objects.copy()
    assert store.writes[-1] == channel_key
    assert set(store.writes) == set(plan["objects"])
    index_key = "dev/v1/indexes/0.0.24/simple/dinkster/"
    if channel == "nightly":
        assert store.objects[index_key] == (
            (root / index_key / "index.json").read_bytes(),
            "application/vnd.pypi.simple.v1+json",
        )
    else:
        assert not any(key.startswith("dev/") for key in store.objects)
    assert index_key + "index.json" not in store.objects
    expected_host = "releases.dinkster.org" if channel == "stable" else "nightly.dinkster.org"
    assert {host for host, _ in store.reads} == {expected_host}
    envelope = store.objects[channel_key][0]
    assert hashlib.sha256(envelope).hexdigest() == identity
    assert verify_channel(envelope, channel, keys=keys) == json.loads(
        (root / channel_key).read_bytes()
    )
    assert run(root, channel) == identity
    assert store.objects == published
    assert store.writes.count(channel_key) == 1


def test_shared_channel_trust_is_refused_before_storage_access(publication, monkeypatch):
    root, store, _, keys = publication
    prepare(root, "nightly")
    monkeypatch.setattr(mirror.channel_signatures, "CHANNEL_KEYS", keys)
    with pytest.raises(ValueError, match="independently pinned"):
        run(root, "nightly")
    assert not store.writes and not store.reads


def test_stable_receipt_cannot_write_a_development_object(publication):
    root, store, _, _ = publication
    plan = prepare(root, "stable")
    key = "dev/v1/objects/extra"
    (root / key).parent.mkdir(parents=True)
    (root / key).write_bytes(b"extra")
    plan["objects"][key] = record(b"extra")
    (root / "publication.json").write_bytes(canonical(plan))
    with pytest.raises(ValueError, match="development objects"):
        run(root, "stable")
    assert not store.writes and not store.reads


@pytest.mark.parametrize("point", ["immutable", "channel", "readback"])
def test_interrupted_publication_recovers_without_overwriting(publication, point):
    root, store, _, _ = publication
    plan = prepare(root, "nightly")
    failed_key = plan["engineManifest"] if point == "immutable" else "channels/nightly.json"
    if point == "readback":
        store.public_fault = lambda key, data, media: (
            data,
            media,
            503 if key == failed_key else 200,
        )
    else:
        store.fail = failed_key
    with pytest.raises((TimeoutError, ValueError)):
        run(root, "nightly")
    saved = store.objects.copy()
    if point == "immutable":
        assert "channels/nightly.json" not in saved
    store.public_fault = None
    run(root, "nightly")
    assert all(store.objects[k] == v for k, v in saved.items())
    assert store.writes.count(failed_key) == 1


def test_predecessor_digest_and_etag_guard_prevent_lost_updates(publication):
    root, store, key, _ = publication
    prepare(root, "nightly")
    document = json.loads((root / "channels/nightly.json").read_bytes())
    previous = sign_channel({**document, "minimumDesktopVersion": "0.2.4"}, "nightly", key)
    store.objects["channels/nightly.json"] = previous, "application/json"
    with pytest.raises(ValueError, match="predecessor conflict"):
        run(root, "nightly")
    assert not store.writes
    plan = json.loads((root / "publication.json").read_bytes())
    plan["expectedPredecessor"] = hashlib.sha256(previous).hexdigest()
    (root / "publication.json").write_bytes(canonical(plan))
    competitor = sign_channel({**document, "minimumDesktopVersion": "0.2.6"}, "nightly", key)
    store.race = competitor, "application/json"
    with pytest.raises(ClientError):
        run(root, "nightly")
    assert store.objects["channels/nightly.json"][0] == competitor
    assert "channels/nightly.json" not in store.writes
    store.race = None
    store.objects["channels/nightly.json"] = previous, "application/json"
    run(root, "nightly")
    assert store.objects["channels/nightly.json"][0] != previous


@pytest.mark.parametrize(
    "fault", ["bytes", "media", "redirect", "immutable-conflict", "stale-cache"]
)
def test_bad_public_objects_never_expose_a_channel(publication, monkeypatch, fault):
    root, store, _, _ = publication
    plan = prepare(root, "nightly")
    target = plan["engineManifest"]
    if fault in {"immutable-conflict", "stale-cache"}:
        store.objects[target] = b"different immutable release", "application/json"
        if fault == "stale-cache":
            approved = (root / target).read_bytes()
            store.public_fault = lambda key, data, media: (
                approved if key == target else data,
                media,
                200,
            )
    else:

        def corrupt(key, data, media):
            if key != target:
                return data, media, 200
            return {
                "bytes": (b"incorrect", media, 200),
                "media": (data, "text/plain", 200),
                "redirect": (data, media, 302),
            }[fault]

        store.public_fault = corrupt
    monkeypatch.setattr(mirror, "sign_channel", lambda *a: pytest.fail("signed before readback"))
    with pytest.raises(ValueError):
        run(root, "nightly")
    assert "channels/nightly.json" not in store.objects


@pytest.mark.parametrize(
    "fault",
    [
        "approval",
        "pair",
        "version",
        "reference",
        "extra",
        "missing",
        "key",
        "credentials",
        "channel",
        "page-hash",
        "environment",
        "cross-channel-key",
        "unprovisioned-key",
        "selection-record",
        "selection-pair",
        "selection-missing",
    ],
)
def test_invalid_candidate_or_authorization_writes_nothing(publication, monkeypatch, fault):
    root, store, _, _ = publication
    plan = prepare(root, "nightly")
    page_key = "dev/v1/indexes/0.0.24/simple/dinkster/"
    if fault == "approval":
        with pytest.raises(ValueError, match="digest"):
            mirror.publish(root, "nightly", "0" * 64)
        return
    if fault in {"pair", "version"}:
        plan["commit" if fault == "pair" else "toolsVersion"] = "wrong"
    elif fault == "reference":
        row = plan["objects"][plan["engineManifest"]]
        row["sha256"] = "f" * 64
    elif fault == "extra":
        (root / "unreviewed").write_bytes(b"extra")
    elif fault == "missing":
        plan["objects"].pop(plan["engineManifest"])
    elif fault == "key":
        monkeypatch.setenv("DINKSTER_NIGHTLY_CHANNEL_KEY_ID", "sha256:" + "f" * 64)
    elif fault == "cross-channel-key":
        # Even both swapped protected settings cannot authorize the other channel's pin.
        for field in ("CHANNEL_KEY_ID", "CHANNEL_SIGNING_KEY"):
            monkeypatch.setenv(
                "DINKSTER_NIGHTLY_" + field, mirror.os.environ["DINKSTER_STABLE_" + field]
            )
    elif fault == "unprovisioned-key":
        monkeypatch.setattr(mirror.channel_signatures, "NIGHTLY_CHANNEL_KEYS", {})
    elif fault == "credentials":
        monkeypatch.delenv("DINKSTER_NIGHTLY_R2_SECRET_ACCESS_KEY")
    elif fault == "channel":
        plan["channel"] = "stable"
    elif fault in {"page-hash", "environment"}:
        path = root / page_key / "index.json"
        page = json.loads(path.read_bytes())
        if fault == "page-hash":
            page["files"][0]["hashes"]["sha256"] = "0" * 64
        else:
            page["files"][0]["url"] = page["files"][0]["url"].replace(
                "nightly.dinkster.org", "releases.dinkster.org"
            )
        path.write_bytes(canonical(page))
        plan["objects"][page_key].update(
            record(path.read_bytes(), "application/vnd.pypi.simple.v1+json")
        )
    if fault in {
        "page-hash",
        "environment",
        "selection-record",
        "selection-pair",
        "selection-missing",
    }:
        selection_key = "dev/v1/snapshots/0.0.24/selection.json"
        path = root / selection_key
        selection = json.loads(path.read_bytes())
        if fault == "selection-record":
            selection["objects"]["snapshots/0.0.24/evidence-32.json"]["media"] = "text/plain"
        elif fault == "selection-pair":
            selection["producers"]["engine"]["supervisor"] = "0.0.18"
        elif fault == "selection-missing":
            selection["objects"].pop("snapshots/0.0.24/evidence-32.json")
        else:
            selection["objects"][page_key.removeprefix("dev/v1/")] = plan["objects"][page_key]
        path.write_bytes(canonical(selection))
        plan["objects"][selection_key] = record(path.read_bytes(), "application/json")
    (root / "publication.json").write_bytes(canonical(plan))
    with pytest.raises((ValueError, KeyError)):
        run(root, "nightly")
    assert not store.writes
