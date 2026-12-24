"""Publish one digest-approved candidate, exposing its signed channel last.

publication.json is canonical JSON with format dinkster.publication/1, channel,
commit, engineVersion, toolsVersion, engineManifest, toolsManifest,
expectedPredecessor (SHA256 hex or null), and objects. Each object has sha256,
size and media. Files occupy their object keys; a key ending in / uses index.json
inside that directory. The inventory includes the unsigned channel. The CLI
digest approves this entire document, including the predecessor and inventory.

Only DINKSTER_{STABLE,NIGHTLY}_R2_{ACCOUNT_ID,BUCKET,ACCESS_KEY_ID,SECRET_ACCESS_KEY}
and DINKSTER_{STABLE,NIGHTLY}_CHANNEL_{SIGNING_KEY,KEY_ID} for the selected channel
are read. The PEM private key must match that channel's supervisor trust map;
KEY_ID confirms the pin and cannot introduce a trusted key. Missing pins refuse
publication. The unsigned channel must include channel and omit signature.
Development objects require snapshots/<engineVersion>/selection.json under
dev/v1/. Its staging inventory must exactly cover the other development objects.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import re
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from dinkster_supervisor import environment_channel_signatures as channel_signatures
from dinkster_supervisor.environment_artifacts import (
    artifact_rows,
    validate_manifest,
)
from dinkster_supervisor.environment_channel_signatures import (
    sign_channel,
    verify_channel,
)
from dinkster_supervisor.environment_frontend import select_frontend
from dinkster_supervisor.environment_state import Channel
from dinkster_supervisor.environment_tools import tools_reference, validate_tools_manifest
from dinkster_supervisor.security.signatures import canonical, parse_signed_json

HOSTS = {"stable": "releases.dinkster.org", "nightly": "nightly.dinkster.org"}
SHA256 = re.compile(r"[a-f0-9]{64}")
KEY = re.compile(r"(?:[A-Za-z0-9_.+-]+/)*[A-Za-z0-9_.+-]+/?")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def local_file(root: Path, key: str) -> Path:
    if not KEY.fullmatch(key) or any(p in {".", ".."} for p in key.split("/")):
        raise ValueError("invalid publication object key")
    return root / (key + "index.json" if key.endswith("/") else key)


def check_file(path: Path, row: dict) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != row["size"] or actual != row["sha256"]:
        raise ValueError("local publication bytes differ from approved inventory")


def candidate(root: Path, channel: str, approved: str) -> tuple[dict, dict]:
    """Validate the complete local input before constructing a remote client."""
    raw = (root / "publication.json").read_bytes()
    if not SHA256.fullmatch(approved) or sha256(raw) != approved:
        raise ValueError("candidate digest differs from approval")
    plan = parse_signed_json(raw)
    if (
        set(plan)
        != {
            "format",
            "channel",
            "commit",
            "engineVersion",
            "toolsVersion",
            "engineManifest",
            "toolsManifest",
            "expectedPredecessor",
            "objects",
        }
        or canonical(plan) != raw
        or plan["format"] != "dinkster.publication/1"
    ):
        raise ValueError("invalid canonical publication plan")
    if channel not in HOSTS or plan["channel"] != channel:
        raise ValueError("candidate channel differs from authorization")
    predecessor = plan["expectedPredecessor"]
    if predecessor is not None and (
        not isinstance(predecessor, str) or not SHA256.fullmatch(predecessor)
    ):
        raise ValueError("invalid expected predecessor digest")
    records = plan["objects"]
    if not isinstance(records, dict) or not records:
        raise ValueError("publication requires a complete object inventory")
    channel_key = f"channels/{channel}.json"
    paths = {root / "publication.json"}
    for key, row in records.items():
        if not isinstance(row, dict) or set(row) != {"sha256", "size", "media"}:
            raise ValueError("invalid publication inventory row")
        if (
            not isinstance(row["sha256"], str)
            or not SHA256.fullmatch(row["sha256"])
            or type(row["size"]) is not int
            or row["size"] < 0
            or not isinstance(row["media"], str)
            or re.fullmatch(r"[a-z0-9.+-]+/[a-z0-9.+-]+", row["media"]) is None
            or not (key.startswith(("engine/", "tools/", "dev/v1/")) or key == channel_key)
            or key in {"engine/index.json", "tools/index.json"}
        ):
            raise ValueError("invalid publication object scope or identity")
        path = local_file(root, key)
        if path in paths:
            raise ValueError("publication keys alias the same local file")
        paths.add(path)
        check_file(path, row)
    actual = set()
    if root.is_symlink():
        raise ValueError("publication directory must not be a symlink")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("publication inputs must not contain symlinks")
        if path.is_file():
            actual.add(path)
        elif not path.is_dir():
            raise ValueError("publication inputs must be regular files")
    if actual != paths or channel_key not in records:
        raise ValueError("publication inventory differs from complete directory")

    def metadata(key: str) -> dict:
        if records[key]["media"] != "application/json":
            raise ValueError("publication metadata requires application/json")
        return parse_signed_json(local_file(root, key).read_bytes())

    document = metadata(channel_key)
    if document.get("channel") != channel or any(
        field in document for field in ("signature", "signed", "signatures")
    ):
        raise ValueError("expected an unsigned channel with its exact authorized name")
    parsed = Channel.parse(document)
    engine_key, tools_key = plan["engineManifest"], plan["toolsManifest"]
    if (
        not isinstance(engine_key, str)
        or not engine_key.startswith("engine/")
        or not engine_key.endswith("/release-manifest.json")
        or not isinstance(tools_key, str)
        or not tools_key.startswith("tools/")
        or not tools_key.endswith("/tools-manifest.json")
    ):
        raise ValueError("candidate must select immutable engine and tools manifests")
    metadata(engine_key)
    metadata(tools_key)
    engine = validate_manifest(
        local_file(root, engine_key).read_bytes(), "sha256:" + records[engine_key]["sha256"], None
    )
    tools = validate_tools_manifest(
        local_file(root, tools_key).read_bytes(), records[tools_key]["sha256"]
    )
    if (
        engine.get("repository") != "Kosinkadink/Dinkster"
        or engine["commit"] != tools["commit"]
        or engine["commit"] != plan["commit"]
        or engine["version"] != plan["engineVersion"]
        or tools["version"] != plan["toolsVersion"]
        or parsed.engine_version != engine["version"]
        or parsed.engine_release != "sha256:" + records[engine_key]["sha256"]
        or [p.path for p in parsed.engine_locations if p.kind == "mirror"] != [engine_key]
    ):
        raise ValueError("candidate engine/tools pair differs from exact approved identity")
    public = f"https://{HOSTS[channel]}/"
    reference = tools_reference(document.get("tools"))
    if (
        reference["manifest"] != public + tools_key
        or reference["sha256"] != records[tools_key]["sha256"]
        or reference["label"] != f"{tools['label']}-{reference['sha256'][:8]}"
    ):
        raise ValueError("channel tools reference differs from candidate manifest")

    def referenced(key: str, row: dict) -> None:
        if key not in records or any(records[key][k] != row[k] for k in ("sha256", "size")):
            raise ValueError("referenced object differs from complete inventory")

    for manifest_key, manifest in ((engine_key, engine), (tools_key, tools)):
        for row in artifact_rows(manifest["artifacts"], "name"):
            referenced(manifest_key.rsplit("/", 1)[0] + "/" + cast("str", row["name"]), row)

    development = {k: v for k, v in records.items() if k.startswith("dev/v1/")}
    if bool(development) != (channel == "nightly"):
        raise ValueError("development objects belong only to Nightly and are required there")
    if development:
        selection_key = f"dev/v1/snapshots/{plan['engineVersion']}/selection.json"
        selection = metadata(selection_key)
        if (
            set(selection) != {"format", "producers", "objects"}
            or selection["format"] != "dinkster.staging/1"
            or not isinstance(selection["objects"], dict)
            or not isinstance(selection["producers"], dict)
        ):
            raise ValueError("invalid development selection metadata")
        expected = {"dev/v1/" + k: v for k, v in selection["objects"].items()}
        if expected != {k: v for k, v in development.items() if k != selection_key}:
            raise ValueError("development selection differs from complete publication inventory")
        producer = selection["producers"].get("engine")
        if not isinstance(producer, dict) or any(
            producer.get(field) != plan[target]
            for field, target in (
                ("commit", "commit"),
                ("version", "engineVersion"),
                ("supervisor", "toolsVersion"),
            )
        ):
            raise ValueError("development selection differs from the approved engine/tools pair")

    # All mirror-local references, including dev wheels and metadata pages, are
    # bound to this inventory. Other mirror environments cannot fill its holes.
    def references(value: object) -> None:
        if isinstance(value, dict):
            if "url" in value and "size" in value:
                url = value["url"]
                if isinstance(url, str) and url.startswith(public):
                    digest = value.get("sha256", value.get("hashes", {}).get("sha256"))
                    referenced(url.removeprefix(public), {"sha256": digest, "size": value["size"]})
            for item in value.values():
                references(item)
        elif isinstance(value, list):
            for item in value:
                references(item)
        elif isinstance(value, str) and value.startswith("https://"):
            url = urlsplit(value)
            if url.hostname in HOSTS.values() and not value.startswith(public):
                raise ValueError("candidate refers to another publication environment")
            if value.startswith(public) and (url.query or url.fragment or url.username):
                raise ValueError("publication reference is not an exact object URL")
            if value.startswith(public + "dev/v1/") and value.removeprefix(public) not in records:
                # An index root is a namespace, not an object fetched by installers.
                if not any(
                    k.startswith(value.removeprefix(public).rstrip("/") + "/") for k in records
                ):
                    raise ValueError("development reference is absent from inventory")

    for name, row in records.items():
        if row["media"] in {"application/json", "application/vnd.pypi.simple.v1+json"}:
            references(parse_signed_json(local_file(root, name).read_bytes()))
    select_frontend(engine, document)
    return plan, document


def settings(channel: str) -> tuple[dict, Ed25519PrivateKey, dict[str, bytes]]:
    prefix = "DINKSTER_" + channel.upper() + "_"
    config = {
        name: os.environ[prefix + name]
        for name in (
            "R2_ACCOUNT_ID",
            "R2_BUCKET",
            "R2_ACCESS_KEY_ID",
            "R2_SECRET_ACCESS_KEY",
            "CHANNEL_KEY_ID",
        )
    }
    key = load_pem_private_key(os.environ[prefix + "CHANNEL_SIGNING_KEY"].encode(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("publication requires an Ed25519 signing key")
    key_id = "sha256:" + sha256(key.public_key().public_bytes_raw())
    pinned = (
        channel_signatures.CHANNEL_KEYS
        if channel == "stable"
        else getattr(channel_signatures, "NIGHTLY_CHANNEL_KEYS", {})
    )
    if (
        config["CHANNEL_KEY_ID"] != key_id
        or key_id not in pinned
        or channel_signatures.CHANNEL_KEYS.keys() & channel_signatures.NIGHTLY_CHANNEL_KEYS.keys()
    ):
        raise ValueError("publication signing identity is not independently pinned")
    keys = {key_id: pinned[key_id]}
    if keys[key_id] != key.public_key().public_bytes_raw():
        raise ValueError("publication signing key differs from pinned bytes")
    if not re.fullmatch(r"[a-f0-9]{32}", config["R2_ACCOUNT_ID"]):
        raise ValueError("invalid R2 account identity")
    return config, key, keys


def check_stream(stream, row: dict, *, retain: bool = False) -> bytes:
    digest = hashlib.sha256()
    remaining = row["size"]
    parts = []
    while True:
        chunk = stream.read(min(1024 * 1024, remaining + 1))
        if not chunk:
            break
        remaining -= len(chunk)
        if remaining < 0:
            raise ValueError("remote object exceeds approved size")
        digest.update(chunk)
        if retain:
            parts.append(chunk)
    if remaining or digest.hexdigest() != row["sha256"]:
        raise ValueError("remote bytes differ from approved inventory")
    return b"".join(parts)


def public_readback(host: str, key: str, row: dict) -> bytes:
    connection = http.client.HTTPSConnection(host, timeout=120)
    try:
        connection.request("GET", "/" + key, headers={"Cache-Control": "no-cache"})
        response = connection.getresponse()
        if response.status != 200 or response.headers.get_content_type() != row["media"]:
            raise ValueError("public object status or media type differs")
        # Only channel envelopes need to be retained; archives can be arbitrarily large.
        return check_stream(response, row, retain=key.startswith("channels/"))
    finally:
        connection.close()


def stored_channel(client, bucket: str, key: str) -> tuple[bytes, str] | None:
    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
            return None
        raise
    stream = response["Body"]
    try:
        data = stream.read(4 * 1024 * 1024 + 1)
    finally:
        stream.close()
    if len(data) > 4 * 1024 * 1024 or not response.get("ETag"):
        raise ValueError("channel metadata is oversized or lacks a conditional-write token")
    if response.get("ContentType") != "application/json":
        raise ValueError("stored channel media type differs")
    return data, response["ETag"]


def publish(root: Path, channel: str, approved: str) -> str:
    plan, document = candidate(root, channel, approved)
    config, key, keys = settings(channel)
    client = boto3.client(
        "s3",
        endpoint_url=f"https://{config['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=config["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=config["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(
            retries={"total_max_attempts": 1},
            connect_timeout=120,
            read_timeout=120,
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    bucket, host = config["R2_BUCKET"], HOSTS[channel]
    channel_key = f"channels/{channel}.json"
    current = stored_channel(client, bucket, channel_key)
    already = False
    if current is not None:
        already = verify_channel(current[0], channel, keys=keys) == document
    if not already and (sha256(current[0]) if current else None) != plan["expectedPredecessor"]:
        raise ValueError("channel predecessor conflict")
    for name, row in sorted(plan["objects"].items()):
        if name == channel_key:
            continue
        path = local_file(root, name)
        check_file(path, row)
        try:
            with path.open("rb") as body:
                client.put_object(
                    Bucket=bucket,
                    Key=name,
                    Body=body,
                    ContentLength=row["size"],
                    ContentType=row["media"],
                    CacheControl="public, max-age=31536000, immutable",
                    IfNoneMatch="*",
                )
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                raise
            # A cached public success cannot conceal a conflicting origin object.
            existing = client.get_object(Bucket=bucket, Key=name)
            try:
                if existing.get("ContentType") != row["media"]:
                    raise ValueError("immutable origin media type differs")
                check_stream(existing["Body"], row)
            finally:
                existing["Body"].close()
        public_readback(host, name, row)
    # No channel signature is produced until every immutable public object verifies.
    if already:
        assert current is not None
        envelope = current[0]
    else:
        envelope = sign_channel(document, channel, key)
    verify_channel(envelope, channel, keys=keys)
    if not already:
        condition = {"IfMatch": current[1]} if current else {"IfNoneMatch": "*"}
        client.put_object(
            Bucket=bucket,
            Key=channel_key,
            Body=envelope,
            ContentType="application/json",
            CacheControl="no-cache",
            **condition,
        )
    row = {"sha256": sha256(envelope), "size": len(envelope), "media": "application/json"}
    public = public_readback(host, channel_key, row)
    if verify_channel(public, channel, keys=keys) != document:
        raise ValueError("public channel differs from candidate")
    return row["sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--channel", choices=tuple(HOSTS), required=True)
    parser.add_argument("--candidate-sha256", required=True)
    args = parser.parse_args()
    try:
        digest = publish(args.directory, args.channel, args.candidate_sha256)
    except Exception as error:
        # SDK messages may contain endpoints, credentials or response bodies.
        parser.exit(1, f"Publication stopped: {type(error).__name__}\n")
    print(f"Verified {args.channel} channel sha256:{digest}")


if __name__ == "__main__":
    main()
