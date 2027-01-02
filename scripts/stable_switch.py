"""Sign a reviewed Stable payload and replace only its verified predecessor."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".release/retention").resolve()))
sys.path.insert(0, str(Path.cwd()))
from dinkster_supervisor.environment_channel_signatures import verify_channel
from dinkster_supervisor.environment_state import Channel
from dinkster_supervisor.environment_tools import validate_tools_selection
from retention import publication_lock

from scripts.publish_environment_channel import object_store, sign_channel_file

STABLE = "channels/stable.json"
PREVIOUS = "1c3a3df50f86e002ece14c764f7783b7caa34af412095e32e9199a3ea32aaa3f"
NIGHTLY = "4e3e4fe5f8d02e90cee98a593b203cf293ba36c88c5d160fe60ce847944bf175"
TOOLS = "74db684797305c2a6e23080b97082848e878f0c8610a58ec41a635924d64f76f"
APPROVED = "d09b7d42814e9caf0f08375fd616c063c1588fcd52b9ddd88bcb80cdba1c03d3"
INDEX = "7d8b0c224374e9a6a776b70defb573a595471b0d6f9c34110bd8f3f6736d6004"
ROOT = "https://releases.dinkster.org/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def public(key):
    return subprocess.check_output(
        ["curl", "--proto", "=https", "-fsS", "--retry", "3", ROOT + key]
    )


def activate(store, bucket, path):
    if not __debug__:
        raise RuntimeError("Checks are mandatory")
    raw = path.read_bytes()
    assert sha(raw) == APPROVED
    doc = json.loads(raw)
    assert doc["channel"] == "stable" and "signature" not in doc
    parsed = Channel.parse(doc)
    assert parsed.engine_version == "0.0.30" and len(parsed.bases) == 10

    def check(key, digest):
        obj = store.get_object(Bucket=bucket, Key=key)
        data = obj["Body"].read()
        assert sha(data) == digest and public(key) == data, key
        return obj["ETag"], data

    with publication_lock(store, bucket):
        etag, old = check(STABLE, PREVIOUS)
        expected = verify_channel(old, "stable")
        expected["engine"] = doc["engine"]
        for key in ("engineRelease", "engineVersions"):
            expected["componentCompatibility"][key] = doc["componentCompatibility"][key]
        assert expected == doc
        check("channels/nightly.json", NIGHTLY)
        _, index = check("engine/index.json", INDEX)
        (row,) = [r for r in json.loads(index) if r["version"] == "0.0.30"]
        assert "sha256:" + row["sha256"] == parsed.engine_release
        manifest = row["path"] + "/release-manifest.json"
        assert doc["engine"]["locations"][0]["path"] == manifest
        _, engine = check(manifest, row["sha256"])
        assert doc["tools"]["manifest"].startswith(ROOT + "tools/")
        _, tools = check(doc["tools"]["manifest"].removeprefix(ROOT), TOOLS)
        assert validate_tools_selection(json.loads(engine), tools, doc)["version"] == "0.0.30"
        sign_channel_file(path, "stable")
        data = path.read_bytes()
        assert verify_channel(data, "stable") == doc
        store.put_object(
            Bucket=bucket,
            Key=STABLE,
            Body=data,
            IfMatch=etag,
            ContentType="application/json",
            CacheControl="no-cache",
        )
        _, receipt = check(STABLE, sha(data))
        assert verify_channel(receipt, "stable") == doc
        check("channels/nightly.json", NIGHTLY)
        check("engine/index.json", INDEX)
        print("Verified Stable", sha(receipt), parsed.engine_release)


if __name__ == "__main__":
    activate(object_store(), os.environ["R2_BUCKET"], Path("approved-stable.json"))
