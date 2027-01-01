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
PREVIOUS = "b64ff2c39cf3bb6f749754a3ad7aff55d81c7a4cbe475172cdf30c999a5915e0"
NIGHTLY = "1f70589348af3eccb68bef48171cca1b5b6251fe2913ab7bf7ce632284b0827a"
TOOLS = "21384e3db8f119e099a6f5ca886dd7cafa14a2ae9adf290df74b648e8727b5fb"
APPROVED = "39c7b5f815171388583869682f8d0149cf279fce03ceec6a6d7bb9a4528f01f9"
INDEX = "52a2273ee82a3eed0dc9e024a993cad0ac7b0f20b6e7f3390f8278ca5b490b54"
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
    assert doc.pop("signature") is None
    doc["channel"] = "stable"
    parsed = Channel.parse(doc)
    assert parsed.engine_version == "0.0.28" and len(parsed.bases) == 10

    def check(key, digest):
        obj = store.get_object(Bucket=bucket, Key=key)
        data = obj["Body"].read()
        assert sha(data) == digest and public(key) == data, key
        return obj["ETag"], data

    with publication_lock(store, bucket):
        etag, old = check(STABLE, PREVIOUS)
        assert verify_channel(old, "stable")["base"] == doc["base"]
        check("channels/nightly.json", NIGHTLY)
        _, index = check("engine/index.json", INDEX)
        (row,) = [r for r in json.loads(index) if r["version"] == "0.0.28"]
        assert "sha256:" + row["sha256"] == parsed.engine_release
        manifest = row["path"] + "/release-manifest.json"
        assert doc["engine"]["locations"][0]["path"] == manifest
        _, engine = check(manifest, row["sha256"])
        assert doc["tools"]["manifest"].startswith(ROOT + "tools/")
        _, tools = check(doc["tools"]["manifest"].removeprefix(ROOT), TOOLS)
        assert validate_tools_selection(json.loads(engine), tools, doc)["version"] == "0.0.29"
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
