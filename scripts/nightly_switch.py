"""Select the verified grouped release without publishing any new artifacts."""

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
from dinkster_supervisor.security.signatures import canonical
from retention import publication_lock

from scripts.publish_environment_channel import nightly_order, object_store, sign_channel_file

STABLE = "42b0fbd60ec6631bf51e4957c4c7c597b009382e5cdd02c63766ff6c3714d8ce"
PREVIOUS = "1f70589348af3eccb68bef48171cca1b5b6251fe2913ab7bf7ce632284b0827a"
INDEX = "52a2273ee82a3eed0dc9e024a993cad0ac7b0f20b6e7f3390f8278ca5b490b54"
REVIEWED = "c9d8cc769d55bafeea2b7cdd0185a3d5dcafdd419ef6de59c5f42591602a1195"
NIGHTLY = "channels/nightly.json"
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

    def check(key, digest):
        obj = store.get_object(Bucket=bucket, Key=key)
        data = obj["Body"].read()
        assert sha(data) == digest and public(key) == data, key
        return obj["ETag"], data

    with publication_lock(store, bucket):
        etag, old = check(NIGHTLY, PREVIOUS)
        _, stable = check("channels/stable.json", STABLE)
        doc = verify_channel(stable, "stable")
        assert verify_channel(old, "nightly")["base"] == doc["base"]
        doc.update(channel="nightly", nightlyDate="2027-01-01")
        assert sha(canonical(doc)) == REVIEWED
        parsed = Channel.parse(doc)
        _, index = check("engine/index.json", INDEX)
        (row,) = [r for r in json.loads(index) if r["version"] == "0.0.28"]
        assert "sha256:" + row["sha256"] == parsed.engine_release
        manifest = row["path"] + "/release-manifest.json"
        assert doc["engine"]["locations"][0]["path"] == manifest
        _, engine = check(manifest, row["sha256"])
        assert doc["tools"]["manifest"].startswith(ROOT + "tools/")
        _, tools = check(doc["tools"]["manifest"].removeprefix(ROOT), doc["tools"]["sha256"])
        assert validate_tools_selection(json.loads(engine), tools, doc)["version"] == "0.0.29"
        head = json.loads(engine)["commit"]
        assert head == "1c0bc07c9e7bfc8e6c44843b6c702de18077e9f1"
        assert nightly_order(parsed.engine_release, head, "main", os.environ["GH_TOKEN"]) == "ahead"
        path.write_bytes(canonical(doc))
        sign_channel_file(path, "nightly")
        data = path.read_bytes()
        assert verify_channel(data, "nightly") == doc
        store.put_object(
            Bucket=bucket,
            Key=NIGHTLY,
            Body=data,
            IfMatch=etag,
            ContentType="application/json",
            CacheControl="no-cache",
        )
        _, receipt = check(NIGHTLY, sha(data))
        assert verify_channel(receipt, "nightly") == doc
        check("channels/stable.json", STABLE)
        check("engine/index.json", INDEX)
        print("Verified Nightly", sha(receipt), parsed.engine_release)


if __name__ == "__main__":
    activate(object_store(), os.environ["R2_BUCKET"], Path("selected-nightly.json"))
