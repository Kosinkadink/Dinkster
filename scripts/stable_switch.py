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
PREVIOUS = "b055dec10e6d71a73887ff9560a22ff89748a682c2ef6fc0915c87da5f548cc1"
NIGHTLY = "1f70589348af3eccb68bef48171cca1b5b6251fe2913ab7bf7ce632284b0827a"
TOOLS = "ba82b8b8baaebf56c57ba59a2caac356bbd1c3f4e307737289c9b3d620cffc2e"
APPROVED = "6dd4d621c21ad45f5fd6cacb852a84040764ebaabe2f5676bdbebcd64b5dcaa9"
INDEX = "82f264bff274f13834f901dea5fcd0888f774ac753bb1dd489d535443d7e4390"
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
    assert parsed.engine_version == "0.0.27" and len(parsed.bases) == 10

    def check(key, digest):
        obj = store.get_object(Bucket=bucket, Key=key)
        data = obj["Body"].read()
        assert sha(data) == digest and public(key) == data, key
        return obj["ETag"], data

    with publication_lock(store, bucket):
        etag, old = check(STABLE, PREVIOUS)
        expected = verify_channel(old, "stable")
        expected["tools"] = doc["tools"]
        expected["componentCompatibility"].update(tools=TOOLS, toolsVersions=">=0.0.28,<=0.0.28")
        assert expected == doc
        check("channels/nightly.json", NIGHTLY)
        _, index = check("engine/index.json", INDEX)
        (row,) = [r for r in json.loads(index) if r["version"] == "0.0.27"]
        assert "sha256:" + row["sha256"] == parsed.engine_release
        manifest = row["path"] + "/release-manifest.json"
        assert doc["engine"]["locations"][0]["path"] == manifest
        _, engine = check(manifest, row["sha256"])
        assert doc["tools"]["manifest"].startswith(ROOT + "tools/")
        _, tools = check(doc["tools"]["manifest"].removeprefix(ROOT), TOOLS)
        manager = validate_tools_selection(json.loads(engine), tools, doc)
        assert manager["version"] == "0.0.28"
        assert manager["commit"] == "2a1824a80849bfd10443d5da1a62e1e8896f5825"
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
