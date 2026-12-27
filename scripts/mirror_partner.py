"""Add one reviewed engine to the mirror, without changing either signed channel."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(".release/retention").resolve()))
sys.path.insert(0, str(Path.cwd()))
from retention import publication_lock

from scripts.publish_environment_channel import object_store, write_index

SUMS = "4fa89443d85c08c1614402cee39072a4bb89380572bb8785403b71eb45edeecf"
AFTER = "babc15b44fbd3728d0f1666e23e1ce5fc9085d4ca7557f25c7911838c1d36b01"
INDEX = "engine/index.json"
BEFORE = "88bd536f372f89500c579278f0f1ef1d76f47e286c141fe08da32ea0dbac531e"
CHANNELS = {
    "channels/stable.json": "3676202583a5d9e6aca5b575805b14eee0a0057c331adae33d594e5997a1cf84",
    "channels/nightly.json": "1f70589348af3eccb68bef48171cca1b5b6251fe2913ab7bf7ce632284b0827a",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def public(url):
    return subprocess.check_output(["curl", "-fsSL", "--proto", "=https", "--retry", "3", url])


def publish(store, bucket, bundle):
    assert __debug__
    files = {p.name: p.read_bytes() for p in bundle.iterdir()}
    assert len(files) == 8 and sha(files["SHA256SUMS"]) == SUMS
    expected = {
        name: digest
        for digest, name in (line.split() for line in files["SHA256SUMS"].decode().splitlines())
    }
    assert {name: sha(data) for name, data in files.items() if name != "SHA256SUMS"} == expected
    manifest = json.loads(files["release-manifest.json"])
    assert (
        manifest["commit"] == "32b903ac708fccb2471199bd1441748814d88c64"
        and manifest["version"] == "0.0.26"
    )
    prefix = "engine/2026-12-27-0.0.26-" + expected["release-manifest.json"][:8] + "/"

    def check(key, digest):
        obj = store.get_object(Bucket=bucket, Key=key)
        data = obj["Body"].read()
        assert sha(data) == digest and public("https://releases.dinkster.org/" + key) == data, key
        return obj["ETag"], data

    def defaults():
        for key, digest in CHANNELS.items():
            check(key, digest)

        def github(path):
            return json.loads(
                subprocess.check_output(["gh", "api", "repos/Kosinkadink/Dinkster/" + path])
            )

        assert github("releases/latest")["id"] == 495621492
        assert github("commits/refs/tags/v0.0.26")["sha"] == manifest["commit"]
        release = github("releases/tags/v0.0.26")
        assert not release["draft"] and not release["prerelease"] and len(release["assets"]) == 8
        assert {a["name"]: a["digest"] for a in release["assets"]} == {
            name: "sha256:" + sha(data) for name, data in files.items()
        }

    with publication_lock(store, bucket):
        defaults()
        etag, before = check(INDEX, BEFORE)
        result = Path("rebuilt.json")
        write_index(store, result)
        assert result.read_bytes() == before
        assert not store.list_objects_v2(Bucket=bucket, Prefix="engine/2026-12-27-0.0.26-")[
            "KeyCount"
        ]
        for name in sorted(files, key=lambda n: n == "release-manifest.json"):
            store.put_object(Bucket=bucket, Key=prefix + name, Body=files[name], IfNoneMatch="*")
            check(prefix + name, sha(files[name]))
        write_index(store, result)
        after = result.read_bytes()
        rows = json.loads(after)
        assert (
            sha(after) == AFTER
            and rows[1:] == json.loads(before)
            and rows[0]["path"] + "/" == prefix
        )
        defaults()
        store.put_object(
            Bucket=bucket,
            Key=INDEX,
            Body=after,
            IfMatch=etag,
            ContentType="application/json",
            CacheControl="no-cache",
        )
        check(INDEX, AFTER)
        defaults()
        print("Verified eight assets, unchanged defaults and index", AFTER, rows[0])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification required")
    publish(object_store(), os.environ["R2_BUCKET"], Path("bundle"))
