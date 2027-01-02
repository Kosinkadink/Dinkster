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

SUMS = "5b966c11a20ad75d95a378fc84fdc9a7b4b44acebbcab90466de6119e13fbbe8"
AFTER = "7d8b0c224374e9a6a776b70defb573a595471b0d6f9c34110bd8f3f6736d6004"
INDEX = "engine/index.json"
BEFORE = "52a2273ee82a3eed0dc9e024a993cad0ac7b0f20b6e7f3390f8278ca5b490b54"
CHANNELS = {
    "channels/stable.json": "1c3a3df50f86e002ece14c764f7783b7caa34af412095e32e9199a3ea32aaa3f",
    "channels/nightly.json": "4e3e4fe5f8d02e90cee98a593b203cf293ba36c88c5d160fe60ce847944bf175",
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
        manifest["commit"] == "8a30516cae4f3a4dce196112d73885b533d7a380"
        and manifest["version"] == "0.0.30"
    )
    prefix = "engine/2027-01-02-0.0.30-" + expected["release-manifest.json"][:8] + "/"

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
        assert github("commits/refs/tags/v0.0.30")["sha"] == manifest["commit"]
        release = github("releases/tags/v0.0.30")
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
        assert not store.list_objects_v2(Bucket=bucket, Prefix="engine/2027-01-02-0.0.30-")[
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
