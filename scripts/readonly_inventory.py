"""Account for unpublished native tools separately from the published retention policy."""

import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import boto3
from botocore.config import Config

PIN = Path(__file__).resolve().parents[1] / ".release/retention"
sys.path.insert(0, str(PIN))
import retention  # noqa: E402
import signed_retention  # noqa: E402

PREFIX = "tools/2026-12-23-0.0.19.dev51259877731-854f2b2d/"
# Original supervisor-tools-release artifact 17632760728, run 51259877731.
MANIFEST = "854f2b2d0075d41ac712e39cd6307522cddcfeec58633f12c8a0f8c1bf3d839a"


def snapshot(client, bucket):
    return {
        row["Key"]: row
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket)
        for row in page.get("Contents", [])
    }


class Published:
    """The planner can only read the published portion of the frozen listing."""

    def __init__(self, client, bucket, objects):
        self.client, self.bucket, self.objects = client, bucket, objects

    def get_paginator(self, operation):
        if operation != "list_objects_v2":
            raise ValueError("only inventory reads are supported")
        return self

    def paginate(self, *, Bucket):
        if Bucket != self.bucket:
            raise ValueError("unexpected bucket")
        yield {"Contents": [v for k, v in self.objects.items() if not k.startswith(PREFIX)]}

    def get_object(self, *, Bucket, Key):
        if Bucket != self.bucket or Key.startswith(PREFIX):
            raise ValueError("unexpected publication read")
        result = self.client.get_object(Bucket=Bucket, Key=Key)
        if result["ETag"] != self.objects[Key]["ETag"]:
            raise ValueError(f"object changed: {Key}")
        return result


def staging(client, bucket, objects):
    def read(name, digest):
        key = PREFIX + name
        response = client.get_object(Bucket=bucket, Key=key)
        body = response["Body"].read()
        if (
            response["ETag"] != objects[key]["ETag"]
            or len(body) != objects[key]["Size"]
            or hashlib.sha256(body).hexdigest() != digest
        ):
            raise ValueError(f"staged object differs: {key}")
        return body

    manifest = json.loads(read("tools-manifest.json", MANIFEST))
    expected = {PREFIX + row["name"] for row in manifest["artifacts"]}
    if {k for k in objects if k.startswith(PREFIX)} != expected | {PREFIX + "tools-manifest.json"}:
        raise ValueError(f"unexpected staged inventory: {PREFIX}")
    for row in manifest["artifacts"]:
        if len(read(row["name"], row["sha256"])) != row["size"]:
            raise ValueError(f"staged size differs: {row['name']}")
    index = json.loads(client.get_object(Bucket=bucket, Key="tools/index.json")["Body"].read())
    tag = "tools-" + PREFIX.split("/")[1]
    if any(row["path"] == PREFIX.rstrip("/") for row in index) or any(
        row["tag_name"] == tag for row in retention.github_releases("Kosinkadink/Dinkster")
    ):
        raise ValueError(f"staged set has publication evidence: {PREFIX}")
    return {
        "path": PREFIX,
        "manifest": MANIFEST,
        "objects": 4,
        "bytes": sum(v["Size"] for k, v in objects.items() if k.startswith(PREFIX)),
        "reason": "Verified staging only; no checksums, tools index entry or GitHub release",
    }


def inventory(client, bucket):
    objects = snapshot(client, bucket)
    totals = Counter()
    for key, row in objects.items():
        totals[key.split("/")[0]] += row["Size"]
    print(json.dumps(dict(objects=len(objects), bytes=sum(totals.values()), byPrefix=totals)))
    protected = staging(client, bucket, objects)
    print(json.dumps(dict(protectedStaging=protected)))
    policy = json.loads((PIN / "retention.json").read_bytes())
    policy.update(engineDeletionEnabled=False, toolsDeletionEnabled=False, deletionApproval=None)
    report = signed_retention.plan(
        Published(client, bucket, objects), bucket, policy, old_naming=True
    )
    if snapshot(client, bucket) != objects or report["consumerPins"] != retention.consumer_pins():
        raise ValueError("inventory or consumers changed during planning")
    if report["bucketBytes"] + protected["bytes"] != sum(totals.values()):
        raise ValueError("byte accounting differs")
    incomplete = [e["path"] for e in report["publications"] if not e["complete"]]
    incomplete.extend(e["path"] for e in report["retainedIncompletePublications"])
    potential = Counter()
    for row in report["delete"]:
        if not row.get("releaseOnly"):
            potential[row["scope"]] += row["size"]
    if sum(potential.values()) != report["reclaimedBytes"]:
        raise ValueError("potential byte accounting differs")
    print(json.dumps(dict(incomplete=incomplete, ambiguous=report["unclassifiedDirectories"])))
    print(json.dumps(dict(unresolvedPins=report["unresolvedConsumerPins"])))
    print(json.dumps(dict(potentialBytes=sum(potential.values()), potentialByScope=potential)))


if __name__ == "__main__":
    print('{"deletionsEnabled":false,"actionableDeletions":[]}', flush=True)
    account = os.environ.pop("R2_ACCOUNT_ID")
    if not re.fullmatch("[0-9a-f]{32}", account):
        raise ValueError("invalid R2 account")
    store = boto3.client(
        "s3",
        endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
        region_name="auto",
        aws_access_key_id=os.environ.pop("R2_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.pop("R2_SECRET_ACCESS_KEY"),
        config=Config(
            retries={"total_max_attempts": 1}, response_checksum_validation="when_required"
        ),
    )
    inventory(store, os.environ.pop("R2_BUCKET"))
