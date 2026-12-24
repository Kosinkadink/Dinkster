"""Export review-only retention candidates without acquiring a lock or writing R2."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime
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
RETENTION_SHA = "3e505bfcef03fa8b263ff92dd06a920ac028f6ed"
PRIOR = {
    "objects": 737,
    "bytes": 61378531035,
    "potentialBytes": 29871702987,
    "potentialByScope": {"tools": 7919622498, "base": 21310133165, "engine": 641947324},
}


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
        self.evidence = {}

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
        if Key.endswith((".json", "/SHA256SUMS")):
            body = result["Body"].read()
            result["Body"].close()
            if len(body) != self.objects[Key]["Size"]:
                raise ValueError(f"object size changed: {Key}")
            evidence = {"sha256": hashlib.sha256(body).hexdigest(), "text": body.decode()}
            if self.evidence.setdefault(Key, evidence) != evidence:
                raise ValueError(f"metadata changed: {Key}")
            return {**result, "Body": io.BytesIO(body)}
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
        "manifestDocument": manifest,
        "objects": 4,
        "bytes": sum(v["Size"] for k, v in objects.items() if k.startswith(PREFIX)),
        "reason": "Verified staging only; no checksums, tools index entry or GitHub release",
    }


def candidate_export(objects, report, protected, evidence, releases, policy):
    """Keep planner evidence intact while excluding unsafe candidate classes."""
    potential = Counter()
    for entry in report["delete"]:
        if not entry.get("releaseOnly"):
            potential[entry["scope"]] += entry["size"]
    # The active publication lease replaces the idle 15-byte owner record.
    lease = objects["retention/publication-lock.json"]
    observed = {
        "objects": len(objects),
        "bytes": sum(row["Size"] for row in objects.values())
        - lease["Size"]
        + len(b'{"owner":null}\n'),
        "potentialBytes": sum(potential.values()),
        "potentialByScope": dict(potential),
    }
    drift = {name: observed[name] - PRIOR[name] for name in ("objects", "bytes", "potentialBytes")}
    drift["potentialByScope"] = {
        scope: potential[scope] - PRIOR["potentialByScope"].get(scope, 0)
        for scope in set(potential) | set(PRIOR["potentialByScope"])
    }
    blockers = []
    if observed != PRIOR:
        blockers.append("Prior run totals drifted; independent review required")
    if report["unresolvedConsumerPins"]:
        blockers.append("Unresolved consumer pins")
    if any(key.startswith("retention/") and key.endswith("-pending.json") for key in objects):
        blockers.append("Pending retention journal exists")
    indexes = {}
    issues = []
    publications = {entry["path"]: entry for entry in report["publications"]}
    for key, value in evidence.items():
        if not key.endswith("/index.json"):
            continue
        rows = json.loads(value["text"])
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) or not isinstance(row.get("path"), str) for row in rows
        ):
            raise ValueError(f"Invalid publication index: {key}")
        paths = [row["path"] for row in rows]
        indexes[key] = {"object": object_identity(objects[key]), "rows": rows, **value}
        if len(paths) != len(set(paths)):
            issues.append({"key": key, "reason": "Duplicate paths"})
        for row in rows:
            path = row["path"]
            if path not in publications:
                issues.append({"key": key, "path": path, "reason": "Unclassified index target"})
                continue
            entry = publications[path]
            identity = (
                row.get("id") if entry["scope"] == "base" else "sha256:" + str(row.get("sha256"))
            )
            if (
                identity != entry["identity"]
                or row.get("size") != entry["size"]
                or not path.startswith(key.removesuffix("index.json"))
            ):
                issues.append(
                    {"key": key, "path": path, "reason": "Index identity or size differs"}
                )
    for path, entry in publications.items():
        index = (
            "base/" + entry["variant"] + "/index.json"
            if entry["scope"] == "base"
            else entry["scope"] + "/index.json"
        )
        if entry["complete"] and not any(
            row["path"] == path for row in indexes.get(index, {}).get("rows", [])
        ):
            issues.append(
                {"key": index, "path": path, "reason": "Complete publication absent from index"}
            )
    candidates, excluded = [], []
    for entry in report["delete"]:
        path, scope = entry["path"], entry["scope"]
        keys = sorted(key for key in objects if key.startswith(path + "/"))
        index = (
            "base/" + entry["variant"] + "/index.json" if scope == "base" else scope + "/index.json"
        )
        matches = [row for row in indexes.get(index, {}).get("rows", []) if row["path"] == path]
        reason = None
        if entry.get("releaseOnly"):
            reason = "Release-only entry"
        elif (
            not entry.get("complete")
            or path not in publications
            or scope not in ("engine", "tools", "base")
            or path in report["keep"]
            or path in report["unclassifiedDirectories"]
            or path + "/" == protected["path"]
            or any(path in pin["paths"] for pin in report["consumerProtection"])
            or not keys
        ):
            reason = "Protected, incomplete or unclassified publication"
        elif len(matches) != 1 or any(key.count("/") != path.count("/") + 1 for key in keys):
            reason = "Missing or ambiguous index or object membership"
        elif sum(objects[key]["Size"] for key in keys) != entry["size"]:
            raise ValueError(f"Publication size differs: {path}")
        else:
            manifest_name = {
                "engine": "release-manifest.json",
                "tools": "tools-manifest.json",
                "base": "manifest.json",
            }[scope]
            manifest_key = path + "/" + manifest_name
            if manifest_key not in evidence:
                reason = "Missing manifest evidence"
            else:
                manifest = json.loads(evidence[manifest_key]["text"])
                names = {manifest_name}
                if scope == "base":
                    parts = manifest.get("archive", {}).get("parts", manifest.get("parts", []))
                    names.update(part["filename"] for part in parts)
                    names.add("extras.json")
                else:
                    names.update(row["name"] for row in manifest["artifacts"])
                    names.add("SHA256SUMS")
                if set(keys) != {path + "/" + name for name in names}:
                    reason = "Unknown or missing publication object"
        if reason:
            excluded.append({"publication": entry, "reason": reason})
            continue
        candidates.append(
            {
                "publication": entry,
                "objects": [object_identity(objects[key]) for key in keys],
                "indexKey": index,
                "indexRow": matches[0],
                "metadataKeys": sorted(key for key in evidence if key.startswith(path + "/")),
                "githubReleases": [
                    release
                    for release in releases[entry["repository"]]
                    if release["tag_name"] == entry["tag"]
                ],
            }
        )
    if issues:
        blockers.append("Publication index inconsistencies require review")
    return {
        "format": "dinkster.readonly-candidates/1",
        "generatedAt": datetime.now(UTC).isoformat(),
        "retentionCommit": RETENTION_SHA,
        "sourceCommit": os.environ.get("INVENTORY_SOURCE_SHA"),
        "workflowCommit": os.environ.get("GITHUB_SHA"),
        "runId": os.environ.get("GITHUB_RUN_ID"),
        "deletionsEnabled": False,
        "actionableDeletions": [],
        "priorRunId": "51531266254",
        "expected": PRIOR,
        "observed": observed,
        "drift": drift,
        "blockers": blockers,
        "candidates": [] if blockers else candidates,
        "withheldCandidates": candidates if blockers else [],
        "reviewCandidateBytes": sum(row["publication"]["size"] for row in candidates),
        "excluded": excluded,
        "protectedStaging": protected,
        "objects": [object_identity(objects[key]) for key in sorted(objects)],
        "indexes": indexes,
        "indexIssues": issues,
        "metadata": evidence,
        "githubReleases": releases,
        "policy": policy,
        "retentionReport": report,
        "executionConstraints": [
            "Review only; this export grants no deletion authority and acquires no lock.",
            "Re-list objects and revalidate channels, releases, pins and indexes before action.",
            "Bind per-object conditional deletes to exported ETags; never unconditional batches.",
            "Confirm provider conditional-delete support; abort on mismatch or lack of support.",
            "Update indexes with If-Match against the exported ETag under publisher coordination.",
            "Pinned apply uses unconditional deletes and index writes; do not execute it.",
            "ETags are opaque, not content hashes; LastModified is inventory evidence.",
            "Exclude release-only, staging, incomplete, ambiguous, unknown and pinned sets.",
        ],
    }


def object_identity(row):
    return {
        "Key": row["Key"],
        "ETag": row["ETag"],
        "Size": row["Size"],
        "LastModified": row["LastModified"].isoformat(),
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
    published = Published(client, bucket, objects)
    releases = {}
    original = retention.github_releases

    def frozen_releases(repository):
        if repository not in releases:
            releases[repository] = original(repository)
        return releases[repository]

    retention.github_releases = frozen_releases
    try:
        report = signed_retention.plan(published, bucket, policy, old_naming=True)
    finally:
        retention.github_releases = original
    # The planner does not read the engine index; capture it explicitly for review.
    for key in sorted(objects):
        if key.endswith("/index.json"):
            published.get_object(Bucket=bucket, Key=key)["Body"].close()
    if any(original(repository) != rows for repository, rows in releases.items()):
        raise ValueError("GitHub releases changed during planning")
    if snapshot(client, bucket) != objects or report["consumerPins"] != retention.consumer_pins(
        mirror_only=True
    ):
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
    return candidate_export(objects, report, protected, published.evidence, releases, policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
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
    result = inventory(store, os.environ.pop("R2_BUCKET"))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(
        json.dumps(
            {
                "observed": result["observed"],
                "drift": result["drift"],
                "blockers": result["blockers"],
            }
        )
    )
    if result["blockers"]:
        raise SystemExit("Review blocked; download the export for drift and protection evidence")
