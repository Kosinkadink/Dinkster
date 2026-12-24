"""Remove only reviewed mirror sets while holding the common publication lock."""

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readonly_inventory as audit  # noqa: E402

PLAN = "2687639cfd9bfa009a704f0edacdc078ac754019a51eebda1636923b97c6b960"
LOCK = "retention/publication-lock.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_plan():
    raw = Path("allowlist.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PLAN, "wrong reviewed list")
    return json.loads(raw)


def current_heads():
    approved = json.loads(Path("refs.json").read_bytes())
    for repo, heads in approved.items():
        command = [
            "gh",
            "api",
            "--paginate",
            "--jq",
            ".[] | [.number, .head.sha] | @tsv",
            f"repos/Kosinkadink/{repo}/pulls?state=open&per_page=100",
        ]
        current = {}
        for line in subprocess.check_output(command, text=True, timeout=90).splitlines():
            number, sha = line.split()
            current[f"refs/pull/{number}/head"] = sha
        lines = subprocess.check_output(
            [
                "git",
                "ls-remote",
                "--heads",
                f"https://github.com/Kosinkadink/{repo}.git",
                *([] if repo == "Dinkster-Desktop" else ["main", "feature/node-declaration"]),
            ],
            text=True,
            timeout=60,
        )
        for line in lines.splitlines():
            sha, ref = line.split()
            current[ref] = sha
        check(
            "refs/heads/main" in current and all(heads.get(k) == v for k, v in current.items()),
            f"consumer heads changed: {repo}",
        )


def prepare(fresh, plan):
    check(not fresh["blockers"] and not fresh["excluded"], "unsafe live inventory")
    report = fresh["retentionReport"]
    check(report["mirrorOnly"] and not report["unresolvedConsumerPins"], "invalid policy")
    check(
        not report["unclassifiedDirectories"] and not fresh["indexIssues"], "unknown publications"
    )
    live = {row["publication"]["path"]: row for row in fresh["candidates"]}
    paths = set()
    objects = {}
    selected = plan["selected"]
    indexes = {row["indexKey"] for row in selected}
    for row in selected:
        path = row["publication"]["path"]
        check(
            path not in paths and path in live and path not in report["keep"],
            f"not currently obsolete: {path}",
        )
        check(
            all(live[path][k] == value for k, value in row.items()), f"publication changed: {path}"
        )
        paths.add(path)
        for obj in row["objects"]:
            key = obj["Key"]
            check(key not in objects and key.rsplit("/", 1)[0] == path, "unexpected key")
            objects[key] = obj
    check(paths == live.keys(), "different obsolete publication set")
    listing = {row["Key"]: row for row in fresh["objects"]}
    staged = {k for k in listing if k.startswith(audit.PREFIX)}
    check(
        len(staged) == 4 and fresh["protectedStaging"]["manifest"] == audit.MANIFEST,
        "staging drift",
    )
    check(
        not any(
            p["identity"] == "sha256:" + audit.MANIFEST
            for p in report["consumerProtection"]
            if "identity" in p
        ),
        "active tools staging pin",
    )
    check(not staged.intersection(plan["published"]), "live staged object")
    for obj in plan["retired"]:
        key = obj["Key"]
        check(
            key in staged or key.startswith(("dev/v1/", "staging/dev/v1/")), "unexpected retirement"
        )
        check(
            key not in plan["published"] and key not in objects and listing[key] == obj,
            "retired object drift",
        )
        objects[key] = obj
    check(staged <= objects.keys(), "partial staged tools retirement")
    check(objects.keys().isdisjoint(plan["published"]), "live payload selected")
    check(len(objects) == 615 and len(listing) - len(objects) == 122, "scope drift")
    updates = {}
    for key in sorted(indexes):
        original = fresh["indexes"][key]
        keep = [row for row in original["rows"] if row["path"] not in paths]
        check(
            keep
            and len(keep) + sum(row["indexKey"] == key for row in selected)
            == len(original["rows"]),
            "index removal mismatch",
        )
        updates[key] = (original, keep)
    return objects, updates


def head(client, bucket, obj):
    key = obj["Key"]
    meta = client.head_object(Bucket=bucket, Key=key, IfMatch=obj["ETag"])
    # HTTP dates have second precision. The full listing comparison includes milliseconds.
    listed = datetime.fromisoformat(obj["LastModified"])
    check(
        meta["ETag"] == obj["ETag"]
        and meta["ContentLength"] == obj["Size"]
        and meta["LastModified"] in (listed, listed.replace(microsecond=0)),
        f"identity changed: {key}",
    )


def rewrite(client, bucket, key, original, keep):
    etag = original["object"]["ETag"]
    response = client.get_object(Bucket=bucket, Key=key, IfMatch=etag)
    check(response["Body"].read() == original["text"].encode(), f"index drift: {key}")
    headers = {
        k: response[k]
        for k in ("ContentType", "CacheControl", "ContentDisposition", "Metadata")
        if k in response
    }
    body = (json.dumps(keep, indent=2) + "\n").encode("ascii")
    written = client.put_object(Bucket=bucket, Key=key, Body=body, IfMatch=etag, **headers)
    result = client.get_object(Bucket=bucket, Key=key, IfMatch=written["ETag"])
    check(result["Body"].read() == body, f"index readback failed: {key}")
    print(
        key,
        len(original["rows"]),
        len(keep),
        written["ETag"],
        hashlib.sha256(body).hexdigest(),
        flush=True,
    )


def prune(client, bucket, selected):
    fresh = audit.inventory(client, bucket)
    objects, updates = prepare(fresh, selected)
    before = {row["Key"]: row for row in fresh["objects"]}
    expected = selected
    unchanged = {k: v for k, v in before.items() if k != LOCK and k not in expected["published"]}
    digest = hashlib.sha256(json.dumps(unchanged, sort_keys=True).encode()).hexdigest()
    check(digest == expected["baseline"], "unexpected bucket drift outside Nightly")
    for key, sha in expected["published"].items():
        result = client.get_object(Bucket=bucket, Key=key, IfMatch=before[key]["ETag"])
        with result["Body"] as body:
            actual = hashlib.file_digest(body, "sha256").hexdigest()
        check(actual == sha, f"unexpected Nightly drift: {key}")
    lock = client.get_object(Bucket=bucket, Key=LOCK, IfMatch=before[LOCK]["ETag"])
    owner = json.loads(lock["Body"].read())
    check(
        owner["run"] == os.environ["GITHUB_RUN_ID"]
        and owner["repository"] == "Kosinkadink/Dinkster"
        and owner["owner"],
        "publication lock lost",
    )
    for obj in objects.values():
        head(client, bucket, obj)
    current_heads()
    check(
        audit.retention.consumer_pins(mirror_only=True) == fresh["retentionReport"]["consumerPins"],
        "pin change",
    )

    def listing():
        return {
            key: audit.object_identity(row) for key, row in audit.snapshot(client, bucket).items()
        }

    check(before == listing(), "late bucket drift")
    for key, (original, keep) in updates.items():
        head(client, bucket, before[LOCK])
        rewrite(client, bucket, key, original, keep)
    for key, obj in objects.items():
        head(client, bucket, before[LOCK])
        head(client, bucket, obj)
        client.delete_object(Bucket=bucket, Key=key)
        print("deleted", key, obj["Size"], flush=True)
    after = listing()
    check(after.keys() == before.keys() - objects.keys(), "unexpected final listing")
    check(
        all(after[k] == before[k] for k in after.keys() - updates.keys()), "unrelated object drift"
    )
    for key, (_, keep) in updates.items():
        check(
            json.loads(client.get_object(Bucket=bucket, Key=key)["Body"].read()) == keep,
            "index drift",
        )
        for row in keep:
            check(
                sum(v["Size"] for k, v in after.items() if k.startswith(row["path"] + "/"))
                == row["size"],
                "retained set differs",
            )
    print(
        "removed objects",
        len(objects),
        "payload bytes",
        sum(row["Size"] for row in objects.values()),
        "net bytes",
        sum(r["Size"] for r in before.values()) - sum(r["Size"] for r in after.values()),
    )


if __name__ == "__main__":
    selected = read_plan()
    account = os.environ.pop("R2_ACCOUNT_ID")
    check(re.fullmatch("[0-9a-f]{32}", account), "invalid account")
    bucket = os.environ.pop("R2_BUCKET")
    store = audit.boto3.client(
        "s3",
        endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
        region_name="auto",
        aws_access_key_id=os.environ.pop("R2_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.pop("R2_SECRET_ACCESS_KEY"),
        config=audit.Config(
            retries={"total_max_attempts": 1}, response_checksum_validation="when_required"
        ),
    )
    current_heads()
    check(
        json.loads(store.get_object(Bucket=bucket, Key=LOCK)["Body"].read()) == {"owner": None},
        "publisher busy",
    )
    with audit.retention.publication_lock(store, bucket):
        prune(store, bucket, selected)
    released = store.get_object(Bucket=bucket, Key=LOCK)["Body"].read()
    check(released == b'{"owner":null}\n', "lock release not confirmed")
    final = audit.snapshot(store, bucket)
    size = sum(row["Size"] for row in final.values())
    check(len(final) == 122 and size == 30903249693, "unexpected final inventory")
    print("idle objects", len(final), "bytes", size)
