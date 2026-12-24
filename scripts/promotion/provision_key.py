"""Check an offline signing key before passing it directly to a scoped GitHub secret."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from dinkster_supervisor.environment_channel_signatures import CHANNEL_KEYS, NIGHTLY_CHANNEL_KEYS

REPO = "Kosinkadink/Dinkster"


def verify_key(channel: str, pem: bytes) -> str:
    key = load_pem_private_key(pem, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("expected an Ed25519 key")
    public = key.public_key().public_bytes_raw()
    identity = "sha256:" + hashlib.sha256(public).hexdigest()
    pins = {"stable": CHANNEL_KEYS, "nightly": NIGHTLY_CHANNEL_KEYS}
    if pins[channel].get(identity) != public or CHANNEL_KEYS.keys() & NIGHTLY_CHANNEL_KEYS.keys():
        raise ValueError("independent channel key pin mismatch")
    return identity


def check_destination(channel: str) -> None:
    def api(path: str) -> dict:
        return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}"]))

    environment = f"environments/release-{channel}"
    policy = api(environment)["deployment_branch_policy"]
    if not policy or not policy["custom_branch_policies"]:
        raise ValueError("restrict this environment to its release branch first")
    restrictions = api(environment + "/deployment-branch-policies")
    if restrictions["total_count"] != 1:
        raise ValueError("expected one release branch only")
    [rule] = restrictions["branch_policies"]
    if rule["type"] != "branch" or rule["name"] != f"release/{channel}":
        raise ValueError("incorrect deployment ref")
    if not api(f"branches/release%2F{channel}")["protected"]:
        raise ValueError("release source branch is unprotected")
    if api(environment + "/secrets")["total_count"]:
        raise ValueError("expected an empty environment; refusing to replace secrets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", choices=["stable", "nightly"])
    parser.add_argument("key", type=Path)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    if os.name == "posix" and args.key.stat().st_mode & 0o077:
        parser.error("the key file must be private to its owner")
    data = args.key.read_bytes()
    print(verify_key(args.channel, data))
    if args.install:
        check_destination(args.channel)
        subprocess.run(
            [
                "gh",
                "secret",
                "set",
                "PUBLICATION_SIGNING_KEY",
                "--env",
                f"release-{args.channel}",
                "-R",
                REPO,
            ],
            input=data,
            check=True,
        )
