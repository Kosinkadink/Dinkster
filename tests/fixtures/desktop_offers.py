"""Emit private cross-reader fixtures. Never accept or save a signing key."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_supervisor import environment_channel_signatures

from scripts.desktop_offers import desktop_offers


def main() -> None:
    desktop, assets, approval, output = map(Path, sys.argv[1:])
    policy = json.loads(approval.read_bytes())
    commit = policy["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("expected reviewed Desktop commit")

    def pin(path: str):
        return json.loads(
            subprocess.check_output(["git", "-C", desktop, "show", f"{commit}:{path}"])
        )

    frontend = pin("scripts/frontend-release.json")
    tools = pin("packages/desktop/src/environment-tools-release.json")
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes_raw()
    key_id = "sha256:" + hashlib.sha256(public).hexdigest()
    with patch.object(environment_channel_signatures, "CHANNEL_KEYS", {key_id: public}):
        offers = desktop_offers(
            assets,
            key,
            frontend_version=frontend["version"],
            frontend_sha256=frontend["sha256"],
            tools_sha256=tools["manifest"]["sha256"],
            **policy,
        )
    output.mkdir()
    for name, data in offers.items():
        (output / name).write_bytes(data)
    print(json.dumps({key_id: public.hex()}))


if __name__ == "__main__":
    main()
