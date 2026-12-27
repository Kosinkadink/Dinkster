"""Manage Home enrollment and QA saved workflow sharing with the native sign-in."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

from dinkster_supervisor.home import request_home, running_status
from dinkster_supervisor.home_remote_access import main as consent_main

from .account import AccountError, AccountSession
from .services import resolve_services


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"status", "enable", "revoke"}:
        return consent_main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    sharing = ("selected", "share", "shares", "unshare", "run-shared", "shared-result")
    parser.add_argument("operation", choices=("enroll", "list", *sharing))
    parser.add_argument("--root", type=Path, required=True, help="installation with native sign-in")
    parser.add_argument("--name", help="name to show for this Home")
    parser.add_argument("--home", type=UUID, help="Home id from list")
    parser.add_argument("--team", type=UUID, help="existing team id for share")
    parser.add_argument("--email", help="verified QA teammate email for share")
    parser.add_argument("--record", help="record from selected, for share or run-shared")
    parser.add_argument("--share-id", type=UUID, help="grant from shares, for unshare")
    parser.add_argument("--job", type=UUID, help="job from run-shared, for shared-result")
    args = parser.parse_args(argv)
    try:
        services = resolve_services(
            os.environ.get("DINKSTER_SERVICES", "production"),
            identity_base=os.environ.get("DINKSTER_ACCOUNT_IDENTITY_BASE"),
            machine_client_id=os.environ.get("DINKSTER_ACCOUNT_MACHINE_CLIENT_ID"),
            catalog_base=os.environ.get("DINKSTER_REMOTE_CATALOG_BASE"),
            gateway_base=os.environ.get("DINKSTER_REMOTE_GATEWAY_BASE"),
        )
        account = AccountSession(services, install_root=args.root)
        if args.operation == "list":
            print(json.dumps(account.homes()))
            return 0
        if args.operation in sharing:
            if not args.home:
                parser.error("Choose --home from list")
            if args.operation == "run-shared":
                args.job = uuid4()
                print(
                    f"Check with shared-result --job {args.job}; do not resubmit if disconnected.",
                    file=sys.stderr,
                    flush=True,
                )
            print(
                json.dumps(
                    account.shared_workflow(
                        args.home,
                        args.operation,
                        team=args.team,
                        email=args.email,
                        record=args.record,
                        share=args.share_id,
                        job=args.job,
                    )
                )
            )
            return 0
        if not args.name:
            raise AccountError("enroll requires --name")
        running = running_status()
        if running is None:
            raise AccountError("The Dinkster Home process is not running")
        consent = request_home(running[0] + "/supervisor/remote-access")
        if not consent or not consent.get("enabled"):
            raise AccountError("Run remote-access enable before enrolling this Home")
        identity = account.authenticated_identity("machines:manage")
        if identity is None:
            raise AccountError("Sign in with machine permission before enrolling this Home")
        record = request_home(
            running[0] + "/supervisor/remote-enrollment",
            {
                "identity": services.identity_base,
                "subject": identity[1],
                "name": args.name,
                "revision": consent["revision"],
            },
        )
        if record is None or "error" in record:
            raise AccountError("Home enrollment unavailable; inspect remote-access status")
        result = account.enroll_home(cast("dict[str, str]", record))
        current = request_home(running[0] + "/supervisor/remote-access")
        if (
            not current
            or not current.get("enabled")
            or current.get("revision") != consent["revision"]
        ):
            raise AccountError(
                "Home consent changed during enrollment; connection remains disabled"
            )
        print(json.dumps(result))
        return 0
    except (ValueError, OSError) as error:
        print(f"remote-access: {error}", file=sys.stderr)
        return 1
