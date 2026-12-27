"""Opt-in Home enrollment using the existing native account, without remote execution."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import cast

from dinkster_supervisor.home import request_home, running_status
from dinkster_supervisor.home_remote_access import main as consent_main

from .account import AccountError, AccountSession
from .services import resolve_services


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"status", "enable", "revoke"}:
        return consent_main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("enroll", "list"))
    parser.add_argument("--root", type=Path, required=True, help="installation with native sign-in")
    parser.add_argument("--name", help="name to show for this Home")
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
