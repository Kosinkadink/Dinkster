"""Manage Home enrollment, local saved workflow approval and QA sharing."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

from dinkster_library import LibraryClient, LibraryError
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_store.primitives import atomic_write, read_text
from dinkster_supervisor.environment_state import dinkster_home, library_root
from dinkster_supervisor.home import request_home, running_status
from dinkster_supervisor.home_enrollment import HomeEnrollment
from dinkster_supervisor.home_remote_access import RemoteAccessConsent
from dinkster_supervisor.home_remote_access import main as consent_main

from .account import AccountError, AccountSession
from .services import resolve_services


def _check_project(library: LibraryClient, project_id: str, uid: str) -> None:
    project = library.call("projects.get", id=project_id)["project"]
    if not isinstance(project, dict) or project.get("deleted") or project.get("uid") != uid:
        raise AccountError("Project changed")


def withdraw(root: Path) -> None:
    for name in ("remote-run.toml", "remote-approval.json", "remote-request.json"):
        (root / name).unlink(missing_ok=True)


def allow_project(root: Path, library: LibraryClient, subject: str, project: str, uid: str) -> None:
    _check_project(library, project, uid)
    withdraw(root)
    atomic_write(
        root / "remote-run.toml",
        f'version=1\n[[tokens]]\ntoken="{secrets.token_hex(32)}"\n'
        f"principalId={json.dumps(subject)}\n[tokens.grants]\n"
        f'{json.dumps("project:" + uid)}=["assets:read","jobs:read","jobs:submit"]\n',
        mode=0o600,
    )


def _owner(args: argparse.Namespace, account: AccountSession) -> None:
    root = args.root.resolve(strict=True)
    approval = root / "remote-approval.json"
    request = root / "remote-request.json"
    permission = root / "remote-workflows.json"
    if args.operation == "withdraw-workflows":
        permission.unlink(missing_ok=True)
        print("Workflow listing withdrawn")
        return
    if args.operation == "withdraw-run":
        # The local operator can always stop access, even if Identity is offline.
        withdraw(root)
        print("Home project and workflow approval withdrawn")
        return
    identity = account.authenticated_identity("machines:manage")
    home = dinkster_home()
    enrollment = HomeEnrollment(home, RemoteAccessConsent(home)).active(
        account.services.identity_base
    )
    if not identity or not enrollment or identity[1] != enrollment["subject"]:
        raise AccountError("Sign in as the enrolled Home owner")
    running = running_status()
    status = running[1] if running else {}
    opened = status.get("open")
    if (
        status.get("state") != "ready"
        or type(status.get("selectionEpoch")) is not int
        or not isinstance(opened, dict)
        or opened.get("root") != str(root)
        or opened.get("engine") != "main"
    ):
        raise AccountError("Open the dedicated Home installation first")
    if args.operation == "allow-workflows":
        if not args.project or not args.uid:
            raise AccountError("Choose --project and its exact --uid")
        with LibraryClient(Path(library_root(root))) as library:
            _check_project(library, args.project, args.uid)
        atomic_write(
            permission,
            json.dumps(
                dict(
                    subject=identity[1],
                    enrollment=enrollment["id"],
                    project=args.project,
                    uid=args.uid,
                )
            ),
            mode=0o600,
        )
        print("Owner workflow listing allowed for this project")
        return
    if args.operation == "share-compute":
        from dinkster_assets import is_digest
        from dinkster_supervisor.environment_stores import installation_name

        from .shared_compute import installation_pin

        if not args.team or not args.email or not args.node or str(args.home) != enrollment["id"]:
            raise AccountError(
                "Choose the enrolled --home, --team, --email and trusted --node types"
            )
        if not all(is_digest(digest) for digest in args.model_digest):
            raise AccountError("Choose an exact model digest")
        pin = installation_pin(
            root, enrollment, str(status["homeId"]), cast(int, status["selectionEpoch"])
        )
        approval_dir = root / "remote-compute"
        approval_dir.mkdir(mode=0o700, exist_ok=True)
        result = account.compute_request(
            identity[0],
            args.home,
            document={
                "team": str(args.team),
                "email": args.email,
                "compute": args.node,
                "installation": pin,
                "label": installation_name(root) or "Installation",
            },
        )
        grant = str(UUID(str(result["id"])))
        approval = {"pin": pin, "nodes": args.node, "models": args.model_digest}
        atomic_write(approval_dir / grant, json.dumps(approval), mode=0o600)
        print(json.dumps(result))
        return
    if args.operation == "allow-project":
        if not args.project or not args.uid:
            raise AccountError("Choose --project and its exact --uid")
        with LibraryClient(Path(library_root(root))) as library:
            allow_project(root, library, identity[1], args.project, args.uid)
        print("Project discovery allowed. Refresh the remote picker before approving a run.")
        return
    pending = json.loads(read_text(request))
    if (
        not isinstance(pending, dict)
        or pending.get("subject") != identity[1]
        or pending.get("enrollment") != enrollment["id"]
        or pending.get("home") != status.get("homeId")
        or pending.get("selection") != status.get("selectionEpoch")
    ):
        raise AccountError("Refresh the remote picker")
    if args.operation == "pending-run":
        print(json.dumps(pending))
        return
    if not args.challenge or pending.get("challenge") != args.challenge:
        raise AccountError("Review the current pending-run challenge")
    if not args.record or not args.revision or not args.node or not args.target or not args.uid:
        raise AccountError("Choose --uid, --record, --revision, --node and --target")
    with LibraryClient(Path(library_root(root))) as library:
        row = library.call("records.get", scope="local", id=args.record)["record"]
        if (
            not isinstance(row, dict)
            or row.get("revision") != args.revision
            or row.get("mediaType") != WORKFLOW_MEDIA_TYPE
        ):
            raise AccountError("Saved workflow changed")
        _check_project(library, row["project"], args.uid)
    atomic_write(
        approval,
        json.dumps(
            dict(
                challenge=args.challenge,
                uid=args.uid,
                record=args.record,
                revision=args.revision,
                digest=row["digest"],
                nodes=args.node,
                targets=args.target,
            )
        ),
    )
    print("Approval recorded. Refresh the remote picker to verify availability.")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"status", "enable", "revoke"}:
        return consent_main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    owner = (
        "allow-workflows",
        "withdraw-workflows",
        "allow-project",
        "pending-run",
        "approve-run",
        "withdraw-run",
        "share-compute",
        "withdraw-compute",
    )
    sharing = ("selected", "share", "shares", "unshare", "run-shared", "shared-result")
    parser.add_argument("operation", choices=("enroll", "list", "workflows", *owner, *sharing))
    parser.add_argument("--project")
    parser.add_argument("--uid")
    parser.add_argument("--challenge")
    parser.add_argument("--revision", type=int)
    parser.add_argument(
        "--node", action="append", help="trusted offline node type; repeat as needed"
    )
    parser.add_argument(
        "--model-digest",
        action="append",
        default=[],
        help="allow this installed model; repeat as needed",
    )
    parser.add_argument(
        "--target", action="append", help="ordered target node ID; repeat as needed"
    )
    parser.add_argument("--root", type=Path, required=True, help="installation with native sign-in")
    parser.add_argument("--name", help="name to show for this Home")
    parser.add_argument("--home", type=UUID, help="Home id from list")
    parser.add_argument("--team", type=UUID, help="existing team id for share")
    parser.add_argument("--email", help="verified QA teammate email for share")
    parser.add_argument("--record", help="saved workflow record to approve, share or run")
    parser.add_argument("--share-id", type=UUID, help="grant from shares, for unshare")
    parser.add_argument("--job", type=UUID, help="job from run-shared, for shared-result")
    args = parser.parse_args(argv)
    try:
        if args.operation == "withdraw-compute":
            if not args.share_id:
                raise AccountError("Choose --share-id")
            root = args.root.resolve(strict=True)
            (root / "remote-compute" / str(args.share_id)).unlink(missing_ok=True)
            print("Local compute approval withdrawn. Use unshare to remove the directory entry.")
            return 0
        services = resolve_services(
            os.environ.get("DINKSTER_SERVICES", "production"),
            identity_base=os.environ.get("DINKSTER_ACCOUNT_IDENTITY_BASE"),
            machine_client_id=os.environ.get("DINKSTER_ACCOUNT_MACHINE_CLIENT_ID"),
            catalog_base=os.environ.get("DINKSTER_REMOTE_CATALOG_BASE"),
            gateway_base=os.environ.get("DINKSTER_REMOTE_GATEWAY_BASE"),
        )
        account = AccountSession(services, install_root=args.root)
        if args.operation in {"workflows", "allow-workflows"} and (
            services.environment != "production"
            or services.identity_base != resolve_services().identity_base
            or not services.machine_client_id
        ):
            raise AccountError("Owner reads require the registered production machine client")
        if args.operation == "workflows":
            from .development_home_runs import SAVED_WORKFLOWS

            if not args.home or not args.project or not args.uid:
                raise AccountError("Choose --home, --project and its exact --uid")
            identity = account.authenticated_identity("machines:manage")
            if not identity:
                raise AccountError("Sign in with machine permission")
            status = account.development_home_request(
                args.home, "/supervisor/status", expected_session=identity[0]
            )
            rows = status.get("installations")
            if (
                not isinstance(rows, list)
                or len(rows) != 1
                or not isinstance(rows[0], dict)
                or rows[0].get("selected") is not True
                or not isinstance(rows[0].get("handle"), str)
            ):
                raise AccountError("Choose the dedicated installation again")
            result = account.development_home_request(
                args.home,
                SAVED_WORKFLOWS,
                handle=rows[0]["handle"],
                project=args.project,
                expected_project_uid=args.uid,
                expected_session=identity[0],
            )
            print(json.dumps(result))
            return 0
        if args.operation in owner:
            _owner(args, account)
            return 0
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
        result = enroll(account, running[0], identity[1], args.name, consent["revision"])
        print(json.dumps(result))
        return 0
    except (ValueError, OSError, LibraryError) as error:
        print(f"remote-access: {error}", file=sys.stderr)
        return 1


def enroll(
    account: AccountSession, url: str, subject: str, name: str, revision: object
) -> dict[str, object]:
    record = request_home(
        url + "/supervisor/remote-enrollment",
        {
            "identity": account.services.identity_base,
            "subject": subject,
            "name": name,
            "revision": revision,
        },
    )
    if record is None or "error" in record:
        raise AccountError("Home enrollment unavailable; inspect remote-access status")
    result = account.enroll_home(cast("dict[str, str]", record))
    current = request_home(url + "/supervisor/remote-access")
    if not current or not current.get("enabled") or current.get("revision") != revision:
        raise AccountError("Home consent changed during enrollment; connection remains disabled")
    return result
