"""Home-owned local consent, separate from accounts and installation authority."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4

from dinkster_store.primitives import lock_file, read_text

from .environment_state import write_document


@dataclass(frozen=True)
class Consent:
    enabled: bool = False
    revision: str | None = None

    def wire(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "revision": self.revision,
            "connection": "not-configured",
        }


class RemoteAccessConsent:
    """One durable choice per Home, never per open engine or signed-in install.

    A future Home connector must capture the enabled revision, check ``permits``
    before connecting/reconnecting and admitting remote work, and close its
    connection and cancel its tasks when consent changes. No connector exists
    here; consent grants no machine, library, software or spending permission.
    """

    def __init__(self, home: Path) -> None:
        self._path = home / "remote-access.json"

    def read(self) -> Consent:
        try:
            raw: object = json.loads(read_text(self._path, encoding="utf-8"))
        except FileNotFoundError:
            return Consent()
        if not isinstance(raw, dict):
            raise ValueError("invalid Home remote-access consent")
        value = cast("dict[str, object]", raw)
        enabled, revision = value.get("enabled"), value.get("revision")
        if (
            value.get("format") != "dinkster.home-remote-access/1"
            or not isinstance(enabled, bool)
            or not isinstance(revision, str)
            or not revision
        ):
            raise ValueError("invalid Home remote-access consent")
        return Consent(enabled, revision)

    def set_enabled(self, enabled: bool) -> Consent:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with lock_file(self._path.with_suffix(".lock"), timeout=5):
            # Revoke can repair unreadable consent; enable never silently repairs it.
            try:
                previous = self.read()
            except (OSError, ValueError):
                if enabled:
                    raise
                previous = None
            if previous is not None and previous.enabled == enabled:
                return previous
            choice = Consent(enabled, uuid4().hex)
            write_document(
                self._path,
                {
                    "format": "dinkster.home-remote-access/1",
                    "enabled": choice.enabled,
                    "revision": choice.revision,
                },
            )
            return choice

    def permits(self, revision: str) -> bool:
        """Fail closed for old, revoked, missing or unreadable consent."""
        try:
            choice = self.read()
        except (OSError, ValueError):
            return False
        return choice.enabled and choice.revision == revision


def main(argv: list[str] | None = None) -> int:
    """Use the running Home's local control boundary; never edit state offline."""
    from .home import request_home, running_status

    parser = argparse.ArgumentParser(description="Choose remote access for this Dinkster Home")
    parser.add_argument("operation", choices=("status", "enable", "revoke"))
    args = parser.parse_args(argv)
    running = running_status()
    if running is None:
        print("The Dinkster Home process is not running.", file=sys.stderr)
        return 1
    body = None if args.operation == "status" else {"enabled": args.operation == "enable"}
    answer = request_home(running[0] + "/supervisor/remote-access", body)
    if answer is None or "error" in answer:
        print(json.dumps(answer or {"error": "home-unavailable"}), file=sys.stderr)
        return 1
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
