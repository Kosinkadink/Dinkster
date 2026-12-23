"""Machine startup level and person grants, independent of project grants."""

import json
from contextlib import closing
from pathlib import Path

from dinkster_store.primitives import open_sqlite

MACHINE_PERMISSIONS = frozenset(
    {
        "manage-storage",
        "manage-software",
        "control-engine",
        "see-machine-details",
        "manage-access",
    }
)
ACCESS_LEVELS = frozenset({"locked", "this-computer-only", "signed-in-people", "open"})


class MachineAccessPolicy:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(open_sqlite(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS machine_settings "
                "(name TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS machine_permissions (issuer TEXT NOT NULL, "
                "principal_id TEXT NOT NULL, permission TEXT NOT NULL, "
                "PRIMARY KEY (issuer, principal_id, permission))"
            )

    def set_level(self, level: str) -> None:
        if level not in ACCESS_LEVELS:
            raise ValueError("unknown machine access level")
        with closing(open_sqlite(self.path)) as db, db:
            db.execute(
                "INSERT INTO machine_settings VALUES ('startup_level', ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (level,),
            )

    def set_permissions(self, issuer: str, principal_id: str, permissions: frozenset[str]) -> None:
        if not issuer or not principal_id or not permissions <= MACHINE_PERMISSIONS:
            raise ValueError("invalid machine permission grant")
        with closing(open_sqlite(self.path)) as db, db:
            db.execute(
                "DELETE FROM machine_permissions WHERE issuer = ? AND principal_id = ?",
                (json.dumps(issuer), principal_id),
            )
            db.executemany(
                "INSERT INTO machine_permissions VALUES (?, ?, ?)",
                [(json.dumps(issuer), principal_id, permission) for permission in permissions],
            )

    def permissions_for(self, issuer: str, principal_id: str) -> frozenset[str]:
        """Resolve a verified remote human; the private socket never implies locality."""
        with closing(open_sqlite(self.path)) as db:
            row = db.execute(
                "SELECT value FROM machine_settings WHERE name = 'startup_level'"
            ).fetchone()
            level = row[0] if row else "this-computer-only"
            if level == "open":
                return MACHINE_PERMISSIONS
            if level != "signed-in-people":
                return frozenset()
            return frozenset(
                row[0]
                for row in db.execute(
                    "SELECT permission FROM machine_permissions "
                    "WHERE issuer = ? AND principal_id = ?",
                    (json.dumps(issuer), principal_id),
                )
            )
