"""Project records go permanently; shared grants and stored contents stay."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

from ._records import object_value
from ._settings import preference

if TYPE_CHECKING:
    from ._records import Records


def remove_project(records: Records, document: dict[str, object]) -> None:
    """Remove project-only records within the caller's write transaction."""
    identifier = cast(str, document["id"])
    records.db.execute(
        "DELETE FROM saved_records WHERE project=? AND (deleted=1 OR "
        "json_extract(document,'$.mediaType') IN (?,?))",
        (identifier, "application/x-dinkster-workflow+json", "application/x-dinkster-board+json"),
    )
    records.db.execute(
        "UPDATE saved_records SET project='',revision=revision+1,"
        "document=json_set(document,'$.project','','$.revision',revision+1) WHERE project=?",
        (identifier,),
    )
    records.db.execute(
        "UPDATE asset_observations SET project='',document=json_set(document,'$.project','') "
        "WHERE project=?",
        (identifier,),
    )
    for table in ("workflow_facts", "finished_history"):
        records.db.execute(f"DELETE FROM {table} WHERE project=?", (identifier,))
    folders = object_value(
        preference(records, "folders.projects.get", {})["folders"], "project folders"
    )
    values = object_value(folders["values"], "project folders")
    paths = [
        [key, identifier]
        for key in ("projects", "excluded", "outputs", "inputs", "hiddenModels")
        if identifier in object_value(values.get(key, {}), key)
    ]
    if paths:
        preference(
            records,
            "folders.projects.patch",
            {"revision": folders["revision"], "remove": paths},
        )
    records.db.execute("DELETE FROM project_openings WHERE id=?", (identifier,))
    records.db.execute("DELETE FROM projects WHERE id=?", (identifier,))
    records.db.execute(
        "INSERT INTO changes(kind,id,revision) VALUES ('project',?,?)",
        (identifier, cast(int, document["revision"]) + 1),
    )


def retire_deleted_projects(records: Records) -> None:
    """Finish old soft deletions without touching folders or their contents."""
    for (raw,) in records.db.execute(
        "SELECT document FROM projects WHERE json_extract(document,'$.deleted')=1 AND id<>'default'"
    ).fetchall():
        remove_project(records, object_value(json.loads(raw), "deleted project"))
