"""Record conversion preserves sources and publication resumes its committed snapshot."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from dinkster_assets import AssetRef, LibraryStore, digest_bytes
from dinkster_library import LibraryClient, LibraryError
from dinkster_library._migration import stage_records
from dinkster_server import HistoryRecord, HistoryStore
from filelock import FileLock


@pytest.mark.parametrize(
    "interrupted",
    [None, "backup", "stop", "records", "state", "owner", "account", "format", "complete"],
)
def test_publication_moves_records_once_and_keeps_later_edits(
    tmp_path: Path, interrupted: str | None
) -> None:
    from alembic.util.exc import CommandError

    root, account, state = [tmp_path / name for name in ("library", "account", "engine")]
    store = LibraryStore(root / "library.sqlite")
    record = store.create("private", "Original", digest_bytes(b"workflow"), "application/json")
    store.close()
    (root / "settings.json").write_text('{"jobs":{"maxRunningJobs":3}}')
    (root / "project-folders.json").write_text('{"version":1,"shared":["imports"]}')
    (root / "worker-state").mkdir()
    (root / "worker-state/mounts-snapshot.json").write_bytes(b"original worker state")
    account.mkdir()
    (account / "model-settings.json").write_text(
        '{"version":1,"locations":[],"downloadLocation":null,"disabled":true}'
    )
    command = [
        sys.executable,
        "-m",
        "dinkster_library",
        "--library",
        str(root),
        "--migrate-records",
        "--engine",
        "12" * 16,
        "--engine-state",
        str(state),
        "--environment",
        "example",
    ]
    environment = dict(os.environ, DINKSTER_HOME=str(account))
    if interrupted is not None:
        target = {
            "backup": root / "record-migration.json",
            "stop": root / "library.sqlite",
            "records": root / "records.sqlite",
            "state": state / "worker-state/mounts-snapshot.json",
            "owner": state / "owner.json",
            "account": account / "model-settings.sqlite",
            "format": root / "library-format.json",
            "complete": root / "record-migration.json",
        }[interrupted]
        injection = f"""
import json, os, runpy, sys
from pathlib import Path
replace = os.replace
def interrupted_replace(source, destination):
    replace(source, destination)
    if Path(destination) == Path({str(target)!r}):
        complete = (
            json.loads(Path(destination).read_text()).get('complete') is True
            if {interrupted!r} == 'complete' else False
        )
        if {interrupted!r} != 'complete' or complete:
            os._exit(77)
os.replace = interrupted_replace
sys.argv = ['dinkster-library', *sys.argv[1:]]
runpy.run_module('dinkster_library', run_name='__main__')
"""
        stopped = subprocess.run(
            [sys.executable, "-c", injection, *command[3:]],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert stopped.returncode == 77, stopped.stderr
    subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
    from dinkster_server.auth import PrincipalPermissionStore

    permissions = PrincipalPermissionStore(root / "principals.sqlite")
    permissions.close()
    (root / "project-folders.json").write_text('{"version":1,"shared":[]}')
    with pytest.raises(CommandError, match="library-code-owns-this-library"):
        LibraryStore(root / "library.sqlite")
    with closing(sqlite3.connect(root / "records.sqlite")) as db:
        row = db.execute("SELECT id,revision,document FROM saved_records").fetchone()
        assert row[:2] == (record.id, 1)
        assert json.loads(row[2]) == dict(record.to_wire(), project="default")
        assert json.loads(
            db.execute(
                "SELECT document FROM settings_records WHERE kind='environment' AND id='example'"
            ).fetchone()[0]
        ) == {"jobs": {"maxRunningJobs": 3}}
    with LibraryClient(root) as helper:
        original = dict(record.to_wire(), project="default", revision=1)
        assert helper.call("records.get", scope="private", id=record.id) == {"record": original}
        assert helper.call("records.list", scope="private") == {
            "records": [original],
            "cursor": None,
        }
        assert helper.call("workflows.read", scope="private", id=record.id) == {"record": original}
        assert helper.call("assets.recorded", digests=[record.digest]) == {
            "digests": [record.digest]
        }
        assert helper.call("assets.list", scope="private") == {"assets": [], "cursor": None}
        assert helper.call("settings.get", environment="example")["settings"] == {
            "environment": "example",
            "revision": 1,
            "values": {"jobs": {"maxRunningJobs": 3}},
        }
        assert helper.call("sources.provenance.get", digest=record.digest) == {"record": None}
        assert helper.call("sources.receipts.list") == {"items": [], "cursor": None}
        assert helper.call("dependencies.get", digest=record.digest) == {"dependencies": None}
        folders = cast("dict[str, object]", helper.call("folders.projects.get")["folders"])
        assert folders["values"] == {
            "version": 1,
            "shared": ["imports"],
        }
        assert helper.call("permissions.get", principalId="person") == {
            "permissions": {"principalId": "person", "revision": 0, "values": {}}
        }
        helper.call(
            "records.patch",
            scope="private",
            id=record.id,
            revision=1,
            patch={"name": "Edited after migration"},
        )
        newer = cast(
            "dict[str, object]", helper.call("records.get", scope="private", id=record.id)["record"]
        )
        assert newer == {
            **original,
            "name": "Edited after migration",
            "revision": 2,
            "modified": newer["modified"],
        }
    assert (state / "worker-state/mounts-snapshot.json").read_bytes() == b"original worker state"
    assert not (root / "worker-state").exists()
    assert not (root / "settings.json").exists()
    assert not (account / "model-settings.json").exists()
    with closing(sqlite3.connect(account / "model-settings.sqlite")) as db:
        values = json.loads(db.execute("SELECT document FROM preferences").fetchone()[0])
        assert values == {"locations": {}, "order": [], "downloadLocation": None, "disabled": True}
        with db:
            db.execute("UPDATE preferences SET document=?", ('{"later":true}',))
    (state / "worker-state/mounts-snapshot.json").write_bytes(b"later worker state")
    subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
    with closing(sqlite3.connect(root / "records.sqlite")) as db:
        assert json.loads(db.execute("SELECT document FROM saved_records").fetchone()[0]) == newer
    with closing(sqlite3.connect(account / "model-settings.sqlite")) as db:
        assert json.loads(db.execute("SELECT document FROM preferences").fetchone()[0]) == {
            "later": True
        }
    assert (state / "worker-state/mounts-snapshot.json").read_bytes() == b"later worker state"
    backups = list((root / "backups").glob("before-migration-*/manifest.json"))
    assert len(backups) == 1
    assert (backups[0].parent / "library/worker-state/mounts-snapshot.json").read_bytes() == (
        b"original worker state"
    )
    journal = root / "record-migration.json"
    completed = json.loads(journal.read_text())
    journal.write_text(json.dumps(dict(completed, complete=False)))
    with pytest.raises(LibraryError) as incomplete:
        LibraryClient(root)
    assert incomplete.value.code == "migration"
    journal.write_text(json.dumps(completed))
    marker = root / "library-format.json"
    requirements = json.loads(marker.read_text())
    marker.write_text(json.dumps(dict(requirements, libraryApi=2)))
    with pytest.raises(LibraryError) as newer_format:
        LibraryClient(root)
    assert newer_format.value.code == "format"


@pytest.mark.parametrize("sources", ["sqlite", "both", "frozen"])
def test_account_sqlite_wins_without_losing_frozen_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sources: str
) -> None:
    from dinkster_assets import MountsError
    from dinkster_library._migration import record_backup

    from dinkster.model_settings import ModelSettings

    root, account, state = [tmp_path / name for name in ("library", "account", "engine")]
    account.mkdir()
    monkeypatch.setenv("DINKSTER_HOME", str(account))
    settings = account / "model-settings.json"
    settings.write_text('{"version":1,"locations":[],"downloadLocation":null}')
    stale = ModelSettings.load()
    legacy = json.dumps(
        {
            "version": 1,
            "locations": [
                {"id": "json-only", "path": str(tmp_path / "json-models"), "mode": "readwrite"}
            ],
            "downloadLocation": "json-only",
        }
    ).encode()
    settings.write_bytes(legacy)
    selections = account / "model-file-selections.json"
    selected = b"[]\n"
    selections.write_bytes(selected)
    values = {
        "locations": {
            "sqlite-only": {"path": str(tmp_path / "sqlite-models"), "mode": "readwrite"}
        },
        "order": ["sqlite-only"],
        "downloadLocation": "sqlite-only",
        "sqliteOnly": {"retained": True},
        "files": {"sqlite.safetensors": {"note": "also retained"}},
    }
    database = account / "model-settings.sqlite"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("PRAGMA user_version=1")
        db.execute(
            "CREATE TABLE preferences (id INTEGER PRIMARY KEY CHECK(id=1), "
            "revision INTEGER NOT NULL, document TEXT NOT NULL)"
        )
        db.execute("INSERT INTO preferences VALUES (1,7,?)", (json.dumps(values),))
    for operation in (ModelSettings.load, lambda: stale.save(stale.revision)):
        with pytest.raises(MountsError, match="library helper"):
            operation()
        assert settings.read_bytes() == legacy
    if sources == "sqlite":
        settings.unlink()
        selections.unlink()
    elif sources == "frozen":
        # This is the durable state left by a converter that refused both stores.
        with record_backup(root, account):
            pass
        journal = root / "record-migration.json"
        frozen = json.loads(journal.read_text())
        frozen["publication"] = {"engine": "34" * 16, "state": str(state), "environment": None}
        journal.write_text(json.dumps(frozen))
        settings.unlink()
        selections.unlink()
    if not settings.exists():
        with pytest.raises(MountsError, match="library helper"):
            ModelSettings.load()
        assert not settings.exists()
    before = database.read_bytes()
    command = [
        sys.executable,
        "-m",
        "dinkster_library",
        "--library",
        str(root),
        "--migrate-records",
        "--engine",
        "34" * 16,
        "--engine-state",
        str(state),
    ]
    migrated = subprocess.run(command, capture_output=True, text=True, check=True)
    journal = json.loads((root / "record-migration.json").read_text())
    assert journal["complete"] is True
    backup = root / "backups" / journal["backup"] / "account"
    if sources != "sqlite":
        assert "Using model-settings.sqlite" in migrated.stderr
        assert str(backup) in migrated.stderr
        assert (backup / settings.name).read_bytes() == legacy
        assert (backup / selections.name).read_bytes() == selected
    assert not settings.exists()
    assert not selections.exists()
    if sources == "sqlite":
        assert database.read_bytes() == before
    with closing(sqlite3.connect(database)) as db:
        revision, document = db.execute("SELECT revision,document FROM preferences").fetchone()
        assert revision == 7
        assert json.loads(document) == values
        with db:
            db.execute("UPDATE preferences SET revision=8, document=?", ('{"later":true}',))
    with closing(sqlite3.connect(backup / database.name)) as db:
        revision, document = db.execute("SELECT revision,document FROM preferences").fetchone()
        assert revision == 7
        assert json.loads(document) == values
    subprocess.run(command, capture_output=True, text=True, check=True)
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT revision,document FROM preferences").fetchone() == (
            8,
            '{"later":true}',
        )
    assert len(list((root / "backups").iterdir())) == 1


def test_staging_preserves_legacy_records_and_does_not_activate(tmp_path: Path) -> None:
    root, account = tmp_path / "library", tmp_path / "account"
    store = LibraryStore(root / "library.sqlite")
    digest = digest_bytes(b"retained workflow")
    record = store.create("private", "Original", digest, "application/json", labels=["kept"])
    store.close()
    history = HistoryStore(root / "history.sqlite")
    finished = HistoryRecord(
        run_id="run-unique",
        scope="private",
        client_id="client",
        job_id="job",
        state="failed",
        priority=7,
        submitted_at=10,
        started_at=11,
        finished_at=13,
        principal_id="person",
        attempt=3,
        error={"message": "failure"},
        executed=2,
        cached=4,
        skipped=1,
        thumbnail=AssetRef(digest, "preview.png", 12, "image/png"),
        asset_digests=(digest,),
        workflow_name="Migrated flow",
        unmade_outputs={"video": ["images", "audio"]},
    )
    history.put(finished)
    history.close()
    with closing(sqlite3.connect(root / "principals.sqlite")) as db, db:
        db.execute(
            "CREATE TABLE principal_permissions (principal_id TEXT, category TEXT, enabled INT)"
        )
        db.execute(
            "INSERT INTO principal_permissions VALUES ('person','unknown-future-category',0)"
        )
    account.mkdir()
    settings = b'{"version": 1, "locations": [], "downloadLocation": null, "disabled": true}\n'
    (account / "model-settings.json").write_bytes(settings)
    sources = {p.name: p.read_bytes() for p in root.glob("*.sqlite")}
    with stage_records(root, account, "engine-one") as (staged, backup):
        saved = staged.db.execute("SELECT id,revision,document FROM saved_records").fetchone()
        assert saved[:2] == (record.id, 1)
        assert json.loads(saved[2]) == dict(record.to_wire(), project="default")
        row = staged.db.execute("SELECT document FROM finished_history").fetchone()
        assert json.loads(row[0]) == dict(finished.to_wire(), assetDigests=[digest])
        assert staged.db.execute("SELECT document FROM permission_records").fetchone() == (
            '{"unknown-future-category":false}',
        )
        assert (backup / "account/model-settings.json").read_bytes() == settings
    assert {p.name: p.read_bytes() for p in root.glob("*.sqlite")} == sources
    # Helper startup may create empty tables, but cannot publish staged records.
    with LibraryClient(root) as helper:
        capabilities = helper.hello["capabilities"]
        assert isinstance(capabilities, list) and "projects" in capabilities
        with pytest.raises(LibraryError) as legacy:
            helper.call("records.get", scope="private", id=record.id)
        assert legacy.value.code == "migration"
    with closing(sqlite3.connect(root / "records.sqlite")) as db:
        for table in ("saved_records", "finished_history", "permission_records"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert {
        p.name: p.read_bytes() for p in root.glob("*.sqlite") if p.name != "records.sqlite"
    } == sources
    assert not (root / "library-format.json").exists()


@pytest.mark.parametrize("damage", (None, "missing", "changed", "manifest", "extra"))
def test_killed_staging_retries_the_verified_wal_snapshot(
    tmp_path: Path, damage: str | None
) -> None:
    root, account = tmp_path / "library", tmp_path / "account"
    root.mkdir()
    # Keep the connection open: the committed row has not been checkpointed out of WAL.
    with closing(sqlite3.connect(root / "library.sqlite")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE committed (value TEXT)")
        db.execute("INSERT INTO committed VALUES ('original')")
        db.commit()
        script = """
import sys
from pathlib import Path
from dinkster_library._migration import record_backup
with record_backup(Path(sys.argv[1]), Path(sys.argv[2])):
    print('snapshot committed', flush=True)
    sys.stdin.read()
"""
        child = subprocess.Popen(
            [sys.executable, "-c", script, str(root), str(account)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert child.stdout is not None
            assert child.stdout.readline().strip() == "snapshot committed"
        finally:
            child.kill()
            child.communicate(timeout=10)
        journal = (root / "record-migration.json").read_bytes()
        backup = root / "backups" / json.loads(journal)["backup"]
        with closing(sqlite3.connect(backup / "library/library.sqlite")) as snapshot:
            assert snapshot.execute("SELECT value FROM committed").fetchall() == [("original",)]
        db.execute("UPDATE committed SET value='partially replaced live source'")
        db.commit()
        if damage == "missing":
            (backup / "library/library.sqlite").unlink()
        elif damage == "changed":
            with (backup / "library/library.sqlite").open("ab") as stream:
                stream.write(b"corrupt")
        elif damage == "extra":
            (backup / "library/settings.json").write_text('{"unverified": true}')
        elif damage == "manifest":
            manifest = backup / "manifest.json"
            document = json.loads(manifest.read_text())
            document["files"] = {}
            manifest.write_text(json.dumps(document))
        from dinkster_library._migration import record_backup

        if damage:
            with pytest.raises(LibraryError):
                with record_backup(root, account):
                    pytest.fail("damaged snapshot accepted")
        else:
            with record_backup(root, account) as recovered:
                assert recovered == backup
                with closing(sqlite3.connect(recovered / "library/library.sqlite")) as snapshot:
                    assert snapshot.execute("SELECT value FROM committed").fetchall() == [
                        ("original",)
                    ]
        assert (root / "record-migration.json").read_bytes() == journal


@pytest.mark.parametrize("point", ["backup", "conversion"])
def test_working_state_staging_retries_frozen_jobs_sessions_and_files(
    tmp_path: Path, point: str
) -> None:
    from dinkster_collab.sessions import DocumentSession
    from dinkster_collab.store import SessionStore
    from dinkster_graph import Graph
    from dinkster_server.journal import JournalStore
    from dinkster_server.queue import Job, JobKey

    root, account = tmp_path / "library", tmp_path / "account"
    history = HistoryStore(root / "history.sqlite")
    pending = Job(
        key=JobKey("client", "pending"),
        graph=Graph(nodes={}),
        targets=(),
        priority=7,
        run_id="accepted-before-migration",
        fingerprint="unchanged-fingerprint",
        scope="private",
        source_document="blake3:" + "ab" * 32,
    )
    history.job_accepted(pending)
    history.close()
    sessions = SessionStore(root / "sessions.sqlite")
    session = DocumentSession("tab", "private", "workflow", {"nodes": ["original"]})
    sessions.put_session(session)
    sessions.close()
    execution = JournalStore(root / "execution.sqlite")
    event = execution.append("run", "original", {"step": 7}, durable=True, timestamp=13.0)
    execution.close()
    files = {
        "worker-state/mounts-snapshot.json": b'{"original": true}',
        "value-store/ab/value.bin": b"retained remote value",
    }
    for name, payload in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    journal = root / "worker-state/asset-indexes/test.sqlite"
    journal.parent.mkdir()
    with closing(sqlite3.connect(journal)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE contents (value TEXT)")
        db.execute("INSERT INTO contents VALUES ('committed WAL row')")
        db.commit()
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                """
import sys
from pathlib import Path
from dinkster_library._migration import record_backup, stage_records
root, account, point = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
context = (
    record_backup(root, account) if point == 'backup'
    else stage_records(root, account, 'engine')
)
with context:
    print('staged', flush=True)
    sys.stdin.read()
""",
                str(root),
                str(account),
                point,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert child.stdout is not None and child.stdout.readline().strip() == "staged"
        finally:
            child.kill()
            child.communicate(timeout=10)
        db.execute("UPDATE contents SET value='later live row'")
        db.commit()
        history = HistoryStore(root / "history.sqlite")
        assert [row.run_id for row in history.recover_interrupted()] == [pending.run_id]
        history.close()
        sessions = SessionStore(root / "sessions.sqlite")
        sessions.delete_session(session.session_id)
        sessions.close()
        for name in files:
            (root / name).write_bytes(b"later live file")
        for _ in range(2):
            with stage_records(root, account, "engine") as (records, backup):
                state = records.root / "engine-state"
                # Terminal history comes from the original snapshot, not the later recovery.
                assert records.db.execute("SELECT count(*) FROM finished_history").fetchone() == (
                    0,
                )
                with closing(sqlite3.connect(state / "accepted.sqlite")) as accepted:
                    assert accepted.execute(
                        "SELECT run_id,scope,priority,fingerprint,source_document FROM accepted"
                    ).fetchall() == [
                        (
                            pending.run_id,
                            "private",
                            7,
                            "unchanged-fingerprint",
                            "blake3:" + "ab" * 32,
                        )
                    ]
                    assert accepted.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall() == [("accepted",)]
                restored = SessionStore(state / "sessions.sqlite")
                try:
                    assert restored.load_all() == [session]
                finally:
                    restored.close()
                execution = JournalStore(state / "execution.sqlite")
                try:
                    assert execution.read("run").records == (event,)
                finally:
                    execution.close()
                for name, payload in files.items():
                    assert (state / name).read_bytes() == payload
                with closing(
                    sqlite3.connect(state / "worker-state/asset-indexes/test.sqlite")
                ) as copy:
                    assert copy.execute("SELECT value FROM contents").fetchall() == [
                        ("committed WAL row",)
                    ]
                manifest = json.loads((backup / "manifest.json").read_text())
                assert manifest["engineWorkingState"] == 1
                assert not any(name.endswith(("-wal", "-shm")) for name in manifest["files"])
    assert not (root / "engine-state").exists()
    assert not (root / "library-format.json").exists()
    assert all((root / name).read_bytes() == b"later live file" for name in files)


@pytest.mark.parametrize("existing", (False, True))
def test_direct_engine_refuses_migration_lock_before_staging(
    tmp_path: Path, existing: bool
) -> None:
    if existing:
        (tmp_path / ".engine.lock").write_bytes(b'\0{"name":"previous engine"}')
    script = """
import sys
from pathlib import Path
from dinkster_store.library_lock import engine_lock, LibraryInUse
try:
    with engine_lock(Path(sys.argv[1]), 'competing engine'):
        with engine_lock(Path(sys.argv[1]), 'nested engine'):
            pass
except LibraryInUse:
    raise SystemExit(42)
"""
    with FileLock(tmp_path / ".engine.lock", timeout=0, preserve_lock_file=True):
        assert subprocess.run([sys.executable, "-c", script, str(tmp_path)]).returncode == 42
    for _ in range(2):
        assert subprocess.run([sys.executable, "-c", script, str(tmp_path)]).returncode == 0


def test_staging_refuses_attached_helper_and_competing_direct_engine(tmp_path: Path) -> None:
    root, account = tmp_path / "library", tmp_path / "account"
    with LibraryClient(root):
        with pytest.raises(LibraryError, match="Stop library helpers"):
            with stage_records(root, account, "engine"):
                pytest.fail("attached helper accepted")
    with stage_records(root, account, "engine"):
        script = """
import sys
from pathlib import Path
from dinkster_store.library_lock import engine_lock, LibraryInUse
try:
    with engine_lock(Path(sys.argv[1]), 'competing engine'):
        raise SystemExit('migration did not exclude direct engine')
except LibraryInUse:
    raise SystemExit(42)
"""
        assert (
            subprocess.run([sys.executable, "-c", script, str(root)], check=False).returncode == 42
        )


def test_file_preferences_stage_from_original_snapshot_without_live_account_writes(
    tmp_path: Path,
) -> None:
    root, account = tmp_path / "library", tmp_path / "account"
    root.mkdir()
    account.mkdir()
    documents = {
        "settings.json": {"futureCategory": {"value": 7}},
        "pack-settings/vendor/example.json": {"enabled": False, "future": [1, None]},
        "project-folders.json": {
            "version": 1,
            "shared": ["images"],
            "projects": {},
            "excluded": {},
            "outputs": {},
            "future": {"kept": True},
        },
    }
    for name, value in documents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    grants = '[mounts.images]\npath = "/saved/images"\nmode = "read"\n'
    (root / "mounts.toml").write_text(grants)
    models = {
        "version": 1,
        "locations": [
            {"id": "second", "path": "/models/two", "mode": "read", "future": False},
            {"id": "first", "path": "/models/one", "mode": "readwrite"},
        ],
        "downloadLocation": "first",
        "future": {"kept": None},
    }
    (account / "model-settings.json").write_text(json.dumps(models))
    selection = {
        "asset": {"virtualPath": "models/exact", "digest": digest_bytes(b"model")},
        "future": {"selection": True},
    }
    (account / "model-file-selections.json").write_text(json.dumps([selection]))
    original = {
        path: path.read_bytes() for path in (*root.rglob("*.json"), *account.glob("*.json"))
    }
    # Refusal leaves the committed snapshot available for a correctly identified retry.
    with pytest.raises(LibraryError, match="explicit environment ID"):
        with stage_records(root, account, "engine"):
            pytest.fail("settings were assigned to the engine identity")
    for attempt in range(2):
        with stage_records(root, account, "engine", environment="environment") as (records, backup):
            assert records.dispatch("settings.get", {"environment": "environment"}) == {
                "settings": {
                    "environment": "environment",
                    "revision": 1,
                    "values": documents["settings.json"],
                }
            }
            assert records.dispatch("settings.get", {"pack": "vendor/example"}) == {
                "settings": {
                    "pack": "vendor/example",
                    "revision": 1,
                    "values": documents["pack-settings/vendor/example.json"],
                }
            }
            assert records.dispatch("folders.projects.get", {})["folders"] == {
                "revision": 1,
                "values": documents["project-folders.json"],
            }
            assert records.dispatch("folders.grants.get", {})["folders"] == {
                "revision": 1,
                "values": {"mounts": {"images": {"path": "/saved/images", "mode": "read"}}},
            }
            with closing(sqlite3.connect(records.root / "account/model-settings.sqlite")) as db:
                assert db.execute("PRAGMA user_version").fetchone() == (1,)
                revision, encoded = db.execute(
                    "SELECT revision,document FROM preferences"
                ).fetchone()
                assert revision == 1
                assert json.loads(encoded) == {
                    "locations": {
                        "second": {"path": "/models/two", "mode": "read", "future": False},
                        "first": {"path": "/models/one", "mode": "readwrite"},
                    },
                    "order": ["second", "first"],
                    "downloadLocation": "first",
                    "future": {"kept": None},
                    "files": {"models/exact": selection},
                }
            assert (backup / "library/mounts.toml").read_text() == grants
        assert not (root / "records.sqlite").exists()
        assert not (account / "model-settings.sqlite").exists()
        if attempt == 0:
            assert {path: path.read_bytes() for path in original} == original
            (root / "settings.json").write_text('{"changed": true}')
            (account / "model-settings.json").write_text('{"changed": true}')


@pytest.mark.parametrize("saved_layer", [False, True])
def test_source_staging_preserves_raw_receipts_subscriptions_and_independent_layers(
    tmp_path: Path, saved_layer: bool
) -> None:
    root, account = tmp_path / "library", tmp_path / "account"
    root.mkdir()
    digest = digest_bytes(b"source")
    identifier = "12" * 16
    ordinary = {
        "digest": digest,
        "sources": ["https://ordinary.invalid/model"],
        "license": "base",
        "note": "",
        "metadata": {"base": True},
        "future": {"ordinary": 7},
    }
    lead = {
        "digest": digest,
        "sources": ["https://regional.invalid/model"],
        "license": "layer",
        "note": "retained",
        "metadata": {"region": "EU"},
        "future": {"layer": True},
    }
    provenance = {
        "dinksterProvenance": 1,
        "records": [ordinary],
        "sourceRecords": {"resolver-index:" + identifier: [lead]} if saved_layer else {},
    }
    subscription = {
        "id": identifier,
        "source": "https://resolver.invalid/index",
        "sourceType": "url",
        "completeSnapshot": True,
        "checkedAt": 14.0,
        "refreshedAt": 12.0,
        "etag": "original",
        "error": "",
        "future": {"subscription": True},
        "index": {
            "dinksterResolver": 1,
            "name": "provider",
            "entries": [
                {
                    "digest": digest,
                    "name": "model",
                    "urls": ["https://fallback.invalid/model"],
                    "kind": "model/lora",
                    "license": "entry",
                    "size": 6,
                    "notes": "index note",
                }
            ],
        },
    }
    receipt = {
        "version": 1,
        "receiptId": "34" * 16,
        "digest": digest,
        "sizeBytes": 6,
        "sourceType": "manual",
        "sourceId": "original",
        "sourceRevision": "v1",
        "listedUrl": "https://source.invalid/model",
        "finalUrl": "https://mirror.invalid/model",
        "fetchedAt": 11.5,
        "future": {"receipt": [False, None]},
    }
    for name, document in (
        ("provenance.json", provenance),
        (
            "resolver-indexes.json",
            {"dinksterResolverSubscriptions": 1, "subscriptions": [subscription]},
        ),
        (
            "public-acquisition-receipts.json",
            {"publicAcquisitionReceipts": 1, "receipts": [receipt]},
        ),
    ):
        (root / name).write_text(json.dumps(document))
    original = {path: path.read_bytes() for path in root.glob("*.json")}
    for attempt in range(2):
        with stage_records(root, account, "engine") as (records, backup):
            assert records.dispatch("sources.receipts.get", {"receiptId": "34" * 16}) == {
                "receipt": receipt
            }
            state = records.dispatch("sources.resolvers.state", {"revisions": {}})
            snapshot = cast(
                "dict[str, object]", cast("list[dict[str, object]]", state["items"])[0]["snapshot"]
            )
            assert snapshot["subscription"] == subscription
            if saved_layer:
                assert snapshot["records"] == [lead]
            else:
                assert snapshot["records"] == [
                    {
                        "digest": digest,
                        "sources": ["https://fallback.invalid/model"],
                        "license": "entry",
                        "note": "index note",
                        "metadata": {
                            "name": "model",
                            "resolverIndex": "https://resolver.invalid/index",
                            "kind": "model/lora",
                            "size": 6,
                        },
                    }
                ]
            records.dispatch("sources.resolvers.remove", {"id": identifier, "revision": 1})
            assert records.dispatch("sources.provenance.get", {"digest": digest}) == {
                "record": ordinary
            }
            assert (backup / "library/provenance.json").read_bytes() == original[
                root / "provenance.json"
            ]
        if attempt == 0:
            assert {path: path.read_bytes() for path in original} == original
            for path in original:
                path.write_text("{}")
        assert not (root / "records.sqlite").exists()
