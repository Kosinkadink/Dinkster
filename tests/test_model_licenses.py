from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from dinkster_assets import MountDef, MountTable

from dinkster.model_licenses import LicenseSource, ModelLicenseError, ModelLicenseRules


def test_source_rules_do_not_inherit_permission_from_identical_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    rules = ModelLicenseRules()
    permitted = LicenseSource(
        "huggingface", "publisher/allowed", "a" * 40, "weights.safetensors", "mit"
    )
    restricted = LicenseSource(
        "huggingface", "publisher/restricted", "b" * 40, "weights.safetensors", "cc-by-nc-4.0"
    )
    assert rules.decision(permitted, "same-bytes", "alice")["permitted"] is True
    warning = rules.decision(restricted, "same-bytes", "alice")
    assert warning["category"] == "non-commercial"
    assert warning["permitted"] is False
    with pytest.raises(ModelLicenseError):
        rules.require(restricted, "same-bytes", "alice")
    rules.acknowledge("alice", [warning["token"]])
    rules.require(restricted, "same-bytes", "alice")
    with pytest.raises(ModelLicenseError):
        rules.require(restricted, "same-bytes", "bob")
    with pytest.raises(ModelLicenseError):
        rules.require(replace(restricted, revision="c" * 40), "same-bytes", "alice")
    rules.update({"commercial": "allow", "non-commercial": "refuse", "unknown": "warn"}, 0)
    with pytest.raises(ModelLicenseError):
        rules.require(restricted, "same-bytes", "alice")
    assert rules.decision(permitted, "same-bytes", "alice")["permitted"] is True
    assert (
        rules.classify(replace(permitted, reported_license="MIT OR custom-license"))[0] == "unknown"
    )


def test_local_model_review_survives_restart_but_not_file_or_policy_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    folder = tmp_path / "models"
    folder.mkdir()
    path = folder / "weights.safetensors"
    path.write_bytes(b"original model weights")
    table = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "indexes")
    table.add(MountDef("models", folder, kind="model/checkpoint"))
    ref = table.bind_name(path.name, "model/checkpoint")
    assert ref is not None
    rules = ModelLicenseRules()
    warning = rules.inspect(ref, "alice")
    assert warning["category"] == "unknown"
    assert warning["permitted"] is False
    rules.acknowledge("alice", [warning["token"]])
    assert ModelLicenseRules().inspect(ref, "alice")["permitted"] is True
    path.write_bytes(b"replacement model weights with a new revision")
    changed = table.bind_name(path.name, "model/checkpoint")
    assert changed is not None
    assert rules.inspect(changed, "alice")["permitted"] is False
    assert rules.inspect(changed, "alice")["token"] != warning["token"]
    rules.update({"commercial": "allow", "non-commercial": "warn", "unknown": "refuse"}, 0)
    refused = rules.inspect(changed, "alice")
    rules.acknowledge("alice", [refused["token"]])
    assert rules.inspect(changed, "alice")["permitted"] is False
    assert rules.inspect(changed, "alice")["action"] == "refuse"
