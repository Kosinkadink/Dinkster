"""Selective release rehearsals use disposable signers and no remote services."""

from __future__ import annotations

import copy
import io
import json
import os
import socket
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_registry import artifact_digest
from dinkster_supervisor.environment_channel_signatures import sign_channel, verify_channel
from dinkster_supervisor.security.signatures import canonical, sign_envelope

from scripts import selective_stable as stable


class Fixture:
    def __init__(self, root: Path):
        self.root = root
        self.key = Ed25519PrivateKey.generate()
        public = self.key.public_key().public_bytes_raw()
        self.keys = {"sha256:" + stable.sha256(public): public}
        self.objects = {}
        self.groups = {}
        self.bases = {}
        self.base_paths = {}
        for platform in sorted(stable.PLATFORMS):
            system, arch = platform.split("-", 1)
            variant = {"linux": "linux-cpu", "windows": "win-cpu", "macos": "mac-arm64"}[system]
            base = {
                "format": "dinkster.base/1",
                "variant": variant,
                "platform": {"os": system, "arch": arch},
                "python": "3.12.13",
                "interpreter": {
                    "executable": "python/python.exe"
                    if system == "windows"
                    else "python/bin/python3"
                },
                "wheels": [
                    {
                        "name": "fixture-base",
                        "version": "1.0",
                        "filename": "fixture_base-1.0-py3-none-any.whl",
                        "sha256": "2" * 64,
                        "size": 12,
                        "url": "https://files.pythonhosted.org/packages/fixture_base-1.0-py3-none-any.whl",
                        "index": "https://pypi.org/simple",
                    }
                ],
                "replaces": ["fixture-base"],
                "workerProtocol": 7,
                "nvidia": None,
                "archive": {"format": "tar+zstd"},
            }
            identity = "sha256:" + stable.sha256(canonical(base))
            base["id"] = identity
            part_bytes = b"fixture base archive"
            base["archive"]["parts"] = [
                {
                    "filename": "base.tar.zst.001",
                    "sha256": stable.sha256(part_bytes),
                    "size": len(part_bytes),
                }
            ]
            path = f"base/{variant}/{identity[7:]}/manifest.json"
            self.objects[path] = canonical(base)
            self.objects[path.rsplit("/", 1)[0] + "/base.tar.zst.001"] = part_bytes
            self.base_paths[variant] = path
            self.bases[variant] = {"id": identity, "locations": [{"type": "mirror", "path": path}]}
        self.groups["editor"] = self.editor("0.1.1", "a" * 40)
        self.groups["engine"] = self.engine("0.0.24", "b" * 40)
        self.groups["tools"] = self.tools("0.0.19", "b" * 40)
        self.groups["pack:fixture-pack"] = self.pack("0.1.0", "c" * 40)
        channel = {
            "format": "dinkster.channel/1",
            "channel": "stable",
            "engine": self.groups["engine"]["reference"],
            "frontend": self.groups["editor"]["reference"],
            "tools": self.groups["tools"]["reference"],
            "base": self.bases,
            "minimumDesktopVersion": "0.2.9",
        }
        self.channel = sign_channel(channel, "stable", self.key)
        (root / "channels").mkdir()
        (root / "OFFLINE-REHEARSAL").write_bytes(b"disposable Stable fixture\n")
        (root / "channels/stable.json").write_bytes(self.channel)
        self.nightly = sign_channel({**channel, "channel": "nightly"}, "nightly", self.key)
        (root / "channels/nightly.json").write_bytes(self.nightly)

    def group(self, name, version, commit):
        return {
            "format": "dinkster.stable-component/1",
            "name": name,
            "version": version,
            "commit": commit,
            "objects": {},
            "requires": {},
        }

    def add(self, group, name, data):
        path = f"objects/{stable.sha256(data)}/{name}"
        self.objects[path] = data
        group["objects"][path] = {"sha256": stable.sha256(data), "size": len(data)}
        return path

    def wheel(self, name, version):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(
                zipfile.ZipInfo(f"{name}-{version}.dist-info/METADATA"),
                f"Name: {name.replace('_', '-')}\nVersion: {version}\n",
            )
        return buffer.getvalue()

    def editor(self, version, commit):
        group = self.group("editor", version, commit)
        metadata = {
            "format": "dinkster.frontend/1",
            "repository": "Kosinkadink/Dinkster-Frontend",
            "commit": commit,
            "version": version,
            "engineApi": {"min": 2, "max": 3},
        }
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(
                zipfile.ZipInfo("dinkster_frontend/manifest.json"), canonical(metadata)
            )
            archive.writestr(
                zipfile.ZipInfo("dinkster_frontend/static/index.html"), f"editor {version}"
            )
            archive.writestr(
                zipfile.ZipInfo(f"dinkster_frontend-{version}.dist-info/METADATA"),
                f"Name: dinkster-frontend\nVersion: {version}\n",
            )
        filename = f"dinkster_frontend-{version}-py3-none-any.whl"
        path = self.add(group, filename, buffer.getvalue())
        group["wheel"] = path
        group["reference"] = {
            **group["objects"][path],
            "version": version,
            "url": f"https://files.pythonhosted.org/packages/{stable.sha256(buffer.getvalue())}/{filename}",
            "engineApi": metadata["engineApi"],
        }
        group["workflow"] = {}
        for platform in stable.PLATFORMS:
            filename = f"dinkster_workflow-{version}-py3-none-any.whl"
            group["workflow"][platform] = self.add(
                group, filename, self.wheel("dinkster_workflow", version)
            )
        return group

    def engine(self, version, commit, *, protocol=7, inference="d" * 40, editor=None):
        editor = editor or self.groups["editor"]
        compiler = next(iter(editor["workflow"].values()))
        compiler_row = {
            **editor["objects"][compiler],
            "name": "dinkster-workflow",
            "version": editor["version"],
            "filename": Path(compiler).name,
            "url": "https://files.pythonhosted.org/packages/" + Path(compiler).name,
            "index": "https://pypi.org/simple",
        }
        group = self.group("engine", version, commit)
        artifacts = []
        for filename in [
            "constraints.txt",
            *(
                f"{name}-{version}-py3-none-any.whl"
                for name in ("dinkster", "dinkster_api", "dinkster_engine")
            ),
            "dinkster_supervisor-0.0.19-py3-none-any.whl",
        ]:
            data = f"immutable {filename}".encode()
            artifacts.append({"name": filename, "sha256": stable.sha256(data), "size": len(data)})
            self.objects[filename] = data
        manifest = {
            "format": "dinkster.engine/1",
            "repository": "Kosinkadink/Dinkster",
            "version": version,
            "commit": commit,
            "workerProtocol": protocol,
            "schemaApi": 3,
            "inferenceCommit": inference,
            "artifacts": artifacts,
            "frontend": editor["reference"],
            "dependencies": {
                variant: {
                    "base": row["id"],
                    "wheels": [
                        *json.loads(self.objects[self.base_paths[variant]])["wheels"],
                        compiler_row,
                    ],
                }
                for variant, row in self.bases.items()
            },
        }
        raw = canonical(manifest)
        digest = stable.sha256(raw)
        prefix = f"engine/2026-12-25-{version}-{digest[:8]}"
        path = prefix + "/release-manifest.json"
        self.objects[path] = raw
        group["objects"][path] = {"sha256": digest, "size": len(raw)}
        for row in artifacts:
            path = f"{prefix}/{row['name']}"
            self.objects[path] = self.objects.pop(row["name"])
            group["objects"][path] = {k: row[k] for k in ("sha256", "size")}
        group["manifest"] = prefix + "/release-manifest.json"
        group["reference"] = {
            "version": version,
            "release": "sha256:" + digest,
            "locations": [{"type": "mirror", "path": group["manifest"]}],
        }
        group["bases"] = self.base_paths.copy()
        for path in self.base_paths.values():
            data = self.objects[path]
            group["objects"][path] = {"sha256": stable.sha256(data), "size": len(data)}
            part = path.rsplit("/", 1)[0] + "/base.tar.zst.001"
            group["objects"][part] = {
                "sha256": stable.sha256(self.objects[part]),
                "size": len(self.objects[part]),
            }
        return group

    def tools(self, version, commit):
        group = self.group("tools", version, commit)
        rows = []
        for platform in sorted(stable.PLATFORMS):
            data = f"native fixture {version} {platform}".encode()
            rows.append(
                {
                    "name": f"dinkster-tools-{platform}.zip",
                    "sha256": stable.sha256(data),
                    "size": len(data),
                }
            )
            self.objects[rows[-1]["name"]] = data
        manifest = {
            "format": "dinkster.tools/1",
            "repository": "Kosinkadink/Dinkster",
            "commit": commit,
            "version": version,
            "builtAt": "2026-12-25T09:00:00Z",
            "label": f"2026-12-25-{version}",
            "artifacts": rows,
        }
        raw = canonical(manifest)
        digest = stable.sha256(raw)
        label = f"2026-12-25-{version}-{digest[:8]}"
        prefix = f"tools/{label}"
        path = prefix + "/tools-manifest.json"
        self.objects[path] = raw
        group["objects"][path] = {"sha256": digest, "size": len(raw)}
        for row in rows:
            self.objects[f"{prefix}/{row['name']}"] = self.objects.pop(row["name"])
            group["objects"][f"{prefix}/{row['name']}"] = {k: row[k] for k in ("sha256", "size")}
        group["manifest"] = path
        group["reference"] = {
            "label": label,
            "sha256": digest,
            "manifest": "https://releases.dinkster.org/" + path,
            "release": "https://releases.dinkster.org/" + prefix,
        }
        return group

    def pack(self, version, commit):
        group = self.group("pack:fixture-pack", version, commit)
        path = self.add(
            group, f"fixture_pack-{version}-py3-none-any.whl", self.wheel("fixture_pack", version)
        )
        helper = self.add(
            group, "fixture_helper-1.0-py3-none-any.whl", self.wheel("fixture_helper", "1.0")
        )
        unrelated = self.add(group, "unrelated-1.0-py3-none-any.whl", b"user source pin")
        group.update(
            archive=path,
            helpers=["fixture-helper"],
            engineVersions=">=0.0.24,<0.1",
            schemaApi={"min": 2, "max": 3},
            locks={
                variant: {
                    "fixture-pack": {**group["objects"][path], "path": path, "version": version},
                    "fixture-helper": {
                        **group["objects"][helper],
                        "path": helper,
                        "version": "1.0",
                    },
                    "unrelated": {
                        **group["objects"][unrelated],
                        "path": unrelated,
                        "version": "1.0",
                        "source": "custom",
                    },
                }
                for variant in self.bases
            },
        )
        active = {
            "state": "active",
            "packName": "fixture-pack",
            "version": version,
            "artifact": {"digest": artifact_digest(self.objects[path])},
        }
        catalog = {
            "schemaVersion": 2,
            "items": [
                {
                    "name": "fixture-pack",
                    "latestVersion": version,
                    "publisher": "dinkster",
                    "library": False,
                    "url": "packs/fixture-pack/index.json",
                }
            ],
        }
        wheel = {
            **group["objects"][path],
            "filename": Path(path).name,
            "url": f"wheels/{stable.sha256(self.objects[path])}/{Path(path).name}",
            "digest": active["artifact"]["digest"],
            "tags": ["py3-none-any"],
        }
        release = {
            "name": "fixture-pack",
            "version": version,
            "publisher": "dinkster",
            "library": False,
            "engine": group["engineVersions"],
            "requires": ["fixture-helper==1.0"],
            "wheels": [wheel],
            "installLocks": {},
        }
        activation = {
            "registry": "https://registry.dinkster.org",
            "activePath": f"/v1/packs/fixture-pack/versions/{version}",
            "locks": {},
        }
        for variant, base in self.bases.items():
            lock = {
                "format": "dinkster.pack-lock/2",
                "pack": "fixture-pack",
                "variant": variant,
                "requiresPython": ">=3.12,<3.13",
                "requirements": ["fixture-helper==1.0"],
                "indexes": [],
                "engine": group["engineVersions"],
                "packages": [
                    {
                        "name": "fixture-helper",
                        "version": "1.0",
                        "wheels": [
                            {
                                **group["objects"][helper],
                                "filename": Path(helper).name,
                                "url": "https://registry.dinkster.org/static/" + helper,
                            }
                        ],
                    }
                ],
            }
            raw = canonical(lock)
            digest = artifact_digest(raw)
            url = "locks/" + digest.replace(":", "/") + ".json"
            activation["locks"]["/static/" + url] = self.add(group, "lock.json", raw)
            release["installLocks"][variant] = {
                "baseId": base["id"],
                "artifactDigest": active["artifact"]["digest"],
                "digest": digest,
                "size": len(raw),
                "url": url,
            }
        activation["active"] = self.add(group, "active.json", canonical(active))
        activation["catalog"] = self.add(group, "catalog.json", canonical(catalog))
        activation["releases"] = self.add(
            group,
            "releases.json",
            canonical({"schemaVersion": 2, "name": "fixture-pack", "items": [release]}),
        )
        group["activation"] = activation
        return group

    def editor_changes(self, editor):
        return {
            "editor": editor,
            "engine": self.engine("0.0.25", "e" * 40, editor=editor),
            "tools": self.tools("0.0.20", "e" * 40),
        }

    def request(self, changes):
        groups = {**self.groups, **changes}
        baseline = sign_envelope(
            {
                "format": "dinkster.stable-set/1",
                "channelSha256": stable.sha256(self.channel),
                "groups": self.groups,
            },
            self.key,
        )
        compatibility = {
            "format": "dinkster.stable-compatibility/1",
            "groups": {name: stable.sha256(canonical(group)) for name, group in groups.items()},
            "minimumDesktopVersion": "0.2.9",
            "checks": {platform: sorted(stable.CHECKS) for platform in stable.PLATFORMS},
        }
        selection = {
            "format": "dinkster.stable-selection/1",
            "predecessor": stable.sha256(self.channel),
            "baselineSha256": stable.sha256(baseline),
            "changes": {
                name: json.loads(sign_envelope(group, self.key)) for name, group in changes.items()
            },
            "minimumDesktopVersion": "0.2.9",
            "compatibility": json.loads(sign_envelope(compatibility, self.key)),
        }
        return baseline, selection

    def apply(self, changes):
        baseline, selection = self.request(changes)
        result = stable.rehearse(
            self.root,
            baseline,
            selection,
            self.objects,
            key=self.key,
            keys=self.keys,
            approval_sha256=stable.sha256(canonical(selection)),
        )
        self.groups = result["groups"]
        self.channel = (self.root / "channels/stable.json").read_bytes()
        assert (self.root / "channels/nightly.json").read_bytes() == self.nightly
        return result


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("offline rehearsal attempted network access")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    return Fixture(tmp_path)


def test_editor_companions_then_pack_and_independent_pair_refusals(fixture):
    original = copy.deepcopy(fixture.groups)
    editor = fixture.editor("0.1.2", "e" * 40)
    first = fixture.apply(fixture.editor_changes(editor))
    assert first["groups"]["pack:fixture-pack"] == original["pack:fixture-pack"]
    assert first["channel"]["frontend"] == editor["reference"]
    channel_after_editor = fixture.channel
    pack = fixture.pack("0.1.1", "f" * 40)
    second = fixture.apply({"pack:fixture-pack": pack})
    assert not second["channelChanged"] and fixture.channel == channel_after_editor
    assert second["groups"]["editor"] == editor
    for variant in fixture.bases:
        assert (
            pack["locks"][variant]["unrelated"]
            == original["pack:fixture-pack"]["locks"][variant]["unrelated"]
        )
    tools = fixture.tools("0.0.21", "1" * 40)
    engine = fixture.engine("0.0.26", "2" * 40)
    for changes in ({"tools": tools}, {"engine": engine}):
        baseline, selection = fixture.request(changes)
        with pytest.raises(ValueError, match="same commit"):
            stable.rehearse(
                fixture.root,
                baseline,
                selection,
                fixture.objects,
                key=fixture.key,
                keys=fixture.keys,
                approval_sha256=stable.sha256(canonical(selection)),
            )
        assert fixture.channel == channel_after_editor
    verified = cast("dict[str, Any]", verify_channel(fixture.channel, "stable", keys=fixture.keys))
    assert verified["engine"]["version"] == "0.0.25"
    assert verified["frontend"]["version"] == "0.1.2"
    assert len(list((fixture.root / "selections").glob("*.json"))) == 2


def test_signed_compatibility_promotes_editor_then_pack_tools_and_engine_independently(fixture):
    editor = fixture.editor("0.1.2", "e" * 40)
    path = next(iter(editor["workflow"].values()))
    editor["compiler"] = {
        **editor["objects"][path],
        "version": editor["version"],
        "url": "https://files.pythonhosted.org/packages/" + Path(path).name,
    }
    initial_engine = fixture.groups["engine"]
    initial_tools = fixture.groups["tools"]
    changes = [
        {"editor": editor},
        {"pack:fixture-pack": fixture.pack("0.1.1", "f" * 40)},
        {"tools": fixture.tools("0.0.20", "1" * 40)},
        {"engine": fixture.engine("0.0.25", "2" * 40, editor=editor)},
    ]
    for change in changes:
        baseline, selection = fixture.request(change)
        groups = {**fixture.groups, **change}
        receipt = selection["compatibility"]["signed"]
        receipt["componentCompatibility"] = {
            "engineRelease": groups["engine"]["reference"]["release"],
            "engineVersions": ">=0.0.24,<0.1",
            "toolsVersions": ">=0.0.19,<0.1",
            "bases": {variant: row["id"] for variant, row in fixture.bases.items()},
            "frontend": editor["reference"]["sha256"],
            "compiler": editor["compiler"]["sha256"],
            "tools": groups["tools"]["reference"]["sha256"],
        }
        selection["compatibility"] = json.loads(sign_envelope(receipt, fixture.key))
        previous = fixture.channel
        result = stable.rehearse(
            fixture.root,
            baseline,
            selection,
            fixture.objects,
            key=fixture.key,
            keys=fixture.keys,
            approval_sha256=stable.sha256(canonical(selection)),
        )
        fixture.groups = result["groups"]
        fixture.channel = (fixture.root / "channels/stable.json").read_bytes()
        if "engine" not in change:
            assert fixture.groups["engine"] == initial_engine
        if "editor" in change:
            assert fixture.groups["tools"] == initial_tools
        if "pack:fixture-pack" in change:
            assert fixture.channel == previous
        assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly
    assert fixture.groups["engine"]["commit"] == "2" * 40
    assert fixture.groups["tools"]["commit"] == "1" * 40
    assert fixture.groups["editor"] == editor


@pytest.mark.parametrize(
    "fault",
    [
        "stale",
        "approval",
        "unknown-key",
        "api",
        "companion",
        "platform",
        "compiler",
        "corrupt",
        "extra",
        "pack-lock",
        "pack-api",
        "rc",
        "compiler-platform",
        "receipt-platform",
        "protocol",
        "inference",
        "helper",
    ],
)
def test_incompatible_or_changed_selection_never_moves_stable(fixture, fault):
    editor = fixture.editor("0.1.2", "e" * 40)
    changes = fixture.editor_changes(editor)
    if fault == "api":
        editor["reference"]["engineApi"] = {"min": 4, "max": 5}
    elif fault == "companion":
        editor["requires"] = {"engine": "a" * 64}
    elif fault == "platform":
        del editor["workflow"]["macos-arm64"]
    elif fault == "compiler":
        editor["workflow"]["windows-x86_64"] = next(iter(editor["objects"]))
    elif fault == "compiler-platform":
        editor["workflow"]["windows-x86_64"] = fixture.add(
            editor, "dinkster_workflow-0.1.2-cp312-cp312-win_amd64.whl", b"wrong tag"
        )
    elif fault == "protocol":
        changes = {"engine": fixture.engine("0.0.25", "2" * 40, protocol=8)}
    elif fault == "inference":
        changes = {
            "engine": fixture.engine("0.0.25", "2" * 40, inference="3" * 40),
            "tools": fixture.tools("0.0.20", "2" * 40),
        }
    elif fault == "helper":
        pack = fixture.pack("0.1.1", "f" * 40)
        del pack["locks"]["linux-cpu"]["fixture-helper"]
        changes = {"pack:fixture-pack": pack}
    elif fault.startswith("pack-"):
        pack = fixture.pack("0.1.1", "f" * 40)
        changes = {"pack:fixture-pack": pack}
        if fault == "pack-lock":
            pack["locks"]["linux-cpu"]["unrelated"]["source"] = "different"
        else:
            pack["schemaApi"] = {"min": 4, "max": 5}
    elif fault == "rc":
        editor["version"] = "0.1.2rc1"
    baseline, selection = fixture.request(changes)
    approval = stable.sha256(canonical(selection))
    if fault == "stale":
        selection["predecessor"] = "0" * 64
        approval = stable.sha256(canonical(selection))
    elif fault == "approval":
        selection["minimumDesktopVersion"] = "0.2.10"
    elif fault == "unknown-key":
        selection["changes"]["editor"] = json.loads(
            sign_envelope(editor, Ed25519PrivateKey.generate())
        )
        approval = stable.sha256(canonical(selection))
    elif fault == "corrupt":
        fixture.objects[editor["wheel"]] += b"corruption"
    elif fault == "extra":
        selection["nightly"] = "advance"
        approval = stable.sha256(canonical(selection))
    elif fault == "receipt-platform":
        receipt = selection["compatibility"]["signed"]
        del receipt["checks"]["macos-arm64"]
        selection["compatibility"] = json.loads(sign_envelope(receipt, fixture.key))
        approval = stable.sha256(canonical(selection))
    expected = {
        "stale": "stale",
        "approval": "approval digest",
        "unknown-key": "signature",
        "api": "supports engine schema API",
        "companion": "companion",
        "platform": "three platform compiler",
        "compiler": "editor and compiler versions",
        "compiler-platform": "compiler wheel platform",
        "corrupt": "object bytes differ",
        "extra": "selection fields",
        "pack-lock": "unrelated lock rows",
        "pack-api": "pack engine/API",
        "rc": "prerelease",
        "helper": "helper closure",
        "protocol": "worker protocols",
        "inference": "inference pin",
        "receipt-platform": "compatibility receipt",
    }[fault]
    with pytest.raises(ValueError, match=expected):
        stable.rehearse(
            fixture.root,
            baseline,
            selection,
            fixture.objects,
            key=fixture.key,
            keys=fixture.keys,
            approval_sha256=approval,
        )
    assert (fixture.root / "channels/stable.json").read_bytes() == fixture.channel
    assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly
    assert not (fixture.root / "selections").exists()


@pytest.mark.parametrize("fault", ["lock-bytes", "wheel-metadata"])
def test_compiler_requires_exact_install_lock_and_valid_distribution_bytes(fixture, fault):
    editor = fixture.editor("0.1.2", "e" * 40)
    other = copy.deepcopy(editor)
    alternate = fixture.add(
        other, "dinkster_workflow-0.1.2-py3-none-any.whl", fixture.wheel("different", "0.1.2")
    )
    other["workflow"] = {platform: alternate for platform in stable.PLATFORMS}
    changes = fixture.editor_changes(other)
    changes["editor"] = editor if fault == "lock-bytes" else other
    baseline, selection = fixture.request(changes)
    expected = (
        "compiler lock differs" if fault == "lock-bytes" else "invalid wheel dependency metadata"
    )
    with pytest.raises(ValueError, match=expected):
        stable.rehearse(
            fixture.root,
            baseline,
            selection,
            fixture.objects,
            key=fixture.key,
            keys=fixture.keys,
            approval_sha256=stable.sha256(canonical(selection)),
        )
    assert (fixture.root / "channels/stable.json").read_bytes() == fixture.channel
    assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly
    assert not (fixture.root / "selections").exists()


def test_only_identical_replay_is_accepted(fixture):
    editor = fixture.editor("0.1.2", "e" * 40)
    baseline, selection = fixture.request(fixture.editor_changes(editor))
    kwargs: dict[str, Any] = dict(
        key=fixture.key, keys=fixture.keys, approval_sha256=stable.sha256(canonical(selection))
    )
    first = stable.rehearse(fixture.root, baseline, selection, fixture.objects, **kwargs)
    assert stable.rehearse(fixture.root, baseline, selection, fixture.objects, **kwargs) == first
    changed = copy.deepcopy(selection)
    changed["minimumDesktopVersion"] = "0.2.10"
    with pytest.raises(ValueError, match="stale"):
        stable.rehearse(
            fixture.root,
            baseline,
            changed,
            fixture.objects,
            key=fixture.key,
            keys=fixture.keys,
            approval_sha256=stable.sha256(canonical(changed)),
        )


@pytest.mark.parametrize("fault", ["collision", "readback", "pointer-race", "record-pointer-race"])
def test_storage_failure_leaves_prior_channel_and_nightly(fixture, monkeypatch, fault):
    editor = fixture.editor("0.1.2", "e" * 40)
    baseline, selection = fixture.request(fixture.editor_changes(editor))
    target = fixture.root / editor["wheel"]
    if fault == "collision":
        target.parent.mkdir(parents=True)
        target.write_bytes(b"different immutable bytes")
    write = stable.atomic_write

    def injected(path, data, **kwargs):
        write(path, data, **kwargs)
        if path == target and fault == "readback":
            write(path, b"corrupted readback")
        if path == target and fault == "pointer-race":
            write(fixture.root / "channels/stable.json", b"another writer")
        if path.parent.name == "selections" and fault == "record-pointer-race":
            write(fixture.root / "channels/stable.json", b"another writer")

    monkeypatch.setattr(stable, "atomic_write", injected)
    with pytest.raises(ValueError, match="conflicting|readback|predecessor"):
        stable.rehearse(
            fixture.root,
            baseline,
            selection,
            fixture.objects,
            key=fixture.key,
            keys=fixture.keys,
            approval_sha256=stable.sha256(canonical(selection)),
        )
    expected = b"another writer" if "pointer-race" in fault else fixture.channel
    assert (fixture.root / "channels/stable.json").read_bytes() == expected
    assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly


@pytest.mark.parametrize("after_pointer", [False, True])
def test_interrupted_replacement_recovers_only_identical_selection(
    fixture, monkeypatch, after_pointer
):
    editor = fixture.editor("0.1.2", "e" * 40)
    baseline, selection = fixture.request(fixture.editor_changes(editor))
    write = stable.atomic_write
    pointer = fixture.root / "channels/stable.json"

    def interrupt(path, data, **kwargs):
        if path == pointer and not after_pointer:
            raise OSError("interrupted before pointer")
        write(path, data, **kwargs)
        if path == pointer:
            raise OSError("interrupted after pointer")

    with monkeypatch.context() as patch:
        patch.setattr(stable, "atomic_write", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            stable.rehearse(
                fixture.root,
                baseline,
                selection,
                fixture.objects,
                key=fixture.key,
                keys=fixture.keys,
                approval_sha256=stable.sha256(canonical(selection)),
            )
    assert (pointer.read_bytes() != fixture.channel) == after_pointer
    result = stable.rehearse(
        fixture.root,
        baseline,
        selection,
        fixture.objects,
        key=fixture.key,
        keys=fixture.keys,
        approval_sha256=stable.sha256(canonical(selection)),
    )
    assert result["channel"]["frontend"] == editor["reference"]
    (record_path,) = (fixture.root / "selections").glob("*.json")
    record = json.loads(record_path.read_bytes())["signed"]
    assert canonical(record["predecessor"]) == fixture.channel
    assert canonical(record["baselineProof"]) == baseline
    assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly


def test_other_process_cannot_rehearse_while_writer_lock_is_held(fixture):
    baseline, selection = fixture.request({"editor": fixture.editor("0.1.2", "e" * 40)})
    code = """
import json, socket, sys
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from scripts.selective_stable import rehearse, sha256, canonical
def no_network(*args, **kwargs):
    raise AssertionError('network forbidden')
socket.socket = socket.getaddrinfo = no_network
request = json.loads(sys.stdin.read())
selection = request['selection']
try:
    rehearse(Path(sys.argv[1]), b'', selection, {}, key=Ed25519PrivateKey.generate(),
             keys={}, approval_sha256=sha256(canonical(selection)))
except TimeoutError:
    print('writer excluded before planning or object writes')
else:
    raise AssertionError('writer lock was bypassed')
"""
    with stable.lock_file(fixture.root / "stable.lock", timeout=0):
        result = subprocess.run(
            [sys.executable, "-c", code, str(fixture.root)],
            input=canonical({"selection": selection}),
            capture_output=True,
            timeout=30,
        )
    assert result.returncode == 0, result.stderr.decode()
    assert (
        result.stdout == b"writer excluded before planning or object writes" + os.linesep.encode()
    )
    assert (fixture.root / "channels/stable.json").read_bytes() == fixture.channel
    assert not (fixture.root / "selections").exists()


@pytest.mark.parametrize("fault", ["live-keys", "symlink", "unmarked"])
def test_rehearsal_cannot_target_live_trust_or_ordinary_storage(fixture, fault):
    baseline, selection = fixture.request({"editor": fixture.editor("0.1.2", "e" * 40)})
    keys = fixture.keys
    if fault == "live-keys":
        keys = {**keys, **stable.CHANNEL_KEYS}
    elif fault == "unmarked":
        (fixture.root / "OFFLINE-REHEARSAL").write_bytes(b"ordinary storage")
    else:
        (fixture.root / "outside-link").symlink_to(fixture.root.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="disposable|symbolic"):
        stable.rehearse(
            fixture.root,
            baseline,
            selection,
            fixture.objects,
            key=fixture.key,
            keys=keys,
            approval_sha256=stable.sha256(canonical(selection)),
        )
    assert (fixture.root / "channels/stable.json").read_bytes() == fixture.channel
    assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly


def test_cli_plans_exact_offline_inputs_without_mutating_channel(fixture):
    changes = fixture.editor_changes(fixture.editor("0.1.2", "e" * 40))
    baseline, selection = fixture.request(changes)
    root = fixture.root
    for name, data in {
        "baseline.json": baseline,
        "selection.json": canonical(selection),
        "keys.json": canonical({name: value.hex() for name, value in fixture.keys.items()}),
    }.items():
        (root / name).write_bytes(data)
    for path, data in fixture.objects.items():
        target = root / "inputs" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    code = """
import runpy, socket
def no_network(*args, **kwargs):
    raise AssertionError('network forbidden')
class OfflineSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        no_network()
socket.socket = OfflineSocket
socket.getaddrinfo = no_network
runpy.run_module('scripts.selective_stable', run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "--predecessor",
            str(root / "channels/stable.json"),
            "--baseline-proof",
            str(root / "baseline.json"),
            "--selection",
            str(root / "selection.json"),
            "--fixture-keys",
            str(root / "keys.json"),
            "--objects",
            str(root / "inputs"),
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode()
    proposal = json.loads(result.stdout)
    assert proposal["selectionSha256"] == stable.sha256(canonical(selection))
    assert proposal["channel"]["frontend"]["version"] == "0.1.2"
    assert proposal["groups"]["engine"] == changes["engine"]
    assert (root / "channels/stable.json").read_bytes() == fixture.channel
    assert (root / "channels/nightly.json").read_bytes() == fixture.nightly


def test_editor_without_production_compiler_lock_companion_is_refused(fixture):
    from dinkster_supervisor.environment_artifacts import engine_constraints
    from dinkster_supervisor.environment_frontend import frontend_requirements

    editor = fixture.editor("0.1.2", "e" * 40)
    manifest = json.loads(fixture.objects[fixture.groups["engine"]["manifest"]])
    with pytest.raises(ValueError, match="engine compiler lock companion"):
        frontend_requirements(
            engine_constraints(manifest, "linux-cpu"), manifest, {"frontend": editor["reference"]}
        )
    baseline, selection = fixture.request({"editor": editor})
    with pytest.raises(ValueError, match="engine compiler lock companion"):
        stable.rehearse(
            fixture.root,
            baseline,
            selection,
            fixture.objects,
            key=fixture.key,
            keys=fixture.keys,
            approval_sha256=stable.sha256(canonical(selection)),
        )
    assert (fixture.root / "channels/stable.json").read_bytes() == fixture.channel
    assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly


@pytest.mark.parametrize(
    "fault, expected",
    [
        ("missing-proof", "activation snapshots"),
        ("registry", "Registry identity"),
        ("candidate", "active Registry version"),
        ("listing", "active Registry version"),
        ("active-version", "active Registry version"),
        ("active-digest", "active Registry version"),
        ("publisher", "Registry selection disagree"),
        ("wheel-hash", "Registry selection disagree"),
        ("wheel-size", "Registry selection disagree"),
        ("wheel-digest", "Registry selection disagree"),
        ("engine", "engine 0.0.24 is incompatible"),
        ("base", "lock binding differs"),
        ("missing-lock", "lock snapshot missing"),
        ("lock-digest", "lock binding differs"),
        ("lock-noncanonical", "lock binding differs"),
        ("helper-hash", "helper wheel differs"),
        ("helper-range", "helper requirement differs"),
        ("helper-omitted", "helper closure differs"),
        ("lock-engine", "requires dinkster-api"),
    ],
)
def test_pack_activation_requires_agreeing_production_api_and_static_bytes(
    fixture, fault, expected
):
    from dinkster_registry import InstallError

    pack = fixture.pack("0.1.1", "f" * 40)
    proof = pack["activation"]
    active = json.loads(fixture.objects[proof["active"]])
    releases = json.loads(fixture.objects[proof["releases"]])
    release = releases["items"][0]
    if fault == "registry":
        proof["registry"] = "https://different.invalid"
    elif fault == "candidate":
        active["state"] = "candidate"
    elif fault == "listing":
        active = {"items": [active]}
    elif fault == "active-version":
        active["version"] = "0.1.0"
    elif fault == "active-digest":
        active["artifact"]["digest"] = "blake3:" + "0" * 64
    elif fault == "publisher":
        release["publisher"] = "different"
    elif fault == "wheel-hash":
        release["wheels"][0]["sha256"] = "0" * 64
        release["wheels"][0]["url"] = "wheels/" + "0" * 64 + "/" + Path(pack["archive"]).name
    elif fault == "wheel-size":
        release["wheels"][0]["size"] += 1
    elif fault == "wheel-digest":
        release["wheels"][0]["digest"] = "blake3:" + "0" * 64
    elif fault == "engine":
        release["engine"] = ">=9"
    else:
        binding = release["installLocks"]["win-cpu"]
        path = "/static/" + binding["url"]
        lock = json.loads(fixture.objects[proof["locks"][path]])
        if fault == "base":
            binding["baseId"] = "sha256:" + "0" * 64
        elif fault == "lock-digest":
            binding["digest"] = "blake3:" + "0" * 64
        elif fault == "missing-lock":
            del proof["locks"][path]
        elif fault in {
            "lock-noncanonical",
            "helper-hash",
            "helper-range",
            "helper-omitted",
            "lock-engine",
        }:
            if fault == "helper-hash":
                lock["packages"][0]["wheels"][0]["sha256"] = "0" * 64
            elif fault == "helper-range":
                lock["requirements"] = ["fixture-helper>=2"]
            elif fault == "helper-omitted":
                lock["packages"] = []
            elif fault == "lock-engine":
                lock["engine"] = ">=9"
            raw = canonical(lock) + (b"\n" if fault == "lock-noncanonical" else b"")
            digest = artifact_digest(raw)
            url = "locks/" + digest.replace(":", "/") + ".json"
            binding.update(digest=digest, size=len(raw), url=url)
            del proof["locks"][path]
            proof["locks"]["/static/" + url] = fixture.add(pack, "lock.json", raw)
    proof["active"] = fixture.add(pack, "active.json", canonical(active))
    proof["releases"] = fixture.add(pack, "releases.json", canonical(releases))
    if fault == "missing-proof":
        del pack["activation"]
    baseline, selection = fixture.request({"pack:fixture-pack": pack})
    with pytest.raises((ValueError, InstallError), match=expected):
        stable.rehearse(
            fixture.root,
            baseline,
            selection,
            fixture.objects,
            key=fixture.key,
            keys=fixture.keys,
            approval_sha256=stable.sha256(canonical(selection)),
        )
    assert (fixture.root / "channels/stable.json").read_bytes() == fixture.channel
    assert (fixture.root / "channels/nightly.json").read_bytes() == fixture.nightly
