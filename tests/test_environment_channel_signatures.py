"""Release channel authentication does not depend on its mirror or mutable selections."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_supervisor.environment_channel_signatures import sign_channel, verify_channel
from dinkster_supervisor.environment_state import EnvironmentError
from dinkster_supervisor.security.signatures import verify_envelope

from scripts.desktop_offers import desktop_offers
from tests.fixtures.environments.build import KEY, KEYS


def _payload() -> dict[str, object]:
    return {
        "format": "dinkster.channel/1",
        "channel": "nightly",
        "engine": {"version": "0.0.8.dev17", "release": "sha256:" + "3" * 64},
        "minimumDesktopVersion": "0.2.5",
        "extensions": {"\U00010000": "\u00e9\n", "\ue000": 9_007_199_254_740_991},
    }


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _signed(payload: dict[str, object], key: Ed25519PrivateKey) -> tuple[bytes, dict[str, bytes]]:
    public = key.public_key().public_bytes_raw()
    key_id = "sha256:" + hashlib.sha256(public).hexdigest()
    envelope = {
        "signed": payload,
        "signatures": [
            {
                "keyId": key_id,
                "signature": base64.b64encode(key.sign(_canonical(payload))).decode("ascii"),
            }
        ],
    }
    return _canonical(envelope), {key_id: public}


def test_channel_signatures_cover_received_fields_and_do_not_mutate_selection():
    key = Ed25519PrivateKey.generate()
    payload = _payload()
    independent, keys = _signed(payload, key)
    assert sign_channel(payload, "nightly", key) == independent
    verified = verify_channel(independent, "nightly", keys=keys)
    assert verified == payload
    overlay = {**verified, "frontend": {"version": "0.2.7"}}
    assert verify_channel(independent, "nightly", keys=keys) == payload
    assert overlay != payload
    assert payload == _payload()
    # No built-in test key or feed-provided key authorizes the same bytes.
    with pytest.raises(EnvironmentError):
        verify_channel(independent, "nightly")


@pytest.mark.parametrize(
    "attack",
    [
        "wrong-channel",
        "tampered-engine",
        "unknown-key",
        "unsigned",
        "duplicate-field",
        "pretty-json",
    ],
)
def test_channel_authentication_refuses_substitution_and_ambiguous_metadata(attack: str):
    key = Ed25519PrivateKey.generate()
    payload = _payload()
    data, keys = _signed(payload, key)
    channel = "nightly"
    if attack == "wrong-channel":
        channel = "stable"
    elif attack == "tampered-engine":
        data = data.replace(b"0.0.8.dev17", b"0.0.8.dev18")
    elif attack == "unknown-key":
        data, _ = _signed(payload, Ed25519PrivateKey.generate())
    elif attack == "unsigned":
        data = _canonical(payload)
    elif attack == "duplicate-field":
        data = data.replace(b'"channel":"nightly"', b'"channel":"stable","channel":"nightly"')
    elif attack == "pretty-json":
        data = json.dumps(json.loads(data), indent=2).encode("ascii")
    with pytest.raises(EnvironmentError):
        verify_channel(data, channel, keys=keys)


@pytest.mark.parametrize("number", [1.5, 9_007_199_254_740_992])
def test_channel_signer_refuses_numbers_that_readers_cannot_canonicalize_identically(
    number: object,
):
    payload = {**_payload(), "extension": number}
    with pytest.raises(EnvironmentError):
        sign_channel(payload, "nightly", Ed25519PrivateKey.generate())


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize(("channel", "version"), [("stable", "1.2.3"), ("rc", "1.2.3-rc.2")])
def test_desktop_offers_bind_the_approved_native_set(tmp_path: Path, channel: str, version: str):
    subject = "CN=Example, O=Example Inc"
    frontend: dict[str, object] = {
        "version": "0.2.1",
        "sha256": "f" * 64,
        "engineApi": {"min": 1, "max": 3},
    }
    tools: dict[str, object] = {"manifest": {"sha256": "a" * 64, "size": 762}, "commit": "c" * 40}
    approved: dict[str, str] = {}
    for folder, suffix, fields in [
        (
            "release",
            "-Setup.exe",
            {"publisher": subject},
        ),
        (
            "linux-release",
            "-linux-x86_64.AppImage",
            {
                "platform": {"os": "linux", "arch": "x64"},
            },
        ),
        (
            "macos-release",
            "-macos-arm64.zip",
            {
                "platform": {"os": "macos", "arch": "arm64"},
                "signed": True,
                "notarized": True,
                "team": "ABC1234567",
                "signer": "Developer ID Application: Example (ABC1234567)",
                "apple": {"status": "Accepted"},
            },
        ),
    ]:
        directory = tmp_path / folder
        directory.mkdir()
        name = f"Dinkster-{version}{suffix}"
        data = name.encode()
        approved[name] = hashlib.sha256(data).hexdigest()
        (directory / name).write_bytes(data)
        (directory / f"desktop-{folder}.json").write_text(
            json.dumps(
                {
                    **fields,
                    "frontend": frontend,
                    "tools": tools,
                    "repository": "Kosinkadink/Dinkster-Desktop",
                    "commit": "b" * 40,
                    "version": version,
                    "archive": name,
                    "sha256": approved[name],
                    "size": len(data),
                }
            )
        )

    previous = {channel: 16, "rc" if channel == "stable" else "stable": 25}
    maximum = "1.2.3" if channel == "rc" else None

    def produce(requested: str, release: int = 17):
        return desktop_offers(
            tmp_path,
            KEY,
            tag=f"desktop-v{version}",
            channel=requested,
            commit="b" * 40,
            release=release,
            previous_releases=previous,
            minimum_desktop="1.2.2",
            maximum_desktop_exclusive=maximum,
            notes="Release notes",
            frontend=frontend,
            tools=tools,
            windows_subject=subject,
            apple_team="ABC1234567",
            approved_archives=approved,
        )

    offers = produce(channel)
    assert set(offers) == {
        f"desktop-{channel}-{target}.json"
        for target in (
            "linux-x64",
            "macos-arm64",
            "windows-x64",
        )
    }
    for filename, data in offers.items():
        payload = verify_envelope(data, KEYS)
        assert payload["compatibility"] == {
            "minimumDesktop": "1.2.2",
            "maximumDesktopExclusive": maximum,
            "homeProtocol": 1,
            "desktopState": 1,
            "frontend": {"version": "0.2.1", "sha256": "f" * 64},
            "tools": {"manifestSha256": "a" * 64},
        }
        assert filename == f"desktop-{channel}-{payload['platform']}-{payload['arch']}.json"
        assert payload["sha256"] == approved[str(payload["archive"])]
        with pytest.raises(EnvironmentError):
            verify_channel(data, "stable")
    with pytest.raises(ValueError, match="approval"):
        produce("rc" if channel == "stable" else "stable", 26)
    with pytest.raises(ValueError, match="approval"):
        produce(channel, 16)
    for folder in ("release", "linux-release", "macos-release"):
        receipt = tmp_path / folder / f"desktop-{folder}.json"
        original = receipt.read_bytes()
        for field, changed in (
            ("frontend", {**frontend, "engineApi": {"min": True, "max": 3}}),
            ("tools", {**tools, "commit": "d" * 40}),
        ):
            metadata = json.loads(original)
            del metadata[field]
            receipt.write_text(json.dumps(metadata))
            with pytest.raises(ValueError, match=field):
                produce(channel)
            receipt.write_text(json.dumps({**metadata, field: changed}))
            with pytest.raises(ValueError, match=field):
                produce(channel)
        receipt.write_bytes(original)
    windows = tmp_path / "release/desktop-release.json"
    original = windows.read_bytes()
    windows.write_text(json.dumps({**json.loads(original), "publisher": "CN=Example, O=Other"}))
    with pytest.raises(ValueError, match="Authenticode"):
        produce(channel)
    windows.write_bytes(original)
    # A replacement with a matching replacement receipt is still unauthorized.
    mac = tmp_path / "macos-release/desktop-macos-release.json"
    row = json.loads(mac.read_bytes())
    replacement = b"other installer"
    (mac.parent / row["archive"]).write_bytes(replacement)
    row.update(size=len(replacement), sha256=hashlib.sha256(replacement).hexdigest())
    mac.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="macos installer"):
        produce(channel)
