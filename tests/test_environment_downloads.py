from __future__ import annotations

import hashlib
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from dinkster_supervisor.environment_downloads import (
    DownloadError,
    artifact_available,
    fetch_artifact,
    read_metadata,
)
from dinkster_supervisor.environment_progress import PreparationCancelled, observe_preparation


def test_cancelled_download_keeps_resumable_bytes_and_does_not_try_another_mirror(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mirror"
    source.mkdir()
    body = b"payload" * (1024 * 1024)
    (source / "archive").write_bytes(body)
    destination = tmp_path / "download"

    def cancel(stage: str, completed: int, total: int) -> None:
        assert stage == "downloading" and total == len(body)
        if completed:
            raise PreparationCancelled("setup cancelled")

    with observe_preparation(cancel), pytest.raises(PreparationCancelled, match="setup cancelled"):
        fetch_artifact(
            (str(source),), "archive", destination, hashlib.sha256(body).hexdigest(), len(body)
        )
    assert not destination.exists()
    partial = destination.with_name("download.part")
    assert 0 < partial.stat().st_size < len(body)
    assert (
        fetch_artifact(
            (str(source),), "archive", destination, hashlib.sha256(body).hexdigest(), len(body)
        ).read_bytes()
        == body
    )


@contextmanager
def artifact_server(
    body: bytes,
    *,
    range_mode: str = "honor",
    interrupted: bool = False,
    redirect: str | None = None,
    statuses: list[int] | None = None,
    responses: list[bytes] | None = None,
    ranges: list[str | None] | None = None,
    head_path: str | None = None,
) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:  # noqa: N802
            if head_path is None or self.path != head_path:
                self.send_error(403)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if head_path is not None and self.path != head_path:
                self.send_error(403)
                return
            if ranges is not None:
                ranges.append(self.headers.get("Range"))
            if self.headers.get("User-Agent") != "dinkster-env":
                self.send_error(403, "product User-Agent required")
                return
            if statuses:
                status = statuses.pop(0)
                if status == 0:
                    self.close_connection = True
                    return
                if status != 200:
                    self.send_response(status)
                    self.send_header("cf-ray", f"request-{len(statuses)}")
                    self.end_headers()
                    return
            if redirect is not None:
                self.send_response(302)
                self.send_header("Location", redirect)
                self.end_headers()
                return
            start = 0
            range_header = self.headers.get("Range")
            if range_mode == "honor" and range_header:
                start = int(range_header.removeprefix("bytes=").removesuffix("-"))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            elif range_mode == "wrong-offset" and range_header:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-{len(body) - 1}/{len(body)}")
            else:
                self.send_response(200)
            response_body = responses.pop(0) if responses else body
            self.send_header("Content-Length", str(len(response_body) - start))
            self.end_headers()
            response = response_body[start:]
            self.wfile.write(response[: len(response) // 2] if interrupted else response)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_development_retains_digest_locked_wheels_without_size_probe(tmp_path: Path) -> None:
    from dinkster_supervisor.environment_local import retain_wheels

    payload = b"digest-locked contributor wheel"
    sha = digest(payload)
    store = tmp_path / "store"
    with artifact_server(payload) as mirror:
        resolution = {
            "packages": [
                {
                    "name": "fixture",
                    "version": "1.0",
                    "wheels": [
                        {"url": mirror + "/fixture-1.0-py3-none-any.whl", "hashes": {"sha256": sha}}
                    ],
                }
            ],
        }
        rows = retain_wheels(resolution, Path(sys.executable), store, tmp_path)
        assert rows[0]["size"] == len(payload)
        assert rows[0]["sha256"] == sha
    cached = next((store / "wheels").rglob("*.whl"))
    assert cached.read_bytes() == payload
    assert retain_wheels(resolution, Path(sys.executable), store, tmp_path) == rows
    cached.write_bytes(b"x" * len(payload))
    with artifact_server(b"wrong payload") as mirror:
        resolution["packages"][0]["wheels"][0]["url"] = mirror + "/fixture-1.0-py3-none-any.whl"
        with pytest.raises(DownloadError):
            retain_wheels(resolution, Path(sys.executable), store, tmp_path)
    assert not cached.exists()


def test_availability_preserves_locked_source_query_without_writing(tmp_path: Path) -> None:
    payload = b"locked wheel bytes"
    destination = tmp_path / "not-created" / "wheel.whl"
    with artifact_server(payload, head_path="/wheel.whl?signature=fixture") as mirror:
        assert not artifact_available(
            (mirror,), "wheel.whl", destination, digest(payload), len(payload)
        )
        assert artifact_available(
            (mirror,),
            "wheel.whl",
            destination,
            digest(payload),
            len(payload),
            source_url=mirror + "/wheel.whl?signature=fixture",
        )
        assert not destination.parent.exists()
        fetch_artifact(
            (mirror,),
            "wheel.whl",
            destination,
            digest(payload),
            len(payload),
            source_url=mirror + "/wheel.whl?signature=fixture",
        )
        assert destination.read_bytes() == payload


def test_falls_back_after_corrupt_local_mirror(tmp_path: Path) -> None:
    expected = b"correct artifact"
    bad = tmp_path / "bad"
    good = tmp_path / "good"
    (bad / "packs").mkdir(parents=True)
    (good / "packs").mkdir(parents=True)
    (bad / "packs" / "demo.bin").write_bytes(b"corrupt artifact")
    (good / "packs" / "demo.bin").write_bytes(expected)

    result = fetch_artifact(
        (str(bad), str(good)),
        "packs/demo.bin",
        tmp_path / "cache" / "demo.bin",
        digest(expected),
        len(expected),
    )

    assert result.read_bytes() == expected


def test_ignored_range_restarts_safely(tmp_path: Path) -> None:
    data = b"range ignored by server"
    destination = tmp_path / "artifact.bin"
    destination.with_name("artifact.bin.part").write_bytes(data[:5])
    with artifact_server(data, range_mode="ignore") as mirror:
        fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data


def test_resumes_http_partial_from_exact_offset(tmp_path: Path) -> None:
    data = b"resume from this exact byte offset"
    destination = tmp_path / "artifact.bin"
    destination.with_name("artifact.bin.part").write_bytes(data[:9])
    with artifact_server(data) as mirror:
        fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data


def test_corrupt_partial_retries_the_same_healthy_mirror_from_zero(tmp_path: Path) -> None:
    data = b"a valid suffix cannot repair a corrupt saved prefix"
    destination = tmp_path / "artifact.bin"
    destination.with_name("artifact.bin.part").write_bytes(b"wrong prefix")
    with artifact_server(data) as mirror:
        fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data
    assert not destination.with_name("artifact.bin.part").exists()


def test_rejects_wrong_http_resume_offset(tmp_path: Path) -> None:
    data = b"resume needs exact content range"
    destination = tmp_path / "artifact.bin"
    destination.with_name("artifact.bin.part").write_bytes(data[:4])
    with artifact_server(data, range_mode="wrong-offset") as mirror:
        with pytest.raises(DownloadError, match="invalid Content-Range"):
            fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
    assert destination.with_name("artifact.bin.part").read_bytes() == data[:4]


def test_short_local_response_falls_back_and_cached_corruption_is_replaced(tmp_path: Path) -> None:
    data = b"complete artifact"
    short = tmp_path / "short"
    good = tmp_path / "good"
    for mirror in (short, good):
        (mirror / "artifact").mkdir(parents=True)
    (short / "artifact" / "demo.bin").write_bytes(data[:4])
    (good / "artifact" / "demo.bin").write_bytes(data)
    destination = tmp_path / "cache" / "demo.bin"
    destination.parent.mkdir()
    destination.write_bytes(b"not cached correctly")

    fetch_artifact(
        (str(short), str(good)), "artifact/demo.bin", destination, digest(data), len(data)
    )

    assert destination.read_bytes() == data


def test_interrupted_http_response_retries_next_mirror(tmp_path: Path) -> None:
    data = b"an interrupted transfer still retries the next mirror"
    destination = tmp_path / "artifact.bin"
    with artifact_server(data, interrupted=True) as interrupted, artifact_server(data) as good:
        fetch_artifact((interrupted, good), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data


@pytest.mark.parametrize(
    "relative_path",
    ("../artifact.bin", "/artifact.bin", "a/../../artifact.bin", "a/./file", "a//file", "a/\nfile"),
)
def test_rejects_traversal_paths(tmp_path: Path, relative_path: str) -> None:
    with pytest.raises(DownloadError, match="unsafe artifact path"):
        fetch_artifact((str(tmp_path),), relative_path, tmp_path / "artifact.bin", "0" * 64, 0)


def test_local_paths_with_spaces_and_complete_partials_work_without_source(tmp_path: Path) -> None:
    mirror = tmp_path / "local mirror"
    mirror.mkdir()
    data = b"local directories are not remote URLs"
    (mirror / "artifact.bin").write_bytes(data)
    destination = tmp_path / "artifact.bin"
    fetch_artifact((str(mirror),), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data
    destination.rename(destination.with_name("artifact.bin.part"))
    (mirror / "artifact.bin").unlink()
    fetch_artifact((str(mirror),), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data


def test_rejects_external_plain_http_without_exposing_credentials(tmp_path: Path) -> None:
    with pytest.raises(DownloadError) as failure:
        fetch_artifact(
            ("http://private-user:private-password@example.org",),
            "artifact.bin",
            tmp_path / "artifact.bin",
            digest(b"data"),
            4,
        )
    assert "unsafe mirror URL" in str(failure.value)
    assert "private-password" not in str(failure.value)
    assert "private-user" not in str(failure.value)
    assert not (tmp_path / "artifact.bin").exists()


def test_rejects_redirect_to_non_tls_external_origin(tmp_path: Path) -> None:
    with artifact_server(b"", redirect="http://example.org/artifact.bin") as mirror:
        with pytest.raises(DownloadError, match="HTTPS or loopback HTTP"):
            fetch_artifact((mirror,), "artifact.bin", tmp_path / "artifact.bin", digest(b"data"), 4)
    assert not (tmp_path / "artifact.bin").exists()


@pytest.mark.parametrize(
    "origin", ["https://releases.dinkster.org", "https://nightly.dinkster.org"]
)
@pytest.mark.parametrize("metadata", [False, True])
def test_channel_mirrors_refuse_redirects_before_contacting_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, metadata: bool
) -> None:
    import io
    from email.message import Message
    from urllib.request import HTTPSHandler
    from urllib.response import addinfourl

    class Response(addinfourl):
        msg: str

    requests = []

    def redirected(_handler, request):
        requests.append(request.full_url)
        headers = Message()
        headers["Location"] = "https://other.example/artifact.bin"
        response = Response(io.BytesIO(), headers, request.full_url, 302)
        response.msg = "Found"
        return response

    monkeypatch.setattr(HTTPSHandler, "https_open", redirected)
    with pytest.raises(DownloadError, match="channel mirrors cannot redirect"):
        if metadata:
            read_metadata(origin, "channels/stable.json")
        else:
            fetch_artifact((origin,), "artifact.bin", tmp_path / "artifact.bin", digest(b"data"), 4)
    assert len(requests) == 1
    assert not (tmp_path / "artifact.bin").exists()


def test_accepts_integrity_checked_signed_query_redirect(tmp_path: Path) -> None:
    data = b"artifact bytes remain authoritative after a signed redirect"
    destination = tmp_path / "artifact.bin"
    with artifact_server(data) as target:
        with artifact_server(b"", redirect=f"{target}/artifact.bin?signature=fixture") as mirror:
            fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data


def test_metadata_is_bounded_and_read_only_for_local_and_http_sources(tmp_path: Path) -> None:
    metadata = b'{"format":"fixture"}'
    (tmp_path / "channel.json").write_bytes(metadata)
    assert read_metadata(str(tmp_path), "channel.json") == metadata
    with artifact_server(metadata) as mirror:
        assert read_metadata(mirror, "channel.json") == metadata
    assert [path.name for path in tmp_path.iterdir()] == ["channel.json"]
    (tmp_path / "channel.json").write_bytes(b"x" * (8 * 1024 * 1024 + 1))
    with pytest.raises(DownloadError, match="exceeds eight MiB"):
        read_metadata(str(tmp_path), "channel.json")
    with pytest.raises(DownloadError, match="unsafe artifact path"):
        read_metadata(str(tmp_path), "../channel.json")


@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("status", [500, 0])
def test_remote_recovers_from_transient_failure(
    tmp_path: Path, metadata: bool, status: int
) -> None:
    data = b"verified release bytes"
    statuses = [status, 200]
    with artifact_server(data, statuses=statuses) as mirror:
        if metadata:
            assert read_metadata(mirror, "manifest.json") == data
        else:
            destination = tmp_path / "artifact.bin"
            fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
            assert destination.read_bytes() == data
    assert statuses == []


def test_exhausted_remote_falls_back_without_publishing_corrupt_data(tmp_path):
    data = b"verified release bytes"
    statuses = [500, 500, 500, 200]
    with artifact_server(b"wrong", statuses=statuses) as bad, artifact_server(data) as good:
        destination = tmp_path / "artifact.bin"
        fetch_artifact((bad, good), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data
    assert statuses == [200]


def test_transient_recovery_does_not_bypass_digest_verification(tmp_path):
    statuses = [500, 200, 200]
    with artifact_server(b"wrong", statuses=statuses) as mirror:
        destination = tmp_path / "artifact.bin"
        with pytest.raises(DownloadError) as failure:
            fetch_artifact((mirror,), "artifact.bin", destination, digest(b"right"), 5)
    assert "HTTP 500 (cf-ray=request-2)" in str(failure.value)
    assert "attempt 2: returned corrupt or short data" in str(failure.value)
    assert "attempt 3: returned corrupt or short data" in str(failure.value)
    assert statuses == []
    assert not destination.exists()


@pytest.mark.parametrize("corruption", ["short", "digest", "oversized"])
def test_remote_integrity_failure_recovers_with_safe_partial_handling(tmp_path, corruption):
    data = b"verified release bytes"
    first = {"short": data[:7], "digest": b"x" * len(data), "oversized": data + b"extra"}[
        corruption
    ]
    ranges: list[str | None] = []
    destination = tmp_path / "artifact.bin"
    with artifact_server(data, responses=[first], ranges=ranges) as mirror:
        fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
    assert destination.read_bytes() == data
    assert ranges == [None, "bytes=7-" if corruption == "short" else None]
    assert not destination.with_suffix(".bin.part").exists()


@pytest.mark.parametrize("saved_prefix", [b"", b"bad prefix"])
def test_remote_wrong_digest_exhausts_attempts_without_publishing(tmp_path, saved_prefix):
    data = b"verified release bytes"
    ranges: list[str | None] = []
    destination = tmp_path / "artifact.bin"
    partial = destination.with_suffix(".bin.part")
    if saved_prefix:
        partial.write_bytes(saved_prefix)
    with artifact_server(b"x" * len(data), ranges=ranges) as mirror:
        with pytest.raises(DownloadError) as failure:
            fetch_artifact((mirror,), "artifact.bin", destination, digest(data), len(data))
    message = str(failure.value)
    for attempt in range(1, 4):
        assert f"attempt {attempt}: returned corrupt or short data" in message
    assert ranges == [f"bytes={len(saved_prefix)}-" if saved_prefix else None, None, None]
    assert not destination.exists()
    assert not partial.exists()


def test_local_integrity_failure_is_not_retried(tmp_path):
    (tmp_path / "source.bin").write_bytes(b"wrong")
    destination = tmp_path / "artifact.bin"
    with pytest.raises(DownloadError) as failure:
        fetch_artifact((str(tmp_path),), "source.bin", destination, digest(b"right"), 5)
    assert str(failure.value).count("returned corrupt or short data") == 1
    assert "attempt" not in str(failure.value)
    assert not destination.exists()
