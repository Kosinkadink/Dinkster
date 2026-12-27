"""One-shot Desktop input writer. Run from this lane with PYTHONPATH=Dinkster."""
import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

from scripts.publish_environment_channel import inventory, object_store
from scripts.publish_tools_release import mirror_tools, validate_tools_manifest

LABEL = '2026-12-27-0.0.25-75292d6e'
PREFIX = 'tools/' + LABEL
MANIFEST = '75292d6e345a2c569a3ec08bd292629a7d25fe0e5ee6f9287f14acc3753560d0'
SUMS = 'e33a8bffa5c1c1ae7474528fae8b07f6a0e5a75541bffd4ecc5f9a012bfc2c63'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def tools():
    root = Path('tools')
    manifest = root / 'tools-manifest.json'
    sums = root / 'SHA256SUMS'
    require(digest(manifest) == MANIFEST and digest(sums) == SUMS, 'tools identity')
    m = validate_tools_manifest(manifest.read_bytes(), MANIFEST)
    files = [manifest, sums]
    for row in m['artifacts']:
        file = root / row['name']
        require(file.stat().st_size == row['size'] and digest(file) == row['sha256'], file)
        files.append(file)
    require(len(files) == 5 and set(root.iterdir()) == set(files), 'inventory')
    pin = dict(repository=m['repository'], commit=m['commit'], label=LABEL,
               releaseTag='tools-' + LABEL, pinnedAt=m['builtAt'], artifacts=m['artifacts'],
               manifest=dict(name=manifest.name, size=manifest.stat().st_size, sha256=MANIFEST))
    return files, pin


def mirror(client, files):
    keys, manifests = inventory(client, 'tools')
    allowed = {PREFIX + '/' + f.name for f in files}
    for key in keys:
        folder = key.split('/')[1]
        if folder.endswith('-' + MANIFEST[:8]) or folder.startswith(MANIFEST[:8]):
            require(key in allowed, 'tools prefix collision')
    for _, identity, m in manifests:
        if m['version'] == '0.0.25':
            require(identity == 'sha256:' + MANIFEST, 'tools version collision')
    mirror_tools(client, PREFIX, files)


def readback(url, path):
    request = Request(url, headers={'User-Agent': 'Dinkster/0.0.25'})
    with urlopen(request, timeout=120) as response:
        require(response.url == url and response.status == 200, url)
        data = response.read(path.stat().st_size + 1)
        require(len(data) == path.stat().st_size and hashlib.sha256(data).hexdigest() == digest(path), url)
    print(url, len(data), digest(path))
