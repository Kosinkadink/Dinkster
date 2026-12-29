"""One-shot Desktop input writer. Run from this lane with PYTHONPATH=Dinkster."""
import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

from scripts.publish_environment_channel import inventory, object_store
from scripts.publish_tools_release import mirror_tools, validate_tools_manifest

LABEL = '2026-12-29-0.0.28-ba82b8b8'
PREFIX = 'tools/' + LABEL
MANIFEST = 'ba82b8b8baaebf56c57ba59a2caac356bbd1c3f4e307737289c9b3d620cffc2e'
SUMS = 'faedd252dfd44962656396372822253b1ed1f799823d08d59a92b6f7c8cbd28d'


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
        if m['version'] == '0.0.28':
            require(identity == 'sha256:' + MANIFEST, 'tools version collision')
    mirror_tools(client, PREFIX, files)


def readback(url, path):
    request = Request(url, headers={'User-Agent': 'Dinkster/0.0.28'})
    with urlopen(request, timeout=120) as response:
        require(response.url == url and response.status == 200, url)
        data = response.read(path.stat().st_size + 1)
        require(len(data) == path.stat().st_size and hashlib.sha256(data).hexdigest() == digest(path), url)
    print(url, len(data), digest(path))
