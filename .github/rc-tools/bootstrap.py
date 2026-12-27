"""One-shot Desktop input writer. Run from this lane with PYTHONPATH=Dinkster."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen

from scripts.download_frontend import verify_wheel
from scripts.publish_environment_channel import inventory, object_store
from scripts.publish_tools_release import mirror_tools, validate_tools_manifest

LABEL = '2026-12-27-0.0.24-78f619ca'
PREFIX = 'tools/' + LABEL
MANIFEST = '78f619ca8a736a1a955e95f874930ac328f9631ee05bc565b77e3df192c13116'
SUMS = 'b0fa432c9ed0ab4a40d69ef67444329f8fd40a9cb3ed726f739556e59881731b'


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
        if folder.endswith('-78f619ca') or folder.startswith('78f619ca'):
            require(key in allowed, 'tools prefix collision')
    for _, identity, m in manifests:
        if m['version'] == '0.0.24':
            require(identity == 'sha256:' + MANIFEST, 'tools version collision')
    mirror_tools(client, PREFIX, files)


def readback(url, path):
    with urlopen(url, timeout=120) as response:
        require(response.url == url and response.status == 200, url)
        data = response.read(path.stat().st_size + 1)
        require(len(data) == path.stat().st_size and hashlib.sha256(data).hexdigest() == digest(path), url)
    print(url, len(data), digest(path))


EDITOR = 'a7c62f8ae2a413271b1a48e20598689107fe4d7e5eaa458d8aad24dab24379f9'
SOURCE = 'af001a87d563e26baab5e2bf4d971f184979ac36'
UPLOAD = 'https://upload.pypi.org/legacy/'


def editor():
    path = Path('final/dinkster_frontend-0.1.2-py3-none-any.whl')
    pin = dict(repository='Kosinkadink/Dinkster-Frontend', version='0.1.2',
               sha256=EDITOR, size=11890716, engineApi={'min': 2, 'max': 3})
    m = verify_wheel(path.read_bytes(), pin)
    require(m['commit'] == SOURCE and m['workflowVersion'] == pin['version'], 'source')
    return path, pin


def upload(path, endpoint=UPLOAD, dry=False):
    env = {'PATH': os.environ['PATH'], 'UV_PUBLISH_TOKEN': 'dry' if dry else os.environ['UV_PUBLISH_TOKEN']}
    with tempfile.TemporaryDirectory() as tmp:
        env['HOME'] = tmp
        subprocess.run(['uv', 'publish', '--no-config', '--trusted-publishing', 'never',
                        '--no-attestations', '--publish-url', endpoint,
                        *(['--dry-run'] if dry else []), str(path.resolve())],
                       env=env, cwd=tmp, check=True)


def published():
    with urlopen('https://pypi.org/pypi/dinkster-frontend/json', timeout=30) as r:
        return json.load(r)['releases'].get('0.1.2')


def verify_public():
    path, pin = editor()
    row, = published()
    url = urlsplit(row['url'])
    require(not row['yanked'] and row['filename'] == path.name and row['size'] == pin['size']
            and row['digests']['sha256'] == EDITOR and url.scheme == 'https'
            and url.netloc == 'files.pythonhosted.org' and not url.query and not url.fragment
            and url.path.endswith('/' + path.name), 'PyPI readback')
    readback(row['url'], path)
    files, home = tools()
    for f in files:
        readback('https://releases.dinkster.org/' + PREFIX + '/' + f.name, f)
    print(json.dumps({'frontend': dict(pin, url=row['url']), 'tools': home}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['check', 'editor', 'tools', 'readback'])
    parser.add_argument('--approved-sha256')
    args = parser.parse_args()
    if args.operation == 'check':
        print(tools()[1])
        upload(editor()[0], dry=True)
    elif args.operation == 'editor':
        require(args.approved_sha256 == EDITOR, 'editor approval digest')
        subprocess.run(['git', '-C', 'Dinkster-Frontend', '-c', 'credential.helper=', 'fetch', '--no-tags',
            'https://github.com/Kosinkadink/Dinkster-Frontend.git', 'main'], check=True)
        subprocess.run(['git', '-C', 'Dinkster-Frontend', 'merge-base', '--is-ancestor', SOURCE, 'FETCH_HEAD'], check=True)
        require(published() is None, 'version already exists; inspect readback')
        upload(editor()[0])
    elif args.operation == 'tools':
        require(args.approved_sha256 == MANIFEST, 'tools approval digest')
        files, _ = tools()
        mirror(object_store(), files)
    else:
        verify_public()
