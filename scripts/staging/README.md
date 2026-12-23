# Isolated development snapshot

Nothing here updates a channel or uses release signing keys. The reviewed
`inputs.json` names the editor, private runtime and inference publishers.
The paired engine job consumes the attested editor. Collect the ten wheels
and four publisher bundles (`editor.json`, `runtime.json`, `engine.json`,
and the PyPI provenance `inference.json`) in `inputs`. Use Python 3.12 with
the checkout's supervisor, pypi-attestations 0.0.32, sigstore 4.6.0 and
botocore 1.45.7. Run from the repository root.

1. `python -m scripts.staging.assemble inputs bases cache --engine engine.json`
   checks the independent producer identities, resolves the scoped lock and
   validates all pinned base manifests. Review `cache/selection.json` before
   committing it to `scripts/staging/selection.json` on `dev-distribution-seal`.
2. Pin the reviewed seal run, attempt and commit in `restore.py`. Place the
   resulting `staging.pub`, `selection.signed.json` and attestation bundle
   `selection.proof.json` in `cache`. Run `python -m scripts.staging.restore
   cache --handoff` offline. Independently confirm the printed SHA256 and
   inspect `python -I scripts/staging/upload.py cache SHA256` before upload.
3. Only the authorized operator runs the same command with `--upload` in a
   trusted local terminal. Supply the account, existing releases bucket and
   R2 pair at the hidden prompts only. The helper derives separate 15-minute
   PutObject sessions locally, creates each exact key conditionally and checks
   its public bytes. A conflict is acceptable only for identical content.
   Stop on any error; never grant wider permissions or overwrite a key.
   `--check-public` needs no credential. Run `python -m unittest
   scripts.staging.test_upload` to exercise the protocol with dummy inputs.
4. `python -m scripts.staging.restore fresh --cold cache/transfer.json SHA256
   --variant linux-cpu --python /absolute/path/to/new/venv/bin/python`
   uses a new cache and disposable Python 3.14 environment. This replaces
   its packages. Repeat with `--offline` instead of `--cold ...` to replay
   retained proofs and verified wheels. Use only the checked `frontend.json`
   with Desktop's `node scripts/prepare-frontend.mjs --staged-pin PATH`.
