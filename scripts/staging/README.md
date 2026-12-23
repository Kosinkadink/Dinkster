# Development release handoff

Nothing here updates a channel or uses release signing keys. The reviewed
`inputs.json` names the editor, private runtime and inference publishers.
Keep these candidate branches separate from the three-platform release branches.
Review the editor and runtime proofs from one `arm64-staging` source.
Pin runtime 26.15.1.post2 and its matching compiler.
Do not reuse a previous engine run, index, seal or runtime version record.
Pin all 13 verified bases in `scripts/base_bundles.json` before assembly.
The paired engine job consumes the attested editor. Collect the twelve wheels
and four publisher bundles (`editor.json`, `runtime.json`, `engine.json`,
and `inference.json`) in `inputs`. The retained inference pin uses its PyPI
publish proof; new dev tags use the release workflow's build attestation.
Use Python 3.12 with
the checkout's supervisor, pypi-attestations 0.0.32, sigstore 4.6.0 and
botocore 1.45.7. Run from the repository root.

1. `python -m scripts.staging.assemble inputs bases cache --engine engine.json`
   checks the independent producer identities, resolves the scoped lock and
   validates all pinned base manifests. Review `cache/selection.json` before
   sealing it as `scripts/staging/selection.json` on `arm64-staging-seal`.
2. Put the reviewed seal run, attempt and commit in a local JSON object at
   `scripts/staging/seal.json` with keys `run`, `attempt` and `commit`. Place the
   resulting `staging.pub`, `selection.signed.json` and attestation bundle
   `selection.proof.json` in `cache`. Run `python -m scripts.staging.restore
   cache --handoff` offline. Independently confirm the printed SHA256.
3. Verify the five ZIPs against the engine run's attested tools manifest.
   Keep all objects offline. The staging/arm64/v1 paths are logical names
   only. Never upload, promote or tag this branch build.
