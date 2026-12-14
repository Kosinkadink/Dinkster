# Dinkster AGENTS

## Docs discipline

Keep docs concise. No delegation ledgers, promise ledgers, handoff records,
or coordination narratives in this repo: GitHub issues and PRs are the record
of work, decisions, and deferred items. SUPPORTED.md is the human-readable
index of what works today. Capability claims live in
`docs/supported/<area>.md`.

A change edits a document only when a fact a reader relies on changes, and it edits the existing sentence instead of adding a bullet.

SUPPORTED.md is the index only, and
capability documents never describe implementation. DESIGN.md holds architecture
rationale only - no milestones, status, or history. ROADMAP.md holds only a
short list of what is next (move completed and deferred history to issues).
Code, tests and generated API references state behavior. Package READMEs contain only purpose, local setup and reference links; operating procedures belong in topic files under docs/.

## Comment policy

Comments explain only difficult behavior, invariants, safety or compatibility
constraints, or non-obvious reasons. They never carry plans, task status,
implementation history, or future-work promises (track those in GitHub
issues). Never use invented plan jargon anywhere a human reads - milestone
tags ("M0", "M6 slice"), slice/commission codes ("S2C1"), track or generation
labels, or any code word that only means something with access to a transient
plan. This ban covers comments, commit messages, PR titles/descriptions,
issue text, and docs: name work by what it does, in plain words a reviewer
can understand standalone. Durable real identifiers are fine (issue/PR
numbers, version numbers, WIRE/protocol versions, commit SHAs, API names).
Prefer clear code and names over comments. In-code records required
by a repository contract remain authoritative and must be preserved.

## Review discipline

Every change gets a real code review after implementation and tests pass,
before its head is frozen for verification - a pass over the new code, not a
re-read of the diff summary: API cohesion (exported-but-unconsumed surface is
a cut candidate), invariants (frozen/immutability claims hold, validators
fire), layering (no reaching into later-stage mechanisms, no hidden global
state), and doc drift. Fix findings before freezing or file an issue for
deliberate deferrals. Record the outcome in the pull request body
("Reviewed: ..." or "no findings").

## One sampling engine

There is exactly one sampling execution engine: the sampler provided by
`dinkster_inference`. Dinkster nodes may compose that engine, but must not add a
second sampler implementation or model-family execution path.

## Performance parity discipline

The user requires ComfyUI's optimizations as the FLOOR, not a wish list.
Never defer porting an upstream optimization on "wait until profiling shows a
bottleneck": Dinkster being correct-but-slower than ComfyUI on
the same operation is a defect. The trigger for porting an upstream
optimization is when the surface it optimizes lands in Dinkster. Profiling is
for finding opportunities to exceed upstream, not for deciding whether to
match it.

## Backend read performance

- Rule: A listing that is asked for often is kept and refreshed when files change, not rebuilt for each request. Keep mount listings on `handle_mounts_list` in `src/dinkster/mounts_api.py` and its project/operator-scoped revision cache; preserve scan/watch/settings invalidation and the uncached path when safe watching is unavailable. Why: 232 mounts took 562 ms median per listing ([measurement](https://github.com/Kosinkadink/comfy-vibe-station/issues/2189)). Check: `tests/test_mounts.py::test_mounts_list_warm_cache_and_invalidation` checks warm Linux reads avoid directory scans and reflect external writes and new mounts.
- Rule: Large text responses are sent compressed when the client accepts compression and the response is eligible. Keep negotiated response compression at both `install_response_compression` implementations in `packages/dinkster-server/src/dinkster_server/app.py` and `packages/dinkster-supervisor/src/dinkster_supervisor/compression.py`; preserve their size, method, media, range and streaming exclusions. Why: 5.50 MB JS, 609 KB CSS and 1.76 MB node JSON otherwise travel raw ([measurement](https://github.com/Kosinkadink/comfy-vibe-station/issues/2190)). Check: `tests/test_response_compression.py::test_http_compression_negotiates_without_changing_streams_or_media` and `tests/test_home.py::test_frontend_and_status_answer_with_no_engine`.

Supervisor startup and retry rules live in [its package guidance](packages/dinkster-supervisor/AGENTS.md).

## Numerical parity discipline

These rules guard against false confidence: a green suite whose tolerances
quietly absorb a real numerical defect.

- Never widen a sampling tolerance to make a test pass. A widening is
  legitimate only AFTER instrumentation proves the upstream seams bit-exact
  (sigmas, noise draws, brownian bounds) so the residual is pinned to
  denoiser float32 accumulation. Then it must be per-case, never blanket,
  and documented at the override site with the observed drift, the headroom,
  and the amplification mechanism (see SAMPLE_ATOL_OVERRIDES in
  test_sd_pipeline.py / test_pipeline.py for the required shape).
- Bit-exact and value-close are different contracts. Pure float64 ports are
  value-close (~1e-6 relative) to the reference's float32 tensor kernels -
  fine for value math, NOT for brownian-tree noise streams, which
  decorrelate on one-ulp sigma differences (the harness measured 3.4e-2
  end-to-end from a ~1e-7 karras delta). Any schedule or SigmaSpace kind
  that can feed an SDE sampler must use the executed `dinkster_inference`
  reference kernels with oracle-backed SDE coverage before that pairing
  ships. No evidence, no wiring.
- Goldens are generated ONLY on the generating tool's own pinned ComfyUI
  commit (its BASELINE/REFERENCE_COMMIT constant, which the tool enforces)
  with the generator's documented interpreter, and must be proven bit-stable
  across regeneration (same sha256 twice). When regenerating to add cases,
  diff and confirm every pre-existing case's data is unchanged.
- Unexplained drift is an escalation, not a tuning knob. If outputs disagree
  and the cause is not yet proven, stop and instrument the seams in order
  (schedule sigmas -> initial noise -> per-draw noise -> per-step latents)
  until the divergence point is found. Do not commit anything whose mismatch
  you cannot explain.

## Validation gate (before freezing a head for verification)

Commit and push in-progress work to the feature branch freely; a branch
commit needs no passing checks. The gates below apply to a head offered for
verification or landing, and to a pull request head before the landing
squash. The hosted fast lane (`ci.yml`) plus the verifier PASS is the landing
gate: `format, lint, types`, `tests`, and every other selected hosted job must
pass at the offered head. Registry default pack admission gates only changes
to its scanner or harness. The full suite runs in hosted full validation on
main after landing; a local counted suite or its shards is not a landing gate.

- For changes to `src/dinkster/default-packs.toml`, record in the pull request body a public registry or index response showing that each default version named in the table is already published and admitted. This readback is required in addition to fresh LOW whole-PR verification and green exact-head hosted checks before adding `ready-to-land`. Official pack sources and publication live in `dinkster-nodes`; the engine does not produce a `Published pack versions` check.

```
python scripts/develop.py run -- ruff check .
python scripts/develop.py run -- pyright
```

Ruff and pyright must be clean at every frozen head. During development, run
the tests the change touches. Sampling-runtime GPU
validation belongs to the `dinkster-inference` repository; Dinkster validates its
worker integration with the issue-specific production oracles.

The pack runtime matrix in `docs/testing.md` describes full-validation coverage,
not a local pre-freeze requirement. Issue-specific real-stack acceptance
evidence still applies; root/member passes do not replace that evidence.

- After checkout dependency or pack lock changes, rerun `python scripts/develop.py setup --yes` before testing. Checkout-level `uv sync` does not update the contributor environment. Run tools through `scripts/develop.py run` so they use its interpreter and selected torch build.
