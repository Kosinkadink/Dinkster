# Release channel signing

Channel signing authenticates Dinkster's choice of release artifacts, not the
mirror serving them. The private key belongs only to the channel publication
steps in the Dinkster release workflows. Mirrors, Desktop, installers, the
registry service and Git source checkouts never receive it.

## Desktop offers

`desktop-offers.yml` returns three `dinkster.desktop/1` envelopes to Desktop.
It cannot publish a release. Only dispatch on protected Dinkster main, after
review of the exact frozen build. No approval files means no signing.
Desktop `desktop-vX.Y.Z` selects `stable`; `desktop-vX.Y.Z-rc.N` selects `rc`,
independently of engine Nightly.

Independently approve the
exact installer names and hashes after native verification, including the
timestamped Windows installer and installed app's matching full certificate
Subject, and the notarized Mac app's team. The Windows receipt must preserve
that Subject as `publisher`. Receipts are cross-checks, never approvals.

Qualify all installers with the same immutable tools manifest and frontend
wheel. Home and the editor must support protocol 1 restart coordination,
including with the engine stopped. Verify library compatibility before
selecting tools. Every receipt must contain both complete `frontend` and
`tools` objects from the reviewed Desktop source. On Mac, `tools` is the
original source pin. The notarized app archive digest covers the separately
sealed tools manifest inside the app. Supply the approved objects independently
of the read-only Desktop `release-assets` tree. Never execute its contents in the
signing job. Only the three returned `desktop-{channel}-{platform}-{arch}.json`
files belong alongside the verified installers in the corresponding release.

### Reserve one issuance per reviewed build

Append `.github/desktop-approvals/<channel>/<release>.json` on Dinkster main.
The two directories count independently from 1, without gaps. Do not edit or
delete reservations. Each file is one JSON object:

- `channel`, `release` (integer), `tag`, `sourceCommit` (full Desktop SHA),
  `minimumDesktop`, optional `maximumDesktopExclusive`, `notes`, `windowsSubject`,
  `appleTeam` and `approvedArchives` (three installer names mapped to SHA256s).
- For a reviewed manual installation baseline only, set `manualBaseline` to
  `true` and `minimumDesktop` to the offered version. Older clients must reject
  the update. Verify this before publication and include manual installation
  instructions in the release notes. The flag stays in the approval; the signed
  offer uses the existing minimum version field. Ordinary updates require a
  lower minimum. Neither mode resets the channel counter or predecessor.
  Every later RC must keep its minimum at or above the last reviewed manual RC
  baseline, even after intervening automatic updates. Run `python -m
  scripts.desktop_handoff check-rc` before reserving a counter. CI and the
  protected signer both check the RC history. Stable is independent.
- `prepare`: the approved Desktop handoff pin with `workflow`
  (`.github/workflows/publish-desktop.yml`), `workflowCommit` (Desktop main SHA),
  `runId`, `runAttempt`, `jobId` (numeric `sign` job), `artifactId`,
  `artifactSha256` (raw `desktop-release-assets` ZIP) and `recordSha256`
  (canonical ten-file `prepare.json`). Dispatch from protected Desktop `main`
  with the existing tag as `release_tag`, never from the tag. The dispatch SHA
  and the tag must both match `sourceCommit`. Review the job and record independently.
- `previous`: for the first issuance only, approve `{"tag":"desktop-v0.2.9","release":0}`
  for Stable or `{"tag":"desktop-v0.2.5-rc.2","release":0}` for RC. The unsigned
  baseline must still be current and the channel must have no published offers.
  Thereafter use the last issued identity from the preceding job summary:
  `tag`, `sourceCommit`, `release`, `sha256` (three offer names mapped to
  SHA256s), `artifactId`, `artifactSha256`. Verify all three signatures from
  that release or, if still unpublished, its retained Dinkster Actions ZIP.
  Missing evidence blocks issuance. Never reset to the last visible number.

Dispatch with `channel` and `approval_sha256` (SHA256 of the exact latest file
bytes). The job downloads the approved ZIP by ID and the component pins from
the tagged commit. Only the local signing step receives the key. The `sign`
job records `Desktop upload ` plus canonical metadata and `Desktop record `
plus the SHA256 of canonical `offers.json`. Desktop must verify the successful
return run, job, notices and raw `desktop-offers` ZIP before resuming with the
original frozen bytes. Neither transfer requires copying an installer or key.
Reuse a successful result. For a failed run, dispatch the same approval again
only after checking the failure; never substitute another build at that number.

### Disposable reader fixtures

For offline cross-reader tests only, run in the contributor environment:

```sh
python -m tests.fixtures.desktop_offers ../Desktop ../desktop-release-assets approval.json offers > keys.json
```

Use a fresh output directory and supply `keys.json` only to the isolated
Desktop verifier. The fixture generates an ephemeral key and reads the two
component pins from the reviewed Desktop Git commit. `approval.json` contains
`commit`, `tag`, `channel`, `release`, `previous_releases` (for example
`{"stable": 16, "rc": 3}`), `minimum_desktop`, optional nullable
`maximum_desktop_exclusive`, `notes`, `windows_subject`, `apple_team` and
`approved_archives` (three installer filenames mapped to approved SHA256s).

## Signed bytes and trust

Channels reuse the release security notices' Ed25519 envelope:
`{"signed": {...}, "signatures": [{"keyId": "sha256:...", "signature": "..."}]}`.
The key ID is SHA-256 of the raw 32-byte public key. Signatures use canonical
padded standard base64 of the 64 Ed25519 signature bytes and cover the complete
`signed` object, including its `format` and requested `channel` (`stable` or
`nightly`). There is no `main` channel alias. Git branches and existing
`main-...` release tags are not channel names.

The shared notice canonicalizer produces ASCII JSON with sorted object keys,
compact separators and no nonfinite numbers. Channel transport is that exact
canonical envelope, without trailing whitespace. Readers reject noncanonical
transport, including duplicate fields. Channel numbers must be integers in
[-9007199254740991, 9007199254740991]. Unknown signed fields remain covered.

Environment tools and Desktop pin independently provisioned public keys. The
channel root is `sha256:4b5b2c78b32db1ebedc4702a92d6e4e252c17531f0e102ab82dd910be6dec7b9`,
raw public base64 `m6rm7XY806I6eifUgiElbaK4nYkWQlDU+WjdsH8Eb9Q=`. Publication
self-verifies before upload; a different workflow key refuses publication.
Mirror-provided keys cannot authorize themselves. Notice and channel keys are
separate authorities, despite sharing cryptographic code: notice keys cannot
sign channels and channel keys cannot issue notices. Notice schema, incident,
revision, expiry and ownership rules are unchanged.

Unsigned, tampered, wrong-channel and unknown-key channels are refused even on
official hosts, loopback transports and local copies. Credential-free HTTPS
mirrors use the same signature check. Referenced manifests, wheels and archives
still require their recorded digests and sizes. Signatures do not sandbox code.

Only original authenticated envelopes enter remote metadata caches. User
frontend/source overlays are not producer signatures. Historical sealed exact
provenance remains historical; restoring it does not relabel it as newly signed
or silently substitute today's channel. Git refs remain explicit unpublished
source choices.

## Development candidates

The read-only `Verified development candidate` workflow follows an approved
`engine-node-declaration-preview-<commit>` tag. It waits for the exact
`release.yml` push run to succeed. An artifacts-only tag can supply the wheels
but cannot select Nightly. When using both tags, finish the artifacts release
before starting the preview. No candidate job signs, publishes or promotes.

Download `development-candidate-<commit>` from the successful run. Pass the
contents of `acceptance-candidate.json` unchanged to Desktop Full's
`acceptance_candidate` input. Desktop still checks its own tools and editor
pins and the current signed selection. A displaced selection cannot be replayed
by passing old JSON.

`nightly.json` and the two manifests preserve the signed selection and its
inputs. `evidence.json` records the release attempt, build artifact digests and
actual wheel producers. `packs/` holds the official wheels and source lock for
the engine's `DEFAULT_PACKS_REF`; `pack-resolution.json` records the minimums
and installer checks. The pack build is qualification evidence, not a registry
write or an override of the engine's signed default pack selection.

## Initial publication

The Stable workflow publishes the matching strict tools, signs and self-verifies
Stable, then verifies exact public readback. Missing or legacy unsigned Nightly
is initialized solely from authenticated Stable selections, bound to `nightly`,
signed and publicly verified under the same publication lock before strict
maintenance runs. No unsigned predecessor engine, tools, frontend or date field
is inherited. An existing valid signed Nightly is preserved; an invalid signed
one is an error, not permission to overwrite or downgrade it. Ordinary Nightly
writers verify the predecessor and sign final selections. Consumers have no
unsigned initialization bypass.

## Generate and provision a key

The user runs this on a trusted machine with OpenSSL and authenticated GitHub
CLI. OpenSSL asks for encryption/decryption passphrases without echo. Decrypted
private bytes flow directly through stdin, not arguments, terminal output or a
checkout. Stop on any failure; do not paste private bytes, encrypted private
files, passphrases or tokens into an issue or thread.

```bash
set -euo pipefail
umask 077
key_dir="$(mktemp -d "${TMPDIR:-/tmp}/dinkster-channel-key.XXXXXXXX")"
openssl genpkey -algorithm ED25519 -aes-256-cbc -out "$key_dir/channel-key.pem"
openssl pkey -in "$key_dir/channel-key.pem" -pubout -out "$key_dir/channel-public.pem"
openssl pkey -pubin -in "$key_dir/channel-public.pem" -text -noout
openssl pkey -in "$key_dir/channel-key.pem" \
  | gh secret set DINKSTER_CHANNEL_SIGNING_KEY --repo Kosinkadink/Dinkster
rm -- "$key_dir/channel-key.pem"
printf 'Stored DINKSTER_CHANNEL_SIGNING_KEY; encrypted temporary private file removed.\n'
cat -- "$key_dir/channel-public.pem"
```

Expected output is public material and success messages only. After success,
the Actions secret is the only retained private-key copy. Preserve the public
file and independently verify its fingerprint and pinned bytes in environment
tools and Desktop. On upload failure retain only the encrypted private file
until trusted-machine retry succeeds, then remove it. Validate provisioning by
an actual signed release and both readers, never by reading the secret.

## Normal rotation

1. Generate a replacement with the commands above, but stop before the
   `openssl pkey ... | gh secret set` pipeline. Retain the encrypted private
   file. Distribute tools and Desktop that pin both old and replacement public
   keys; independently verify the fingerprint and bytes in each release.
2. Only then have the user replace `DINKSTER_CHANNEL_SIGNING_KEY` with the
   hidden-prompt/stdin pipeline. Publish through the ordinary gated workflow.
   Read back both public channels and verify them with the replacement root
   using Linux and Windows tools and Desktop.
3. Distribute readers removing the former root. Confirm channels and their
   selected tools no longer need it. Old-key remote and cached channels then
   fail verification. Old readers must upgrade through independently
   authenticated distribution, not accept a mirror-provided replacement key.

Rotation uses software distribution, not a second trust service. Do not give
channel authority to the registry's notice trust document or alter notice
ownership to rotate a channel key.

## Lost or leaked key

A lost private key leaves existing signatures verifiable but cannot sign new
channels. Generate and independently pin a replacement through tools/Desktop
updates, then publish with it. A missing secret never permits unsigned output.

For a suspected leak, stop publication and have the user revoke or replace its
Actions secret. Attacker signatures remain cryptographically valid, but are no
longer trusted release authority. Ship independently authenticated reader
updates that remove the leaked key; a rotation statement signed solely by that
key is insufficient. Republish intended selections with the replacement and
reverify or discard remote caches. Preserve the public fingerprint and affected
channel/artifact identities for investigation. Never weaken digest, size or
signature checks for recovery.

Installed sealed snapshots do not automatically change when a key is removed.
Identify acquisitions during compromise and replace or explicitly refuse
affected installations. Existing signed security notices can classify affected
pack artifacts under their existing authority and exact-digest rules; they are
not an engine or channel revocation schema. Do not invent a parallel notice
format or automatically resume blocked execution.

Signatures alone do not prove freshness. An isolated old reader can verify an
old channel with a root it has not learned to distrust. Mirrors cannot reliably
revoke themselves; recovery requires an independently authenticated reader
update. Cached/offline verification is not automatic protection against later
key compromise or replay.
