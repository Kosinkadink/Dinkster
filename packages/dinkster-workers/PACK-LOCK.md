# Pack dependency locks

A published pack carries one dependency lock per execution part and engine
variant. The publisher calls `dinkster_workers.pack_lock.resolve_pack_lock`
with the variant's interpreter and engine `constraints.txt`; a local directory
or git install calls it for each execution at plan time. Resolution is binary-only.
Installing a published lock never resolves.
The registry's pack artifact lock remains separate: it identifies pack source,
whereas this lock identifies the Python dependency closure.

The publisher/local-checkout CLI is `python -m dinkster_workers.pack_lock
<pack-root> --variant <variant> --generation-python <interpreter> --constraints
<constraints.txt> --output <lock.json>`. Repeat `--index <URL>` to declare indexes
or `--find-links <directory>` for an offline wheel source. `--requires-python`
records the pack's Python constraint; `--accelerator` selects its manifest extras.

`--part <name>` selects a named `[[pack.parts]]` execution declaration in the
same manifest. Each part declares its own `[pack.parts.entry]`, `requires`,
`extra-requires` and `[pack.parts.sandbox]`; main-entry dependencies and grants
are not inherited. Release name, publisher, version, engine range and contracts
remain those of the parent pack. A part may narrow the parent's node/type claims,
but cannot expand them. Part names use lowercase letters, digits and hyphens;
`main` is reserved and duplicate names refuse manifest loading. Manifest selection
reads data only and never imports the selected entry.

`PackLock.write` writes JSON with these fields:

| Field | Value |
|---|---|
| `format` | `dinkster.pack-lock/1` |
| `pack` | Pack id, lowercase letters, digits, underscores and hyphens |
| `variant` | Base variant, such as `linux-cpu` |
| `requiresPython` | PEP 440 Python version specifier |
| `requirements` | PEP 508 requirements after alias normalization |
| `indexes` | Publisher-declared package index URLs, in priority order |
| `packages` | Complete resolved closure, including snapshot-provided packages |

Each package has a canonical distribution `name`, exact `version` and `wheels`.
Publisher/local resolution requires at least one hashed wheel candidate per
resolved package. Source-only results are rejected, even when the resolver accepts
a direct archive URL with binary-only options. The shared planning record still
permits wheel-less distributions supplied by the snapshot; the publisher must
not emit them as a resolved closure. A dependency-free pack may have an empty
`packages` array.
Each wheel has its original `filename`, byte `size`, lowercase hex `sha256`, and
concrete source `url`. Only wheel archives are accepted, and filename name/version
must agree with their package entry. Candidate wheels allow the planner to select
a compatible Python/ABI/platform tag; a missing compatible candidate is a conflict,
not permission to build from source or resolve again.

Locks using `dinkster.pack-lock/2` additionally record an `engine` version range.
They require the target snapshot to supply `dinkster-api` inside that range;
the API is not an exact package or a downloadable wheel in these locks. Direct
and transitive API version requirements remain in `requirements` and constrain
the target version too. URL, extra and conditional API requirements are refused
for this representation. Both formats use the
[pack authoring dependency contract](../../docs/pack-authoring.md) for shared
distributions.
The official builder takes the range from the node manifest, or from
`[tool.dinkster] engine` for an ordinary official library.

Part-specific locks use `dinkster.pack-lock/3`, with a required `part` selector
and the unchanged parent `pack` identity. The optional `engine` range retains
the format-2 meaning. Main-entry locks keep their existing format and omit
`part`; separate part requirements never alter their closure.

The static release's `installLocks[variant]` retains the main-entry binding and
may include a `parts` object keyed by part name. Each value repeats the exact
`baseId`, outer `artifactDigest`, lock `digest`, byte `size` and content-addressed
`url` binding fields. Every payload must name the same parent pack and variant,
and exactly its binding's part selector. An unavailable, invalid or incompatible
bound part lock refuses the whole published selection, not just that part.
Prepared files use `<pack>~<part>.pack-lock.json`; dependency origins are retained and the same
outer publication wheel is included in every part's environment.

## Alias table

`pack_lock.OPENCV_ALIASES` is the engine's alias data:

| Declared name | Resolved distribution |
|---|---|
| `opencv-python` | `opencv-contrib-python-headless` |
| `opencv-python-headless` | `opencv-contrib-python-headless` |
| `opencv-contrib-python` | `opencv-contrib-python-headless` |
| `opencv-contrib-python-headless` | `opencv-contrib-python-headless` |

The `ffmpeg` extra is removed for these aliases. Version constraints and markers
are preserved; other extras are not removed. The base distribution must satisfy
the resulting version constraint. This prevents two distributions owning `cv2`.

## Provisioning

`GenerationPackages.inspect(generation_python)` reads the actual interpreter's
installed versions, Python version, markers and compatible wheel tags.
`plan_pack(lock, facts, variant=..., own_environment_size=...)` checks shared
versions and Python compatibility before subtracting every snapshot-provided
package. When shared versions change, planning reads verified metadata for every
selected private wheel, using the retained wheel store when available; offline
planning never fetches missing bytes. A conflicting plan names the package and
offers a separate environment with the caller's measured base size. The caller presents this plan before making
changes, including before a snapshot swap.

`pack_environment.provision_pack` rechecks the plan and creates
`builds/<n>/packs/<pack>/` with `uv venv --python <snapshot interpreter>
--system-site-packages`. It reads verified stored wheels first, otherwise fetches
the lock's concrete source URLs. Only the remainder of the lock is installed,
using direct wheel paths with `--offline --no-index --no-deps`. No dependency
resolver or package index participates in this install. Downloads are checked for
both size and SHA-256 before admission to `<data>/wheels/<sha256>/<filename>`;
preexisting flat store entries are also accepted after verification. All uv calls
share `<data>/uv-cache`. Failed venv creation removes the incomplete venv.

Named execution parts use `builds/<n>/packs/<pack>~<part>/`; `~` is not
allowed in a published pack id, so internal keys cannot collide with another
release. The lock still records the parent `pack` and separate `part`. Lock
collection, replacement, drift inspection and wheel references distinguish those
keys. `terminal --pack <pack> --part <part>` selects that part's environment;
omitting `--part` selects the main entry. Shared dependency planning can include
distinct parts of the same pack, but refuses a repeated execution selection.

The exact lock is saved as `<pack venv>/pack-lock.json`. A new engine snapshot
must plan and build fresh pack venvs from those locks, never reuse the old venvs.
The environment manager owns snapshot metadata and activation; this package
defines no alternative `build.json`, `current`, `store` or journal format.

`pack_drift` compares venv-local distributions with the expected lock remainder
and reports missing, extra and differing packages with a rebuild-from-lock offer.
`scratch_venv` supplies a terminal interpreter over the snapshot without opening
the immutable snapshot itself to package installation.

## Shared inference planning

`plan_inference(locks, python=..., variant=..., indexes=..., find_links=...)`
resolves the selected packs' requirement ranges together. Publication pins are
not substituted for requirements: differently pinned packs can share a compatible
resolved closure. The supplied interpreter's exact torch, dinkster-inference,
dinkster-aimdo and engine API versions remain fixed, including against transitive
requirements. Resolver conflicts retain the requirement diagnostics.

Compatible published closures reuse their hashed wheels without resolving or
requiring baseline wheels again. `wheel_store` supplies retained wheel bytes;
`offline=True` forbids downloading metadata. Every selected private wheel's
transitive requirements are verified against the combined closure and fixed
parent before reuse. Inherited runtime requirements are checked against child
overrides too. Protected package entries record their actual parent versions,
not different publication pins. Conflicting closures still resolve their requirement ranges.

The returned `PackPlan` carries explicit dependency overrides for non-protected
packages whose resolved versions differ from the parent. `provision_pack` installs
those hashed wheels into a child environment and records them as local, not
inherited, while leaving the parent untouched. Provisioning rechecks the protected
requirements and plan against the actual parent before creating the child.
Overrides are never permitted for in-process installation. Pass the same plan's
`overrides` to `pack_drift` when checking the child. Ordinary `plan_pack` callers
retain the default snapshot-version substitution behavior.

## Snapshot subprocess adapter

The environment manager runs its target interpreter with
`-m dinkster_workers.pack_environment <preflight|rebuild|doctor|terminal>`.
All operations accept these explicit options; the released flag names remain
unchanged:

```
--generation <root>/builds/<n>
--generation-python <snapshot>/python/bin/python3
--constraints <snapshot>/constraints.txt
--variant linux-cpu
--worker-protocol <integer>
--wheel-store <data>/wheels
--uv-cache <data>/uv-cache
--own-environment-size <base bundle bytes>
--uv <uv executable>
```

On Windows the snapshot interpreter is `python/python.exe`. Snapshot
metadata, current/store newline files, and journals belong to `dinkster-env`.
This adapter never changes them. `preflight` and `rebuild` also accept
`--source-generation <old snapshot>` and repeatable `--lock <path>` for new
installs or explicitly selected target-variant locks. Source pack locks are
mandatory; a supplied replacement may replace one pack's lock, but missing or
incompatible packs are never silently omitted. A variant switch without a matching
lock fails rather than resolving again. Setup may omit the source snapshot
only when the environment has no `current` record; existing environments must supply it.

All operations also accept repeatable `--in-process-pack <id>` from the snapshot's
`inProcessPacks` field. Those packs retain their dependency lock under
`packs/<id>/` but have no venv. Preflight plans their shared dependencies first,
so conflicting versions across packs fail before downloads. Rebuild stages their
extra wheels into the target's own `python/` interpreter before isolated venvs.
The target must be inactive and have no final `build.json` or legacy
`generation.json` yet; the manager writes the record and its immutable inventory
after staging. On staging failure the manager discards the whole target, including
partially installed dependencies. Doctor compares in-process dependencies against
that interpreter, and terminal selection for an in-process pack returns a scratch
venv instead.

Stdout is exactly one JSON object, including on operational failures:

```json
{"packs": [{"pack": "example", "conflicts": [], "downloadBytes": 0, "ownEnvironmentBytes": 1000}], "changes": []}
```

`downloadBytes` counts selected wheels not already hash-verified in the store.
Exit 0 means no blocking conflict or drift; nonzero means the caller must not
swap. `preflight` plans every pack without downloads or venv mutation. `rebuild`
rechecks plans, installs into a fresh target, and removes packs it created if a
later pack fails. It finishes before the caller starts the target supervisor.
`doctor` is read-only and returns drift/rebuild offers in `changes`; confirmed
repair builds a fresh snapshot rather than modifying a running pack venv.
`terminal --pack <id>` returns the installed pack interpreter as the sole
`changes` entry. Without `--pack` it creates/returns `<root>/scratch/<n>/`.
Neither choice returns the snapshot interpreter.
Venv launchers are relocatable and Unix interpreter symlinks are relative to the
environment's snapshot, so the manager's same-volume `pyvenv.cfg` home rewrite
does not leave an interpreter link pointing to the old environment path.

Python callers use `GenerationContext(generation, generation_python, constraints,
variant, worker_protocol, wheel_store, uv_cache, own_environment_size, uv="uv",
in_process_packs=())`,
`preflight_generation(context, *, source_generation=None, locks=())`,
`rebuild_generation(context, plans)` and `doctor_generation(context)`.

An own environment uses a separately installed base of its required variant,
created by the environment manager rather than layered on the conflicting engine.
That base includes its own `dinkster-workers` distribution. The same adapter
consumes the lock over that base. Both local and remote worker sessions verify
the `protocol` integer in the worker hello before adopting its declarations, so
separately shipped workers cannot assume their engine's `workerProtocol`.
