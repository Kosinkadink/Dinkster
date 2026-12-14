# Supervisor tools previews

`release-tools.yml` publishes declaration previews only on pushed tags named
`tools-node-declaration-preview-VERSION`. The tagged commit must be reachable
from `origin/feature/node-declaration`. Feature-branch pushes and pull requests
never publish previews. Main publication and stable release calls are unchanged.

VERSION is the supervisor's existing next-patch development version
`X.Y.(Z+1).devN`, with `N = git rev-list --count HEAD`, followed by the PEP 440
local identifier `+node.declaration.COMMIT` using the full source commit SHA.
The local identifier cannot collide with main's public development versions,
even if commit counts coincide. Publication refuses a preview that does not
sort after every public version in the published tools index. For example, a
source count of 1462 on supervisor 0.0.15 produces
`0.0.16.dev1462+node.declaration.<full-source-sha>`.

The wheel metadata, wheel provenance and tools manifest use this same version;
the tools manifest names the exact tagged source commit. Native ZIPs, the
manifest and SHA256SUMS use the existing verified GitHub release and object-store
publication route. The dated tools label uses the public part of the version
and the manifest hash, as for main. Preview publication updates the tools index
but never reads, signs or changes a channel. Selection requires an explicit
Desktop or environment pin.
