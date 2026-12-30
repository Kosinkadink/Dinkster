# Private Home directory connection

Remote access defaults off. Signing in to an installation does not enable it.
Home records an explicit local choice independently of installation accounts;
recording consent does not sign in, enroll a machine or start a connection.
Account-free local operation remains available with consent off or revoked.

The running Home answers these operator-audience routes on its existing listener:

| Method | Path | Body | Result |
| --- | --- | --- | --- |
| GET | `/supervisor/remote-access` | none | Current consent |
| POST | `/supervisor/remote-access` | `{"enabled":true}` | Enable consent |
| POST | `/supervisor/remote-access` | `{"enabled":false}` | Revoke consent |

Only a loopback socket peer may read or change consent. Home checks the peer
before decoding the request, ignores forwarded peer headers, and retains its
Host and browser-Origin checks. Allowed origins do not bypass the peer check.
This is the existing trusted-local-machine boundary, not authentication of an
individual OS user. Do not put a remote-facing reverse proxy in front of it:
a loopback proxy would make its remote callers appear local.

Direct CLI commands use the same running Home and HTTP boundary:

```
dinkster remote-access status
dinkster remote-access enable
dinkster remote-access revoke
```

The CLI finds Home through `$DINKSTER_HOME/home.json`. It does not start a Home
or edit consent offline. Home need not have an engine running. Enabling consent
alone adds no listener, public port or cloud request. Revoking an enrolled Home
also asks identity to revoke its directory credential.

Answers contain `enabled`, `revision`, and `connection`. Until enrollment,
`connection` is `"not-configured"`. A fresh Home has
`enabled:false` and `revision:null`. Choices persist in the private
`$DINKSTER_HOME/remote-access.json` through atomic durable publication under a
native writer lock. Repeating the same choice preserves its revision. Changing
the choice creates a fresh revision; revoke followed by enable never revives an
old revision. Unreadable consent returns 503 and fails authorization closed;
explicit revoke can replace malformed state with a disabled choice.

The Home folder, not the process's changing `homeId`, owns this choice. Engine
restarts, opening or adding installations, and project installation selections
do not change it. Separate Home folders have independent choices. No account
credentials, machine proof, installation policy or project metadata are changed.
Consent grants no software installation, machine administration, Library access
or spending authority, and never widens existing machine-policy grants.

## Enrollment is explicit and account-bound

Sign in with the existing native account command and an approved machine client
(`machines:manage`). Select the isolated identity environment with the existing
`DINKSTER_SERVICES` and service-address environment variables, then run:

```
dinkster remote-access enable
dinkster remote-access enroll --root /path/to/signed-in-install --name "My Home"
dinkster remote-access list --root /path/to/signed-in-install
```

Enrollment uses the running Home's loopback-only
`POST /supervisor/remote-enrollment`. It captures the consent revision, identity
origin and verified account. Its private credential and enrollment id persist
in `$DINKSTER_HOME/remote-enrollment.json` before the issuer request, so retrying
an ambiguous enrollment does not create another directory entry. Switching
accounts requires revocation first. The credential grants presence, its own
revocation and access to this Home's mailbox when enabled. It is not an
account login, engine token or spending grant.
Account login material goes only to the configured identity service.

Home owns outbound presence across engine and installation changes and process
restarts. It contacts the configured issuer every 15 seconds without redirects
or an inbound listener. Discovery returns active enrollments owned by the caller
and, in QA, Homes explicitly shared with that account;
an entry becomes offline after 45 seconds without presence. Identity checks the
source machine sign-in family, account, client and QA invitation on each pulse.
Revoking that sign-in or the enrollment denies further presence.

Local revocation invalidates the captured consent immediately. Home retains a
revocation-only credential until identity acknowledges deletion, including
across offline restarts; it never reconnects the revoked revision. Status shows
`revoking` while that acknowledgment is pending. An interrupted enrollment that
never reached identity also remains pending rather than silently discarding an
ambiguous credential. No new enrollment replaces an unresolved one.

## Owner workflow listing

This requires an Identity operator to enable `DINKSTER_OWNED_HOME_READS` and
approve a machine client. Use the production service preset with that explicit
`DINKSTER_ACCOUNT_MACHINE_CLIENT_ID` on both installations. Start the enrolled
Home with `DINKSTER_HOME_RUN_ROOT` set to the absolute installation root,
runtime offline, a loopback listener and no other authentication. Sign in
with machine permission on both installations as the same owner.

On Home, `dinkster remote-access allow-workflows --root ROOT --project ID
--uid UID` permits listing one project's local saved workflows. The choice
replaces the previous one and survives restart for this enrollment only.
On the other installation, use `dinkster remote-access workflows --root ROOT
--home HOME_ID --project ID --uid UID` with its own sign-in root. The reply
contains only the project UID and workflow IDs, names and revisions. Lists
over 100 entries or the mailbox size limit fail rather than truncate.
No graph, files, run permission or teammate access are included.

On Home, `dinkster remote-access withdraw-workflows --root ROOT` removes the
permission even offline. `revoke` ends the entire enrollment.

## Development relay

Directory status reports `execution:false`. Enrollment alone never grants
access to projects or jobs. Managed startup defaults to no relay.

For a dedicated QA installation only, set `DINKSTER_HOME_RUN_ROOT` to the
absolute installation root before starting Home with runtime offline and the
configured QA Identity. Use a fresh loopback engine without other authentication.
This engine requires relay authentication and disables secret execution. Install
the trusted offline node implementations in that generation before starting it.
Give the dedicated engine exactly one writable folder and assign it as the
project output. Home checks the startup grant against live settings and project
membership before submission and again before dispatch. Restart the engine
after changing the writable grant.

With `DINKSTER_SERVICES=qa`, the registered machine client is selected only for
the hosted QA Identity issuer. Custom Identity issuers and production do not
inherit that client. `DINKSTER_ACCOUNT_MACHINE_CLIENT_ID` explicitly overrides
the selection, including an empty value to disable it. With a machine client
selected, the main loopback Home accepts same-origin
`POST /api/account/home-setup`. Open
the dedicated installation's main engine first. Its setup window requires a
fresh machine sign-in without gateway permission. The session is in memory,
separate from the editor. It cannot read workflow documents, files or jobs.

Enable and enroll Home, allow one project, then review a saved revision's node
types, ordered targets and sole output folder ID. The setup window requests
the challenge itself. Approval expires on a relay reconnect or a selection
change. Share only with an existing QA teammate. Signing out closes setup;
use unshare to remove a teammate, withdraw-run to stop project access or
revoke to disable Home. The latter two work locally without Identity.

After enrollment, sign in as the enrolled owner on the selected installation.
Use `dinkster remote-access` with these commands on Home:

1. `allow-project --root ROOT --project ID --uid UID` enables discovery for
   one project, replacing the previous approval. Refresh the remote picker.
2. `pending-run --root ROOT` shows the requesting grant, owner, enrollment,
   Home and selection. Check them before using the challenge.
3. `approve-run --root ROOT --challenge CHALLENGE --uid UID --record RECORD
   --revision REVISION --node TYPE --target ID` pins the saved content digest.
   Repeat `--node` for each trusted offline type and `--target` in run order.
   Refresh the picker again. Reconnection requires a fresh challenge.
4. `withdraw-run --root ROOT` stops project discovery and execution even
   offline. Use `revoke` to end enrollment as well.

An isolated test host can compose `DevelopmentHomeRuns` with an offline engine,
a loopback Identity mailbox and explicit owner grants. Home polls outbound and
checks the stored enrollment, consent revision, selected installation and
project permissions. Replacing an enrollment or withdrawing consent invalidates
the relay even before Identity acknowledges revocation.

The signed-in Desktop bridge can list authorized projects and inspect a
Home-selected root graph. Inspection receives labels, positions and links only.
It never grants execution or opens the original in an editor.

For execution the Home operator must separately call `DevelopmentWorkflow.select_run`
with the verified grant, local record ID, ordered targets and a Home-local v1
auth file. The enrolled human needs `assets:read`, `jobs:read` and `jobs:submit`
on the exact project UID. Use a dedicated offline engine with secret execution
disabled. The host must pin `offline_nodes` to trusted local implementations.
Home accepts only plain root nodes with scalar inputs and direct links matching
the saved record. Subgraphs, custom lowering and additional node fields are
unsupported. Admission and dispatch both check the live selection and grants.

Desktop receives job keys and state on submission. The signed-in owner can
look up a lost admission response without repeating the submission. After
rechecking access, completed lookups can include registry-approved scalar
values from the selected targets (up to 7168 JSON bytes total). A virtual file
reference is text only. File bytes and the saved workflow stay on Home.
The durable QA relay receives the record and revision with an opaque run
handle. Home compiles the saved graph locally. This is not production hosting.

## One saved workflow for a QA teammate

Use `DINKSTER_SERVICES=qa` and a QA relay host configured for `/homes`, not
the development mailbox. Normal startup does not host runs. The operator must
select a record for the owner's sign-in as above. Both people must already be
admitted to QA and belong to the same team. No command sends an invitation.

Each person uses their own signed-in installation for `ROOT`. Get `HOME_ID`
from `dinkster remote-access list --root ROOT`. The owner checks the selection
and grants one teammate access to that revision and its small inline results:

```
dinkster remote-access selected --root ROOT --home HOME_ID
dinkster remote-access share --root ROOT --home HOME_ID --record RECORD --team TEAM_ID --email EMAIL
dinkster remote-access shares --root ROOT --home HOME_ID
```

The native Desktop bridge lists shared workflows only as run destinations,
never as projects to open. It accepts job keys without a graph or targets
and returns small scalar outputs on authorized completed job lookups.

From the CLI the teammate lists Homes, checks the selection and runs the saved workflow
without supplying a graph. If submission is interrupted, check the printed job
ID instead of submitting again. Use the same sign-in for lookup.

```
dinkster remote-access selected --root ROOT --home HOME_ID
dinkster remote-access run-shared --root ROOT --home HOME_ID --record RECORD
dinkster remote-access shared-result --root ROOT --home HOME_ID --job JOB_ID
```

Only the caller's own job state and registry-approved inline target values
(up to 7168 JSON bytes total) return through Identity. Files and media stay on
Home. No project browsing, personal secrets, paid calls or machine trust are
granted. The owner removes access with `dinkster remote-access unshare --root
ROOT --home HOME_ID --share-id SHARE_ID`. Removal blocks queued dispatch and
further reads; it cannot recall results or stop work already dispatched.
Leaving the team deletes access. Reselecting the workflow requires a new share.

## Lend compute instead of sharing a saved workflow (QA)

On the dedicated Home, sign in as the enrolled owner, open the installation
and choose an existing teammate. Use `shares` to find the team ID. A teammate
can have one grant per Home. Remove any previous share before changing it.

```
dinkster remote-access share-compute --root ROOT --home HOME_ID --team TEAM_ID --email EMAIL --node TYPE --node OTHER_TYPE
```

Only approve trusted, offline nodes. The teammate controls their numeric and
pixel inputs and can consume resources on this installation. The owner can see
those inputs. Identity temporarily holds the encrypted requests and replies;
each must fit in 8 MiB including JSON and base64. The two machines need matching
node interfaces. Files, models, credentials and paid services cannot be sent.

Keep the borrower's clock within one minute of Identity. A compute call uses
a timestamped UUIDv7 and can start only within that window. Its reply remains
available for up to five minutes. Identity clears payloads on acknowledgment
or expiry and keeps the key for two more minutes before cleanup. Saved workflow
submission keys remain durable.

To lend a model already indexed on this installation, approve both its loader
and its consumer with `--node` and add `--model-digest blake3:...` for each
exact file. Without a digest no model is approved. The workflow must select
the same digest, not just a filename. A loader with one model input and one
resident output runs alongside its consumer on the lending Home. The Home
checks its default project's model folders, license permissions and actual
file contents. Missing or changed files fail without download or staging.

The teammate signs in on their own ordinary QA installation, opens their local
project and picks the shared worker in the Run menu. Select one worker for all
compute nodes. Save nodes write locally. The job, project and history stay on
the teammate's machine. An unavailable worker fails the run without fallback.

Use `unshare` as above to revoke access and remove the listing. If offline,
run `dinkster remote-access withdraw-compute --root ROOT --share-id SHARE_ID`
to withdraw local approval immediately, then unshare when online. A changed
Home selection or installed generation also invalidates local approval.
