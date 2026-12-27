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
accounts requires revocation first. The credential grants presence and its own
revocation only; it is not an account login, engine token or spending grant.
Account login material goes only to the configured identity service.

Home owns outbound presence across engine and installation changes and process
restarts. It contacts the configured issuer every 15 seconds without redirects
or an inbound listener. Discovery returns only the caller's active enrollments;
an entry becomes offline after 45 seconds without presence. Identity checks the
source machine sign-in family, account, client and QA invitation on each pulse.
Revoking that sign-in or the enrollment denies further presence.

Local revocation invalidates the captured consent immediately. Home retains a
revocation-only credential until identity acknowledges deletion, including
across offline restarts; it never reconnects the revoked revision. Status shows
`revoking` while that acknowledgment is pending. An interrupted enrollment that
never reached identity also remains pending rather than silently discarding an
ambiguous credential. No new enrollment replaces an unresolved one.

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

Desktop uses a separate opaque run choice, receives only job keys and state,
and can look up a lost admission response without repeating the submission.
The durable QA relay receives the record and revision with an opaque run
handle. Home compiles the saved graph locally. This is not production hosting.
