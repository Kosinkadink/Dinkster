# Home remote-access consent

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
or edit consent offline. Home need not have an engine running. No listener,
public port, cloud request or provider call is added by these commands.

Answers contain `enabled`, `revision`, and `connection`. `connection` is always
`"not-configured"`: enabled consent is not connected access. A fresh Home has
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

## Outbound connection integration

`Home.remote_access` is the consent owner for the future Home-level outbound
connection lifecycle. `RemoteAccessConsent.permits(revision)` rereads durable
state and refuses old, disabled, missing or unreadable consent, including after
another Home instance revokes it. It does not authorize an existing worker
service or change installation-level `AccountMachineProver` behavior.

The connector must be owned by Home startup/shutdown, not engine open/restart.
It must capture an enabled revision and check it before connect, reconnect and
each remote admission, intersecting authenticated identity and existing machine
policy with separate execution and Library grants. It must serialize admission
with local revocation, close the active transport, cancel connection tasks and
discard connection credentials when that revision is revoked or replaced.
Startup must reread consent before restoring any connection. Revocation cannot
wait for machine assertions to expire. Transport cancellation and identity
enrollment are remaining connector work; this API does not claim to implement
them or a relay.
