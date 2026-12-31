## Remote nodes

- Home has an [opt-in private directory connection](../home-remote-access.md).
  Consent defaults off and persists once per Home across installation changes
  and restarts. Sign-in does not enable it. Explicit enrollment adds outbound
  account-bound presence and discovery. Remote execution remains disabled;
  enrollment grants no machine, Library, installation or spending authority.
- Default-installed `dinkster.remote.*` nodes are discovered from the Dinkster
  catalog and execute through its authenticated job gateway. Asset inputs,
  progress, previews, cancellation, and verified asset outputs are supported.
  With a matching gateway environment document, the last valid public catalog
  remains available during catalog outages. A missing or mismatched environment
  document disables remote nodes, including cached nodes. Live catalog epoch
  changes replace the remote node surface atomically; startup uses live remote
  discovery rather than precomputed pack schemas.
- The default remote pack requests its supported schema wire and uses the
  current session bearer for catalog discovery. Authenticated schemas stay
  memory-only; public cache is isolated by catalog endpoint. Session changes
  clear prior schemas, and signed-in policy changes can reload nodes without
  changing the public catalog epoch.
- The initial catalog provides `dinkster.remote.nanobanana.image` for image
  generation and editing and `dinkster.remote.seedance.video` for Seedance 2.5
  text-to-video and first-frame image-to-video.
- The installed trusted remote adapter carries versioned `partner` metadata
  from the same Gateway snapshot as its schemas over the worker announcement.
  The host verifies installed provenance, the catalog transport capability and
  the exact published schema signature. The metadata declares
  generation behavior, selectors, presence-only inputs, native IMAGE/MASK asset
  sockets, estimate units and optional limits, exclusions, single-input
  requirements and selector overrides. Rule names and values must match the
  declared sockets and selector choices. Native sockets also require the installed PNG
  encoder capability. Missing or invalid metadata grants no Personal-run
  admission or native conversion. `/api/nodes` publishes validated `partner`
  and `nativeAssetInputs` entries without changing node schemas or signatures.
  Catalog reloads pin the new policy with the new execution runtime; admitted
  jobs retain their original policy. New catalog models need no engine update.
- The personal paid-run host reuses the latest successful available output of
  catalog-declared generation nodes when their effective inputs are unchanged.
  Reuse stays within the same engine session, account, payer, project and node.
  Node-level `generatePolicy: "everyRun"` requests fresh generation; omission
  means When inputs change. This graph field is not a provider input or pricing
  selector. Explicit retries generate again, and concurrent paid misses never
  coalesce. Legacy and other nodes keep their existing behavior. Reuse still
  requires current admission and consent, but sends no paid generation request.
- `GET /api/nodes/estimate` accepts `nodeType`, `schemaVersion`, `settings` and
  `providedInputs`. The last two are bounded JSON object strings containing
  only catalog-declared selectors and boolean input-presence values. It reads
  an advisory per-generation retail estimate for an installed remote node.
  The anonymous Gateway `/v1/node-estimates` request uses the same fields, and
  the response must echo both parsed objects exactly. Admission pins all
  declared selectors and refuses selectors that require execution before they
  can be approved. Invocation binding independently checks selectors and
  presence against the approved plan.
  Each read checks the selected gateway environment and fetches current data
  without forwarding credentials, prompts, assets or jobs. The response uses
  `amountUc` as a decimal string (100,000,000 uc per dollar), or `null` with
  `unavailableReason`; unavailable data never means free. Responses are
  `no-store`. Rates stay outside node schemas, signatures and saved workflows.
  Offline runtimes do not contact the gateway. Execution still requires its
  independent authenticated quote and admission checks.
- Engine serving resolves account, catalog, gateway and gateway-audience defaults
  from one production/QA service-address table. Production is the default for
  both release channels. `--services qa` or `DINKSTER_SERVICES=qa` selects QA for
  the process only; the flag takes precedence, and other values refuse startup.
  Service selection does not change project metadata. The startup log and
  `/api/nodes` header report `services.name`, `services.identityBase`, and
  `services.gatewayBase`. QA partner execution defaults to fake; an operator can
  select real with `--remote-partner-mode real` or
  `DINKSTER_REMOTE_PARTNER_MODE=real`. The flag takes precedence. Production
  requires real mode. The engine pins this process-local selection before
  signing restricted partner requests; nodes cannot override it. The selection
  also reaches the legacy remote pack without changing project metadata.
  `DINKSTER_REMOTE_FAKE_OUTCOME` remains a process-local legacy remote-pack input.
  This mode selection does not enable the opt-in personal consent handoff.
  Explicit
  `--remote-catalog-base` and `--remote-gateway-base` values (or their
  `DINKSTER_REMOTE_*_BASE` variables) remain custom overrides; an explicitly empty
  catalog base disables discovery. Without a separate gateway override, a custom
  catalog also supplies the job endpoint. Default-pack doctor and catalog
  preparation keep remote discovery disabled by default. An explicit
  `DINKSTER_SERVICES` selection supplies its hosted endpoints; an explicit empty
  catalog still disables discovery.
- `dinkster account login` opens native PKCE consent in the system browser;
  `account projects` lists accessible projects. `account link-project UUID` and
  `account unlink-project` require `--library-root PATH --project ID --revision N`
  to save a link on an existing library project; `account logout` revokes this
  install's session at identity when reachable and removes its local credentials. There is no install-wide project selection or
  manual bearer refresh command; active runs renew their own credentials. The
  identity service must support the `projects:gateway` consent scope and project
  discovery/mint routes.
- The operator-only [account API](../account-api.md) reports sign-in status and
  consented name/email fields, starts or cancels native sign-in from a
  same-machine browser, and signs this install out without exposing credentials.
  Remote browsers must start sign-in on the engine's machine; the loopback
  callback is not a remote browser bridge.
- Account commands accept `--root` for the install and explicit custom service
  bases. Credentials are kept outside projects, isolated by install path and
  identity/catalog/gateway/audience. OAuth secrets are separate from the
  gateway-only token file. Remote workers never receive OAuth refresh secrets.
- Account-backed serving mints and refreshes a separate gateway token for each
  run's linked library project. Unlinked projects have no account-backed remote
  authority, and active runs cannot change their account project. Catalogs and
  downloads are anonymous. Explicit `--remote-auth-token-file` overrides keep
  their separate token-file behavior. Managed snapshots use their environment
  root; direct serving accepts `--account-root` (`DINKSTER_ACCOUNT_ROOT`) and
  `--account-identity-base` (`DINKSTER_ACCOUNT_IDENTITY_BASE`) for custom services.
  Sandboxed account-backed workers see only the read-only run-token directory,
  not OAuth sessions or legacy install tokens. Run files are removed on terminal
  settlement or sign-out. Explicit token-file replacement and removal also reach
  sandboxed workers without a restart, exposing neighboring files, or falling
  back to the account; the source is checked every second.
  A failed or ambiguous OAuth refresh requires sign-in again;
  no refresh exchange is automatically replayed.
