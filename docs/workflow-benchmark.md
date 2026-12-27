# Workflow benchmark invocation

Run the transcript benchmark from the Dinkster repository root with the
checkout's own project interpreter. The benchmark interpreter and the server
interpreter have different responsibilities: the project interpreter imports
the tracked harness and `psutil`, while `--server-python` starts the prepared
serving runtime.

Record the resolved commands before claiming a GPU. Use a new output path for
every invocation; the benchmark intentionally refuses an existing output
directory.

```bash
repo=/work/Dinkster
python="$repo/.venv/bin/python"
server_python=/models/runtime/dinkster/bin/python
evidence=/evidence/workflow-row
workflow=/evidence/inputs/workflow.json
provenance=/evidence/inputs/workflow.provenance.json
native_jobs=/evidence/inputs/native-jobs.json
artifacts=/evidence/inputs/artifacts.json
reference_root=/work/ComfyUI
reference_commit=FULL_COMFYUI_COMMIT
gpu_uuid=GPU-UUID

cd "$repo"
PYTHONPATH="$repo" "$python" -c "import tools.workflow_benchmark, psutil"
uv run dinkster-pack prepare-catalogs --defaults

PYTHONPATH="$repo" "$python" tools/workflow_benchmark_transcript.py \
  --workflow "$workflow" \
  --workflow-provenance "$provenance" \
  --native-jobs "$native_jobs" \
  --artifacts "$artifacts" \
  --repo "$repo" \
  --server-python "$server_python" \
  --reference-root "$reference_root" \
  --reference-commit "$reference_commit" \
  --output "$evidence" \
  --family minimax_h3 \
  --seed-input NODE.INPUT \
  --seed SEED \
  --warm-runs 0 \
  --port PORT \
  --gpu-uuid "$gpu_uuid"
```

The import preflight must pass under the exact interpreter, working directory,
and `PYTHONPATH` used for the benchmark. Do not substitute the serving runtime
interpreter for the harness interpreter. Retain `http-transcript.jsonl`, the
report, server log, terminal history or journal, output files, and cleanup
record for each row. Use a distinct port and output directory for sequential
rows.

The benchmark does not grant a GPU claim. Hold the host's normal GPU lock
around physical runs and verify the server process, port, and lock are released
afterward. `--warm-runs 0` produces one cold run and no warm summary.

## Managed installations

The `--server-python` route above starts `dinkster.serve` from a checkout. To
measure an installation built by the supervisor instead, run the benchmark
module directly and name the installation. This is the route that also runs on
Windows:

```bash
cd "$harness"   # checkout that holds tools/, clean
"$python" -B -m tools.workflow_benchmark dinkster \
  --installation "$root/i" \
  --supervisor-python "$supervisor_python" \
  --isolated-root "$root" \
  --repo "$engine_checkout" \
  --workflow "$workflow" --workflow-provenance "$provenance" \
  --native-jobs "$native_jobs" --artifacts "$artifacts" \
  --reference-root "$reference_root" --reference-commit "$reference_commit" \
  --seed-input NODE.INPUT --seed SEED --changed-text "$changed_text" --warm-runs 1 \
  --step-progress NODE_ID=STEPS \
  --gpu-uuid "$gpu_uuid" --sampled-memory-only \
  --port PORT --output "$evidence"
```

`python -m tools.workflow_benchmark comfyui` takes the same workload arguments
with `--server-python` and without the three installation arguments and
`--native-jobs`. The harness interpreter needs `psutil` and `dinkster_graph`;
the installation's own snapshot interpreter has both.

The benchmark starts the installation's engine with the supervisor's `start`
command, owns the supervisor and every process under it, and stops it with
`stop`. It changes nothing in the installation: it stages no files, registers no
mounts and installs no observer.

- `--repo` is the clean engine checkout the active snapshot was built from. The
  snapshot's build record must name that commit, not dirty and not live. The
  record's pack and library sources are retained in the report.
- `--port` is the port the installation already listens on.
- Register mounts before the run. Every artifact in the manifest must lie inside
  a mount. Every mount must lie inside `--isolated-root`, except a read-only
  mount that holds an artifact.
- `DINKSTER_HOME` and the account's home directories (`HOME`, or `USERPROFILE`,
  `APPDATA` and `LOCALAPPDATA` on Windows) must point inside `--isolated-root`.
  The engine grants the account's default model folders as writable mounts when
  it starts, so a run with the real home is refused before anything starts.
- Outputs are copied from the files the job history publishes, so the save node
  may write to any mount.
- The first job of a report must execute every node. A report whose cold job
  reuses a cached result fails.
- With `--gpu-uuid`, add `--sampled-memory-only` on both systems. The allocator
  observer is installed into a server interpreter and is not available for an
  installation; reports then carry sampled device memory and no allocator peaks.
- The engine accepts a job only after it has indexed the mounted inputs. The
  benchmark waits for every job to pass the engine's workflow check within
  `--startup-timeout` before it times the first one; raise the timeout for large
  model sets.

## Step timing

`--step-progress NODE_ID=TOTAL` names the source node whose progress counts
sampling steps and the step total it counts to. Each job then records the ticks
of that node and the median time of the steps between them. The first step has
no opening tick, so model load and warm-up are not in the median. Give both
systems the same value; a native export names its own node with `step_node`.

ComfyUI ticks are recorded in-process by the benchmark node pack at every step.
Dinkster ticks are the engine's progress events, read from the run journal while
the job runs, because the engine prunes them when the run ends. The engine
publishes a node's progress at most every 0.1 seconds: when steps are faster
than that, a tick covers several steps and each of them gets the span's mean,
counted in `averaged_steps`. Ticks published between the last poll and the end
of the run can be lost.

## Changed-text jobs

Without `--changed-text`, each warm run changes only the seed, so it reuses the
text encoding cached by the job before it. `--changed-text FILE` makes every
warm run submit new text along with its seed. The file is a JSON list with one
object per warm run; every object maps the same literal text inputs, named
`NODE_ID.INPUT` like seed inputs, to that run's text:

```json
[{"6.text": "a lighthouse in a storm, oil painting"}]
```

The cold run keeps the exported workflow's text, and no two jobs may submit the
same text. Give both systems the same file, seed and warm-run count. ComfyUI
receives the source graph with each job's seed and text, and its history must
echo that graph. Reports record the changed text in the workload, so two reports
compare only when they ran the same text.

## Alternating series

One report per system leaves page-cache, thermal and ordering effects on
whichever ran first. For a matched series, alternate the systems, each
invocation in a fresh server with its own port and output directory and the same
workflow, seed, changed text, artifacts and revisions. `--warm-runs 1` gives one
cold and one changed-text job per invocation, and every Dinkster invocation can
reuse one native export. Summarize the reports afterward:

```bash
PYTHONPATH="$repo" "$python" tools/workflow_benchmark_series.py \
  --dinkster /evidence/dinkster-1/report.json /evidence/dinkster-2/report.json \
  --comfyui /evidence/comfyui-1/report.json /evidence/comfyui-2/report.json \
  --json /evidence/series.json
```

The summary validates every report with its retained files. It refuses reports
that differ in workload, inputs, device, machine or revisions, and reports whose
job clocks overlap or do not alternate. It lists each side's cold and warm
samples in run order with the median, the Dinkster / ComfyUI ratio of medians
and the ComfyUI spread, `(max - min) / median`, for wall time, sampled tree RSS
and, with `--step-progress`, step medians. Host RAM, swap and page-out readings
are listed per report. It states no verdict.

The harness revision is one of the revisions that must match. What a memory
record covers belongs to the harness revision that wrote it, so memory readings
of reports from different harness revisions are not to be set side by side
either.

## Memory pressure guard

Every run reads host paging pressure with each memory sample and stops itself
before it pages the machine. A stop ends the run: the server is shut down, no
further job is submitted, and the report fails with the reason. With a job
outstanding, the sample that passes a limit also kills the processes that
allocate, as Shutdown describes, without waiting for the job poll; the rest of
the shutdown follows at the next poll, within `--poll-interval` or the 10
second request timeout when the server no longer answers.

- No job is submitted unless RAM is below 90% and the commit charge is below
  0.9 of its limit.
- The run stops at once at 98% RAM or a commit charge of 0.95 of its limit.
- It stops after 5 unbroken seconds at 95% RAM, at 256 pages written out per
  second, or at 4096 pages read in per second with RAM at 90%.
- It stops once 16384 pages (64 MiB of 4 KiB pages) have been written out within
  any 300 seconds. This catches bursts too short and too far apart for the
  unbroken rule, across stages and across the jobs of one run. Pages read in do
  not count, so loading model files into free RAM never stops a run.

`--ram-qualified-rolling-limit` is a diagnostic form of the last limit, for
finding out what follows pages written out while RAM is free. With it the
16384 pages stop a run only when RAM reached 90% within the same 300 seconds,
whether before the pages or after them while they still count; 262144 pages
(1 GiB) within 300 seconds stop it whatever RAM read. It also stops the run at
once when a sample reads less than 2 GiB of RAM available, pages written or
not. The other limits and the admission rule are the same. The report records
the rule under `memory.pressure_guard.ram_qualified_rolling` and never
validates, so such a run cannot enter a comparison; file validation replays
the rule the report recorded. The replay below takes the same flag and needs
each sample's `system.available_bytes`. A monitor outside the benchmark that
enforces the plain limit still stops such a run at 16384 pages; give it the
same rule with `PressureGuard(ram_qualified=True)` and pass each sample's
available bytes as the fourth argument of `observe`, which refuses a sample
without them. A driver that builds its own sampler passes
`MemorySampler(..., ram_qualified=True)`.

With the flag the plain limits are followed beside the diagnostic rule and stop
nothing: the report keeps their state under `memory.plain_pressure_guard`, so
it shows whether and when a run without the flag would have stopped.

The first stop of each rule is written to `memory.stops.jsonl`, beside the
samples, in the sampling thread and before the server is halted, so it is on
disk whatever the teardown does to the report; it is handed to the system, not
forced to the disk, so it does not outlast a host reset. A row has `applied`
(false for the plain limits of a diagnostic run), `job_outstanding`,
`rolling_pages_out` at that sample, the guard's state then under `guard`, with
its limits, reason and `epoch_ns`, and the whole sample under `sample`. The
sample is line `guard.samples` of `memory.jsonl`. A run without a stop writes
no such file, and the report names it under `memory.pressure_stops_file` only
when it exists.

The limits are constants in `tools/workflow_benchmark_guard.py`, not options.
Reports record them with the pages written out, the peak rolling volume and the
peak RAM and commit charge under `memory.pressure_guard`, and every sample keeps
its `pressure` reading. File validation replays the samples and fails a report
whose recorded guard state differs. To see where a retained record stops:

```bash
PYTHONPATH="$repo" "$python" tools/workflow_benchmark_guard.py /evidence/dinkster-1/memory.jsonl
```

It prints the guard state and exits 1 when the record stops.

Windows readings come from the PDH counters `Memory\Pages Input/sec`,
`Pages Output/sec`, `Committed Bytes` and `Commit Limit`; pages written out
include mapped-file writes as well as the page file. Elsewhere the rates are
psutil's swap traffic in 4 KiB pages and no commit charge is read. The readings
are host-wide: another process that pages stops the run too. A run that cannot
read them does not start, and a read that fails stops it. The guard starts with
the run, so pages written out by an earlier invocation do not count.
`--job-timeout` remains the only bound on a job that neither finishes nor
builds pressure.

## Shutdown

A run whose jobs have all ended stops its server the supported way: the
supervisor's `stop` for a managed installation, an interrupt for a server the
benchmark started. A run that fails while a job is outstanding, through a guard
stop, a job timeout or any other error, first kills the processes that allocate
memory, without grace, and then runs the same shutdown:

- For a managed installation it kills the owned processes below the engine. At
  startup the supervisor names its own process and its engine's at
  `/supervisor/status`; a run does not start unless the first is the owned
  listener and the second an owned process. The supervisor and that engine are
  never killed this way, so `stop` still answers and cleans up.
- A server the benchmark started has no supervisor to keep and is killed whole.

Nothing outside the owned processes is signalled. The kill loses the job and
whatever its workers held, so point the benchmark only at an installation made
for it.

Reports record this under `shutdown`: `job_outstanding`, `start_epoch_ns` and
the `seconds` until every owned process was gone. After a kill it also has
`halt_epoch_ns` and the `terminated` processes by pid, creation time and name.
Such a report never validates. A guard stop is the first error of its report,
ahead of whatever the kill then made the job poll meet.

A killed process allocates nothing more, but gives its memory back over some
tenths of a second for a few gigabytes. Every sample names the owned processes
still present with their memory, so the first sample after `halt_epoch_ns`
without a `terminated` process shows when they were gone.

An owned process counts as present until its last thread is gone. Linux shows a
process as a zombie once its main thread has exited, while its other threads
still hold its memory and devices; a server holding tens of gigabytes spends
seconds there. Such a process stays in the samples, with no resident memory of
its own, and the shutdown steps keep their deadlines while they wait for it.

Memory sampling runs until the server is gone and takes one sample after it, so
`memory.jsonl` shows what the server gave back. Sampled peaks, swap traffic and
guard readings therefore include the shutdown, and a guard limit passed there
fails the report like one passed during a job.

The inputs are hashed a second time only after that: once the server is
verified gone and the sampler has stopped, and only when nothing has failed.
The read is in no sample and competes with no server for RAM. Until it passes
the report on disk says `all_ok: false`, so an input that changed or went
missing at any time up to then, the shutdown included, a read error, an
interrupt and a killed benchmark all leave a failed report. The run ends when
the benchmark process exits, not when its server does: keep every file the
manifest names, and every hard link to it, in place until then, and start
fixture cleanup only afterward.

## Windows memory attribution

`tools/workflow_benchmark_counters.py` is a standalone companion for Windows. It
imports nothing from the benchmark, needs only the standard library, and runs
from any checkout as its own process. The benchmark does not know about it: its
samples, pressure guard and limits are the same with or without it. Start it
before the runs and name each run's `memory.jsonl`, which must not exist yet:

```console
python tools/workflow_benchmark_counters.py \
  --samples RUN-1/memory.jsonl --samples RUN-2/memory.jsonl \
  --output attribution.jsonl
```

It waits for each samples file, follows it for the run's owned processes, and
goes on to the next when the run's last sample, which names no process, is a
second old. It exits 0 after the last run, and 1 at `--timeout-seconds`. The
output is one JSON row per line, of these kinds:

- `counters`, about every `--interval` (0.2) seconds, from one collection of
  wildcard performance counters. For each process: `private_bytes`,
  `working_set_bytes` and `private_working_set_bytes`, from
  `\Process(*)\Private Bytes`, `Working Set` and `Working Set - Private`. Under
  `gpu`, per adapter the process has memory on: `dedicated_bytes`,
  `shared_bytes` and `committed_bytes`, from `\GPU Process Memory(*)\Dedicated
  Usage`, `Shared Usage` and `Total Committed`; the list is empty when the
  counters were read and have no instance for the process.
- `backing`, at least `--snapshot-interval` (10) seconds apart, from a walk of
  each process's address space and a working-set query of every committed
  page. Per backing it gives `committed_bytes`, `resident_bytes` (pages in the
  process's working set) and `resident_shared_bytes` (resident pages their
  section still backs):
  - `private`: memory the process allocated, backed by the page file. Shared
    resident bytes here are pages of private regions that the system marks
    shareable; they are counted and belong to no file.
  - `mapped_file`: views of files. Its shared resident bytes are backed by the
    files; the rest of its resident bytes are copies the process wrote to,
    backed by the page file.
  - `mapped_section`: views of sections the page file backs.
  - `mapped_unknown`: views the system would not say either of; the error
    codes are counted in `mapping_errors`.
  - `image`: executables and libraries, split like `mapped_file`.
  - `other`: any other region type.
- `engine`, only with `--status-url`, which names the engine's memory status
  on the host, such as `http://127.0.0.1:PORT/memory/status` for a managed
  installation. The companion reads it every `--status-interval` (1) seconds
  and writes a row when the reading changes: under `native_consumers`, per
  device, the bytes of each consumer that accounts for a pack's native pools,
  and nothing else of the status. The engine answers from what each worker
  reported after its latest completed invocation and does not ask the worker,
  so the bytes are not current during an invocation, and they are a consumer's
  sum over its pools on that device, not one pool's. Each row says so in
  `as_of` and `aggregation`. A status that cannot be read, or lists no such
  consumer, gives a row with `unavailable` set and no numbers. The address
  takes no query, so the status is never asked for its item details.
- `summary`, the last row: how the companion ended, each run's row counts and
  largest gap, query and sweep times, and each counter's reads and
  availability.

Rows join to the benchmark's samples by `sample_epoch_ns` and
`sample_monotonic_seconds`, the `epoch_ns` and `monotonic_seconds` of the
sample whose process list the row used, and processes carry that sample's `pid`
and `created`. Before a reading the companion opens each process and compares
its creation time with `created`; the open handle keeps the pid from being
reused until the row is written. `identity` is `verified`, `exited`, `pid
reused`, or `inaccessible` with the error.

Nothing is estimated. A counter the host lacks, or one that gives no reading,
is named under `unavailable` in every row it is missing from, with its values
null. A process that cannot be opened has null counters, and a `status` in
backing rows that says why instead of numbers; a sweep cut short says
`incomplete`. The companion opens processes for query access only, which does
not allow reading their memory, loads nothing into them, and writes no file,
module or directory path: a run is named by the position of its `--samples`
argument and the name of its directory.

A sweep takes time in proportion to the committed pages of the processes, and
counter rows pause while it runs. It asks about a few thousand pages per call,
so no single call into a measured process is long. `sweep_seconds` records each one, and the
next waits at least twenty times as long, so sweeps take at most a twentieth of
the time. `--snapshot-interval 0` writes no backing rows.

## Limits

- A server the benchmark starts is contained in a POSIX session. On Windows, and
  for a managed installation's supervisor on any system, it owns the process
  tree instead: every descendant seen while the root runs. A process that
  detaches before the first sample is not seen.
- The ComfyUI route hard-links artifacts into the output directory and copies
  them when the output is on another volume; keep both on one volume. No staged
  file is read again. A link must be the very file that was hashed, by volume,
  file index, size and modification time, and a copy must have the hashed size
  and come from a file still in that state; anything else stops the run before
  the server starts, as does an input that changed while it was hashed or that
  the system gives no file index. A copy's content is never checked, and the
  server loads it as a second file the file cache may not hold, which the other
  system does not have: the report lists it under `copied_inputs`, and so do
  the comparison and the series summary, so that its cold job is not read as
  matched cache preparation. The `dinkster.serve` checkout route is not
  exercised on Windows.
- Timings are client wall intervals of whole jobs, resolved to the polling
  interval and including output saving. Steps are timed only with
  `--step-progress`, from two different clocks: see Step timing.
- Memory evidence is sampled tree RSS, device-used bytes, and host-wide
  available RAM, swap and paging pressure. The host readings include every other
  process. On Windows every sample also has each owned process's private bytes
  and their sum, `tree_private_bytes`: the tree's share of the host commit
  charge, which RSS does not show, and zero once no owned process is left.
  Other systems record none. Swap traffic is bytes swapped in and out between
  the first and last sample; Windows reports no traffic there, only swap in
  use, and its paging is in the pressure readings instead.
- Allocator peaks and unload residue need the observer, which only the checkout
  route installs.
- Nothing limits device memory. Apply the same external limit to both systems
  and record it beside the reports.
- Artifacts are hashed before every server start, which reads them into the
  page cache when RAM allows; a cold run is a fresh server, not a cold disk.
  Both systems read each input once there. The second hash after the server is
  gone reads them again, and is what catches an input rewritten in place with
  its size and modification time kept after it was first hashed.
- Output files are retained and hashed, not decoded or compared. Digests can
  differ between systems through container metadata alone.

## Native job exports

Dinkster submits to `/api/jobs`. Export the graph and targets through the existing
frontend importer/compiler for every job's seed and text, retaining the request
JSON and the frontend commit. The benchmark does not convert ComfyUI graphs. It
changes only client/job IDs; seed and changed-text inputs must already match in
each compiled graph as literals under the source node and input IDs. Native
integer wire markers are decoded when checking seeds, not rewritten. Acquisition
requests are not accepted; artifact provisioning remains the authenticated local
manifest's responsibility.

`--native-jobs` is a JSON object with `api_sha256` (the source API file digest),
`frontend_commit`, and `jobs` in cold-then-warm order. Each job has `seed`,
`source_graph_sha256` (canonical sorted compact JSON SHA-256 of the source API
graph with that job's seed and text), and `request` (the ordinary native
graph/targets request).

Requests that did not come from the frontend compiler state `origin`, a
description of how they were built, instead of `frontend_commit`. When their
node or input IDs differ from the source graph, `bindings` maps each varied
source input to its native one, for example
`{"noise.noise_seed": "sampler.seed", "cond.prompt": "cond.text"}`, and
`step_node` names the native node for `--step-progress`. Every job's seed and
text must still be literals at the bound inputs; the benchmark checks them and
rewrites nothing.
The workflow provenance file also records `native_jobs_sha256`, the SHA-256 of
the exact export file bytes. Use the same source provenance for both systems;
ComfyUI still receives the source API graph through `/prompt` and needs no native
export argument.

Reports retain the original export and every submitted native request, with
separate source-graph and native-request hashes. File validation checks the export
bytes, requests, successful histories, journal, outputs and memory samples.
Export provenance and seed validation do not establish numerical parity; only
executed comparisons can do that.

The MiniMax H3 comparison runner requires `--native-jobs-root DIR`, containing
`dinkster-pre-generalization/ROW.json` and `dinkster-current/ROW.json` for each
workflow row (for example `t2v--no-lora`). Capture each stack's native export
separately for the prepared two-second, fixed-seed workflow, not the untouched
five-second template. The runner binds each export's exact digest into a retained
per-stack provenance file without changing the shared source provenance or graph.
The same native export validation applies to both Dinkster stacks; the reference
ComfyUI stack does not read these files.
