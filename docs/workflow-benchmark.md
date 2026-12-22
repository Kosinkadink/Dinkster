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
and the ComfyUI spread, `(max - min) / median`. It states no verdict.

## Limits

- The runner contains its server in a POSIX session and does not start on
  Windows.
- Timings are client wall intervals of whole jobs, resolved to the polling
  interval and including output saving. Sampling steps are not timed.
- Memory evidence is sampled tree RSS and device-used bytes. Swap is not
  sampled.
- Nothing limits device memory. Apply the same external limit to both systems
  and record it beside the reports.
- Artifacts are hashed before every server start, which reads them into the
  page cache when RAM allows; a cold run is a fresh server, not a cold disk.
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
