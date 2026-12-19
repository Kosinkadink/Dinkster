# Single-job multi-GPU architecture

The optional pack workgroup protocol uses one isolated worker process per selected
CUDA device. It is separate from whole-job replicas: replicas improve queue
throughput, while a single-job workgroup coordinates one graph execution across
all of its ranks.

## Device and process boundary

The user supplies an ordered list of logical CUDA indices. Indices are relative
to `CUDA_VISIBLE_DEVICES`; Dinkster never discovers or adds devices outside that
list. Each worker receives one visible device and owns its model residency,
CUDA state, and attention route.

The parent uses the workgroup protocol as the control plane:

```text
engine -> prepare/admit/commit -> all ranks
engine -> run sampling unit     -> all ranks
ranks  -> unit result/failure   -> engine
engine -> cancel/release        -> all ranks
```

Each pack must declare a workgroup handler and negotiate the v2 data plane
on every rank. Otherwise the engine refuses the invocation before sampling.
The handler owns tensor exchange and the implementation of the selected mode.
First-party sampling packs do not supply this handler. Their MultiGPUWorkUnits
hint operates inside a worker that can see multiple devices.

## Attention attachment

The worker resolves named functions through upstream's attention registry
without changing its default selection. At a sampling boundary, Dinkster clones
the resident `ModelPatcher` and attaches the invocation's optimized-attention
callable to the clone. The resident model is never mutated.

This attachment applies to direct KSampler execution and to imported
`BasicGuider` graphs that feed `SamplerCustomAdvanced`. Choosing an attention
function does not distribute the model.

## Mode and admission

Serve exposes:

```text
--single-job-multi-gpu-devices 0,1[,2...]
--single-job-multi-gpu-mode auto|guidance|sequence
```

These options configure ranks. They do not install a sampling implementation.

The startup list is an allowlist and capacity boundary. Native and
Comfy-compatible job submission may include a run-scoped selection:

```json
{"singleJobMultiGpu":{"cudaIndices":[1,3],"mode":"sequence"}}
```

The pool maps the ordered host indices to local ranks 0 through N-1 before the
worker boundary. Only those workers join the workgroup. The host selection is
never serialized to a rank; rank invocations carry only their local rank,
world size, and resolved mode. Mode and ordered indices partition execution
cache identity and rank-local resident-resource mappings.

Select at least two unique, nonnegative device indices.
Single-job devices and whole-job replica devices are mutually exclusive so one
serve process cannot create hidden overlapping residency.

## Numerical acceptance

An enabled graph and environment must be compared with stock ComfyUI at the
fork's recorded upstream commit using the same graph, artifacts, seed, sampler,
scheduler, steps, torch runtime, and GPU. Acceptance compares decoded output
bytes, not only successful execution. Provider versions, rank order, device
architecture, and the attention route are part of the evidence.

The supported combinations and accepted evidence are listed in
`docs/supported/standalone-native-generation.md`.
