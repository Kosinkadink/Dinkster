"""Private single-job replay server. Controls install no queue observers."""

import json
import sys
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from dinkster_server.queue import JobQueue
from dinkster_store.primitives import atomic_write
from dinkster_values import EncodedPayload, iter_value_tree

from dinkster import serve


def observe(records):
    owners = JobQueue._settle_result_owners
    finish = JobQueue._finish
    init = JobQueue.__init__
    materialize = EncodedPayload.materialize_async

    async def measure(self, job, result):
        record = records.setdefault(job.run_id, {})
        outputs = record["outputs"] = {}
        payloads = {}
        for node, values in result.outputs.items():
            outputs[node] = {}
            for name, value in values.items():
                leaves = []
                outputs[node][name] = dict(type=value.type_id, cache="not_checked", leaves=leaves)
                for leaf in iter_value_tree(value):
                    payload = leaf.payload
                    if isinstance(payload, EncodedPayload):
                        info = dict(
                            type=leaf.type_id,
                            transport=payload.transport,
                            deferred=payload.is_deferred_unmaterialized,
                            calls=[],
                        )
                        leaves.append(info)
                        payloads[id(payload)] = info

        # Observe the queue's own lookup, never issue a second cache read or fetch.
        key_for = self._result_cache_key
        cache = self._engine.cache
        get = cache.get
        pending = {}

        def key_for_node(run_id, node):
            key = key_for(run_id, node)
            if key is None:
                for entry in outputs[node].values():
                    entry["cache"] = "no_key"
            else:
                pending[key] = node
            return key

        async def lookup(key):
            held = await get(key)
            if key in pending:
                node = pending.pop(key)
                for name, value in result.outputs[node].items():
                    cached = held.get(name) if held is not None else None
                    outputs[node][name]["cache"] = (
                        "miss"
                        if cached is None
                        else "hit"
                        if cached.fingerprint == value.fingerprint
                        else "fingerprint_mismatch"
                    )
            return held

        async def read(payload, *args, **kwargs):
            deferred = payload.is_deferred_unmaterialized
            start = perf_counter_ns()
            data = await materialize(payload, *args, **kwargs)
            elapsed = perf_counter_ns() - start
            if id(payload) in payloads:
                payloads[id(payload)]["calls"].append(
                    dict(deferred=deferred, bytes=len(data), elapsed_ns=elapsed)
                )
            return data

        with (
            patch.object(self, "_result_cache_key", key_for_node),
            patch.object(cache, "get", lookup),
            patch.object(EncodedPayload, "materialize_async", read),
        ):
            start = perf_counter_ns()
            settled = await owners(self, job, result)
            record["owners_ns"] = perf_counter_ns() - start
            return settled

    def timed(callback, field):
        async def call(job, *args):
            start = perf_counter_ns()
            result = await callback(job, *args)
            records.setdefault(job.run_id, {})[field] = perf_counter_ns() - start
            return result

        return call

    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self._complete_result is not None:
            self._complete_result = timed(self._complete_result, "complete_ns")
        if self._settle_job is not None:
            self._settle_job = timed(self._settle_job, "settle_ns")

    def terminal(self, job, *args, **kwargs):
        # finishedAt is stamped inside _finish before persistence and notification.
        start = perf_counter_ns()
        finish(self, job, *args, **kwargs)
        records.setdefault(job.run_id, {})["finish_ns"] = perf_counter_ns() - start

    JobQueue.__init__ = setup
    JobQueue._settle_result_owners = measure
    JobQueue._finish = terminal


if __name__ == "__main__":
    out = Path.cwd()
    original = serve._serve
    records = {}
    if out.name == "observed":
        observe(records)

    def launch(args, *a, **kw):
        manifest = out.parent / "pack/dinkster-pack.toml"
        assert args.pack in ([manifest.parent], [manifest])
        args.pack = [
            serve.PackSpec(
                manifest=manifest,
                trust_reserved=True,
                worker_group="dinkster-first-party",
                group_manifests=(manifest,),
                group_parts=(None,),
            )
        ]
        return original(args, *a, **kw)

    serve._serve = launch
    try:
        serve.main()
    finally:
        atomic_write(out / "phases.json", json.dumps(records))
        atomic_write(
            out / "host.json",
            json.dumps(
                {
                    k: v.__file__
                    for k, v in sys.modules.items()
                    if k.startswith("dinkster") and getattr(v, "__file__", None)
                }
            ),
        )
