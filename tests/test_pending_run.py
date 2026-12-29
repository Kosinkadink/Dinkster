"""Pending authority is one-use and cannot outlive its original execution context."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from dinkster_graph import Graph
from dinkster_server.journal import JournalStore
from dinkster_server.queue import Job, JobKey

from dinkster.account import AccountError
from dinkster.pending_run import PendingRunActions, PendingRunContext, PendingRunRequest
from tests.async_scenarios import run_scenario


def test_pending_run_requires_current_bound_authority_and_consumes_once(tmp_path: Path) -> None:
    async def scenario() -> None:
        journal = JournalStore(tmp_path / "pending.sqlite")
        other = JournalStore(tmp_path / "pending.sqlite")
        context = PendingRunContext(
            "requester",
            "original-browser",
            "engine-home",
            "workflow-v7",
            "link-v3",
            "https://identity.example",
            "user",
            "payer",
            7300,
            may_submit=True,
        )
        now = 100.0
        requested: list[PendingRunRequest] = []
        concurrent = False
        arrived = 0
        ready = asyncio.Event()

        def clock() -> float:
            return now

        async def current(job: Job) -> PendingRunContext:
            nonlocal arrived
            if concurrent:
                arrived += 1
                if arrived == 2:
                    ready.set()
                await ready.wait()
            return context

        async def handoff(
            request: PendingRunRequest,
        ) -> tuple[dict[str, object], dict[str, object]]:
            requested.append(request)
            return {"access_token": "not-persisted"}, {"manifest": "not-authority"}

        actions = PendingRunActions(journal, current, handoff, lifetime=20, clock=clock)
        contender = PendingRunActions(other, current, handoff, lifetime=20, clock=clock)

        def job() -> Job:
            return Job(
                JobKey("client", str(uuid4())),
                Graph({}),
                (),
                0,
                uuid4().hex,
                "graph-digest",
                project="project",
                project_uid="project-uid",
                principal_id="requester",
            )

        def binding(item: Job) -> dict[str, str]:
            return {
                "run_id": str(UUID(item.run_id)),
                "project_id": "service-project",
                "engine_public_key": "key",
            }

        def claims(item: Job) -> dict[str, object]:
            return {
                **binding(item),
                "sub": "account",
                "iss": context.issuer,
                "payer_type": "user",
                "payer_id": "payer",
                "max_cost_uc": 7300,
            }

        try:
            original = job()
            await actions.receive(original, binding(original), [])
            # Finishing sign-in is necessary, but is not itself a spending grant.
            with pytest.raises(AccountError):
                await actions.consume(original, claims(original))
            context = replace(context, account_id="account")
            with pytest.raises(AccountError):
                await actions.consume(original, {})
            for field, value in (
                ("requester_id", "other"),
                ("requester_session", "other-tab"),
                ("machine_id", "other-machine"),
                ("workflow_revision", "workflow-v8"),
                ("project_revision", "relinked"),
                ("issuer", "https://other.example"),
                ("payer_id", "other-payer"),
                ("max_cost_uc", 7301),
                ("may_submit", False),
            ):
                saved = context
                context = replace(context, **{field: value})
                with pytest.raises(AccountError):
                    await actions.consume(original, claims(original))
                context = saved
            for field, value in (
                ("sub", "other-account"),
                ("run_id", str(uuid4())),
                ("engine_public_key", "other-key"),
                ("payer_id", "other-payer"),
                ("max_cost_uc", 7301),
            ):
                with pytest.raises(AccountError):
                    await actions.consume(original, {**claims(original), field: value})
            concurrent = True
            results = await asyncio.gather(
                actions.consume(original, claims(original)),
                actions.consume(original, claims(original)),
                return_exceptions=True,
            )
            concurrent = False
            assert arrived == 2
            assert sum(result is None for result in results) == 1
            assert sum(isinstance(result, AccountError) for result in results) == 1
            with pytest.raises(AccountError):
                await contender.consume(original, claims(original))
            with pytest.raises(AccountError):
                await contender.receive(original, binding(original), [])
            with pytest.raises(AccountError):
                await actions.receive(original, binding(original), [])
            actions.finish(original.run_id)
            with pytest.raises(AccountError):
                await actions.consume(original, claims(original))
            assert len(requested) == 1
            assert "not-persisted" not in json.dumps(
                [
                    dict(record.payload)
                    for record in journal.read(
                        "pending-partner-run/" + binding(original)["run_id"]
                    ).records
                ]
            )

            for outcome in ("cancelled", "expired", "account-changed", "interrupted"):
                item = job()
                await actions.receive(item, binding(item), [])
                if outcome == "cancelled":
                    actions.finish(item.run_id)
                elif outcome == "expired":
                    now += 20
                elif outcome == "account-changed":
                    context = replace(context, account_id="other-account")
                else:
                    journal.close()
                    journal = JournalStore(tmp_path / "pending.sqlite")
                    recovered = PendingRunActions(journal, current, handoff, clock=clock)
                    with pytest.raises(AccountError):
                        await recovered.consume(item, claims(item))
                    assert str(UUID(item.run_id)) in recovered.recover_interrupted()
                    assert recovered.recover_interrupted() == ()
                    actions = recovered
                with pytest.raises(AccountError):
                    await actions.consume(item, claims(item))
                with pytest.raises(AccountError):
                    await actions.receive(item, binding(item), [])
                context = replace(context, account_id="account")
        finally:
            journal.close()
            other.close()

    run_scenario(scenario())


def test_personal_consent_pins_verified_payer_without_rewriting_request(tmp_path: Path) -> None:
    async def scenario() -> None:
        journal = JournalStore(tmp_path / "pending.sqlite")
        context = PendingRunContext(
            "requester",
            "tab",
            "machine",
            "workflow",
            "project",
            "https://identity.example",
            "user",
            "",
            0,
            True,
            account_id="requester",
        )
        requested: list[PendingRunRequest] = []

        async def current(job: Job) -> PendingRunContext:
            return context

        async def handoff(
            request: PendingRunRequest,
        ) -> tuple[dict[str, object], dict[str, object]]:
            requested.append(request)
            return {}, {}

        actions = PendingRunActions(journal, current, handoff)
        job = Job(
            JobKey("client", "paid"),
            Graph({}),
            (),
            0,
            uuid4().hex,
            "fingerprint",
            project="local",
            project_uid="uid",
            principal_id="requester",
        )
        binding = {"run_id": str(UUID(job.run_id)), "engine_public_key": "original"}
        claims: dict[str, object] = {
            **binding,
            "sub": "requester",
            "iss": context.issuer,
            "payer_type": "user",
            "payer_id": "payer",
            "max_cost_uc": 4800000,
        }
        try:
            for payer, cap in (("payer", 0), ("", 7)):
                context = replace(context, payer_id=payer, max_cost_uc=cap)
                with pytest.raises(AccountError):
                    await actions.receive(job, binding, [])
            context = replace(context, payer_id="", max_cost_uc=0)
            await actions.receive(job, binding, [])
            document = requested[0].document
            with pytest.raises(AccountError):
                await actions.consume(job, claims)
            context = replace(context, payer_id="payer", max_cost_uc=4800000)
            for changed in ({"payer_id": "other"}, {"max_cost_uc": 4800001}):
                with pytest.raises(AccountError):
                    await actions.consume(job, {**claims, **changed})
            await actions.consume(job, claims)
            await actions.confirm(job, claims)
            for changed in ({"payer_id": "other"}, {"max_cost_uc": 4800001}):
                saved = context
                context = replace(context, **changed)
                with pytest.raises(AccountError):
                    await actions.confirm(job, claims)
                context = saved
            assert requested[0].document == document
            payload = journal.read("pending-partner-run/" + binding["run_id"]).records[0].payload
            assert isinstance(payload["context"], dict)
            assert payload["context"]["payer_id"] == ""
            assert payload["context"]["max_cost_uc"] == 0
            with pytest.raises(AccountError):
                await actions.consume(job, claims)
        finally:
            journal.close()

    run_scenario(scenario())
