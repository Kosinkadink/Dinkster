"""Private, durable continuation of queue-owned runs through browser handoff."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast
from uuid import UUID

from dinkster_server.journal import JournalStore, JournalTransaction

from .account import AccountError

if TYPE_CHECKING:
    from dinkster_server.queue import Job


@dataclass(frozen=True)
class PendingRunContext:
    """Host-verified current facts, never values accepted from a callback body.

    requester_session identifies the original browser across separate-tab sign-in.
    The host must recheck machine/project access and workflow/link revisions on
    every read. account_id is the verified account subject, not the machine owner.
    No production transport supplies these facts yet.
    """

    requester_id: str
    requester_session: str
    machine_id: str
    workflow_revision: str
    project_revision: str
    issuer: str
    payer_type: str
    payer_id: str
    max_cost_uc: int
    may_submit: bool
    account_id: str | None = None


@dataclass(frozen=True)
class PendingRunRequest:
    """Credential-free request for sign-in and separate spending authorization."""

    run_id: str
    document: str


_PREFIX = "pending-partner-run/"


class PendingRunActions:
    """An opt-in host seam; neither serve nor the CLI enables it.

    Reuse the queue's original job and PartnerRuns delivery/termination path.
    The handoff waits for both sign-in and run-specific spending approval.
    Journal transactions arbitrate concurrent completions and retain tombstones;
    credentials are never persisted here. Interrupted jobs are not resubmitted.
    """

    def __init__(
        self,
        journal: JournalStore,
        current: Callable[[Job], Awaitable[PendingRunContext]],
        handoff: Callable[
            [PendingRunRequest],
            Awaitable[tuple[Mapping[str, object], Mapping[str, object]]],
        ],
        *,
        lifetime: float = 300,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not 0 < lifetime <= 900:
            raise ValueError("pending lifetime must be positive and at most 900 seconds")
        self.journal = journal
        self.current = current
        self.handoff = handoff
        self.lifetime = lifetime
        self.clock = clock
        self._opened: set[str] = set()

    def _last(self, txn: JournalTransaction, run_id: str) -> tuple[str, Mapping[str, object]]:
        records = txn.read(_PREFIX + run_id).records
        if not records:
            raise AccountError("There is no pending action for this run")
        return records[-1].name, records[0].payload

    async def receive(
        self, job: Job, binding: Mapping[str, str], calls: Sequence[Mapping[str, object]]
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        run_id = str(UUID(job.run_id))
        context = await self.current(job)
        if (
            context.requester_id != job.principal_id
            or job.principal_kind != "human"
            or not context.may_submit
            or not all(
                (
                    context.requester_session,
                    context.machine_id,
                    context.workflow_revision,
                    context.project_revision,
                    context.issuer,
                )
            )
            or context.payer_type not in {"user", "organization"}
            or type(context.max_cost_uc) is not int
            or not (
                context.payer_id
                and context.max_cost_uc > 0
                or context.payer_type == "user"
                and context.payer_id == ""
                and context.max_cost_uc == 0
            )
            or binding.get("run_id") != run_id
        ):
            raise AccountError("The pending run has no verified requester or spending context")
        payload: dict[str, object] = {
            "context": asdict(context),
            "binding": dict(binding),
            "calls": list(calls),
            "fingerprint": job.fingerprint,
            "project": job.project,
            "project_uid": job.project_uid,
            "deadline": self.clock() + self.lifetime,
        }
        document = json.dumps(payload, sort_keys=True, separators=(",", ":"))

        def begin(txn: JournalTransaction) -> None:
            if txn.latest_seq(_PREFIX + run_id):
                raise AccountError("The pending run was already opened or ended")
            txn.append(_PREFIX + run_id, "pending", payload, durable=True)

        self.journal.transact(begin)
        self._opened.add(run_id)
        return await self.handoff(PendingRunRequest(run_id, document))

    def expired(self, run_id: str) -> bool:
        """Check the original cutoff without consuming or extending the action."""
        records = self.journal.read(_PREFIX + str(UUID(run_id))).records
        return self.clock() >= cast(float, records[0].payload["deadline"])

    async def consume(self, job: Job, claims: Mapping[str, object]) -> None:
        """Revalidate after grant verification, before the queue dispatches a node."""
        await self._validate(job, claims, consume=True)

    async def confirm(self, job: Job, claims: Mapping[str, object]) -> None:
        """Recheck consumed authority after issuer acceptance, without extending P."""
        await self._validate(job, claims, consume=False)

    async def _validate(self, job: Job, claims: Mapping[str, object], *, consume: bool) -> None:
        run_id = str(UUID(job.run_id))
        if run_id not in self._opened:
            raise AccountError("The pending run does not belong to this live queue")
        current = asdict(await self.current(job))

        def claim(txn: JournalTransaction) -> None:
            state, payload = self._last(txn, run_id)
            expected = dict(cast("Mapping[str, object]", payload["context"]))
            if not consume:
                accepted = txn.read(_PREFIX + run_id).records[-1].payload.get("context")
                if isinstance(accepted, dict):
                    expected = dict(accepted)
            if consume and (expected["payer_id"], expected["max_cost_uc"]) == ("", 0):
                if (
                    not current["payer_id"]
                    or type(current["max_cost_uc"]) is not int
                    or cast(int, current["max_cost_uc"]) <= 0
                ):
                    raise AccountError("The pending run has no verified personal consent")
                expected["payer_id"] = current["payer_id"]
                expected["max_cost_uc"] = current["max_cost_uc"]
            account = current.get("account_id")
            original_account = expected.get("account_id")
            expected["account_id"] = account
            binding = cast("Mapping[str, object]", payload["binding"])
            if (
                state != ("pending" if consume else "consumed")
                or consume
                and self.clock() >= cast(float, payload["deadline"])
                or job.task is not None
                and job.task.cancelling()
                or current != expected
                or not account
                or original_account is not None
                and original_account != account
                or job.principal_id != current["requester_id"]
                or job.fingerprint != payload["fingerprint"]
                or job.project != payload["project"]
                or job.project_uid != payload["project_uid"]
                or any(claims.get(key) != value for key, value in binding.items())
                or claims.get("sub") != account
                or claims.get("iss") != current["issuer"]
                or any(
                    claims.get(key) != current[key]
                    for key in ("payer_type", "payer_id", "max_cost_uc")
                )
            ):
                raise AccountError("The pending run expired, ended or changed authority")
            if consume:
                txn.append(_PREFIX + run_id, "consumed", {"context": current}, durable=True)

        self.journal.transact(claim)

    def finish(self, run_id: str) -> None:
        """Tombstone cancellation and completion without storing run credentials."""
        run_id = str(UUID(run_id))

        def finish(txn: JournalTransaction) -> None:
            if not txn.latest_seq(_PREFIX + run_id):
                return
            state, _ = self._last(txn, run_id)
            if state not in {"ended", "interrupted"}:
                txn.append(_PREFIX + run_id, "ended", {}, durable=True)

        self.journal.transact(finish)
        self._opened.discard(run_id)

    def recover_interrupted(self) -> tuple[str, ...]:
        """Invalidate abandoned continuations before starting their replacement queue.

        The host calls this only during exclusive engine startup. As with queue
        history recovery, no graph or authority is reconstructed or resubmitted.
        Issuer-side recovery of undelivered grants is a separate service contract.
        """

        def recover(txn: JournalTransaction) -> tuple[str, ...]:
            streams = txn.execute(
                "SELECT stream FROM journal_streams WHERE stream LIKE ?", (_PREFIX + "%",)
            ).fetchall()
            interrupted: list[str] = []
            for row in streams:
                run_id = str(row[0])[len(_PREFIX) :]
                state, _ = self._last(txn, run_id)
                if state in {"pending", "consumed"}:
                    txn.append(_PREFIX + run_id, "interrupted", {}, durable=True)
                    interrupted.append(run_id)
            return tuple(interrupted)

        return self.journal.transact(recover)
