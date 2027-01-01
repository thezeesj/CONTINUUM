"""Reconcile one uncertain action against a remote worker's final receipt.

An operation can be readable long before the worker finishes. Even an
empty, successful lookup tells us nothing about whether the effect landed.
See docs/guides/reconciler-plugins.md for the worker and recovery steps.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from uuid import UUID, uuid4

from continuum.actions import ActionLedger
from continuum.concurrency import LeaseCoordinator
from continuum.models import Action
from continuum.plugins import Reconciliation, SettlementReport, settle_with_reconcilers
from continuum.storage import Storage


def _valid_id(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = UUID(value)
    except ValueError:
        return False
    return parsed.int != 0 and str(parsed) == value


@dataclass(frozen=True)
class OperationReceipt:
    """Bind a trusted, read-only lookup to one attempt before dispatch."""

    run_id: str
    action_id: str
    action_type: str
    job_id: str
    generation: str
    read: Callable[[], Mapping[str, object] | None]
    name = "operation_receipt"

    def lookup(self) -> Mapping[str, object] | None:
        try:
            return self.read()
        except Exception:
            # Never copy transport details into the action ledger.
            raise RuntimeError("Operation lookup failed") from None

    def reconcile(self, action: Action) -> Reconciliation:
        if (action.run_id, action.action_id, action.action_type) != (
            self.run_id,
            self.action_id,
            self.action_type,
        ):
            return Reconciliation()
        if not self.job_id or not action.arguments_hash or not _valid_id(self.generation):
            return Reconciliation(note="Incomplete operation binding")
        row = self.lookup()
        if not row or row.get("state") != "applied":
            return Reconciliation(note="No confirmed write")
        if (
            row.get("run_id") != self.job_id
            or row.get("operation_id") != self.action_id
            or row.get("generation") != self.generation
            or row.get("intent_ref") != action.arguments_hash
        ):
            return Reconciliation(note="Receipt belongs to another attempt")
        receipt, stop = row.get("receipt_id"), row.get("stop_id")
        if not _valid_id(receipt) or not _valid_id(stop) or receipt == stop:
            return Reconciliation(note="Missing or invalid evidence")
        return Reconciliation(occurred=True, external_id=str(receipt))


def settle_ticket(
    storage: Storage, probe: OperationReceipt, leases: LeaseCoordinator
) -> SettlementReport:
    """Read outside the lease, then settle only the original pending action."""
    row = probe.lookup()
    owner = str(uuid4())
    if not leases.acquire(probe.run_id, owner):
        raise RuntimeError("Run recovery is busy")
    try:
        pending = ActionLedger(storage, probe.run_id).pending()
        if not pending:
            return SettlementReport()
        if len(pending) != 1 or (pending[0].action_id, pending[0].action_type) != (
            probe.action_id,
            probe.action_type,
        ):
            raise ValueError("Expected one matching pending ticket")
        cached = replace(probe, read=lambda: row)
        return settle_with_reconcilers(storage, probe.run_id, [cached])
    finally:
        leases.release(probe.run_id, owner)


def hexagon_receipt(
    *, run_id: str, action_id: str, action_type: str, job_id: str, generation: str
) -> OperationReceipt:
    """Use a trusted dispatch record from the host, never IDs from tool input."""

    def read() -> Mapping[str, object] | None:
        from hexagon import Hexagon

        job = Hexagon.local().tracked(job_id)
        return job.operation(action_id).read()

    return OperationReceipt(run_id, action_id, action_type, job_id, generation, read)
