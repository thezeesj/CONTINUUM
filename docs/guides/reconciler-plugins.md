# Reconciler plugins: settling uncertain side effects with external evidence

When an agent crashes between performing a side effect and recording it, the ledger
marks that action uncertain. Only the outside world knows whether the effect
landed. CONTINUUM has two ways to ask it, and they compose:

- **Probes** (`continuum reconcile` with `.continuum/reconcilers.json`, issue #218)
  are operator-configured commands: one per action type, run in a subprocess,
  printing `occurred=true|false|unknown`.
- **Reconciler plugins** (issue #765) are in-process Python objects implementing the
  `ActionReconciler` seam: an OpenTelemetry span store, a payment provider's API,
  a filesystem outbox, a queue's dead-letter table.

The plugin seam existed since Phase 7 with no consumer; `docs/ARCHITECTURE_EVOLUTION.md`
listed it as "declared, not load-bearing". `continuum.plugins.reconcile` is the
consumer.

## The seam

A reconciler is any object with this shape (no base class, no import required):

```python
from continuum.models import Action
from continuum.plugins import Reconciliation


class OutboxReconciler:
    name = "outbox"

    def reconcile(self, action: Action) -> Reconciliation: ...
```

`Reconciliation` is three-valued, and the third value is not a hedge:

| `occurred`   | meaning                                                |
|--------------|--------------------------------------------------------|
| `True`       | evidence the effect exists was found                   |
| `False`      | evidence of absence was found                          |
| `None`       | looked, and could not obtain evidence                  |

Returning `None` is the honest answer when a source is unreachable or has nothing
to say. It is *never* read as evidence of absence.

## Registering reconcilers

Registration is always explicit. Nothing is auto-discovered: a resume or
reconcile operation must not implicitly execute code the operator did not ask for.

From the CLI, name each plugin by dotted path (repeatable):

```console
$ continuum reconcile run_1 \
    --reconciler myapp.reconcilers:OutboxReconciler \
    --reconciler myapp.reconcilers:SpanReconciler
```

From Python, pass the collection directly, or resolve it from a `Registry`:

```python
from continuum.plugins import Registry, settle_with_reconcilers

registry = Registry()
registry.register("outbox", OutboxReconciler())
registry.register("otel", SpanReconciler())

report = settle_with_reconcilers(storage, "run_1", registry)
```

A `Registry` is resolved by seam membership: every registered service that
structurally conforms to `ActionReconciler` participates, regardless of the name
it was registered under.

Probes and plugins compose: the probe pass runs first, and plugins only ever see
the actions the probes left pending. A probe's settlement is never revisited or
contradicted by a plugin.

## The result contract

Every action the plugins assess lands in exactly one of four categories:

| Outcome                 | When it happens                                     | What the ledger does            |
|-------------------------|-----------------------------------------------------|---------------------------------|
| `confirmed_occurred`    | Every source with evidence agrees it happened       | Settled `COMPLETED`             |
| `confirmed_not_occurred`| Every source with evidence agrees it did not        | Settled `FAILED` (retryable)    |
| `unavailable_evidence`  | No source applied, all declined, or **any errored** | Escalated to `REQUIRES_REVIEW`  |
| `conflicting_evidence`  | Sources with evidence disagreed                     | Escalated to `REQUIRES_REVIEW`  |

Two rules make this safe rather than merely convenient:

**An errored source blocks confirmation.** A reconciler that raised or returned
a malformed value could not say whether it agrees, so its silence is not
neutrality. Even if three other sources confirm, one broken source escalates the
action. Settling on the survivors would let a broken plugin quietly veto a real
conflict.

**Conflict is never adjudicated.** Two sources disagreeing is escalated, not
majority-voted. A machine has no way to rank two external systems it did not
build, and picking either side would let a broken reconciler veto a correct one.

## Implementing an OpenTelemetry reconciler (#268 compatibility)

An OpenTelemetry span reconciler inspects an external tracing backend to confirm
whether the side effect completed. Because `ActionReconciler` receives only the
`Action` record, the plugin encapsulates its own tracing client and queries:

```python
from typing import Any
from continuum.models import Action
from continuum.plugins import ActionReconciler, Reconciliation


class OtelSpanReconciler:
    name = "otel_spans"

    def __init__(self, trace_client: Any) -> None:
        self.client = trace_client

    def reconcile(self, action: Action) -> Reconciliation:
        # Search for spans matching the action's idempotency key or action_id
        try:
            spans = self.client.find_spans(attributes={"continuum.action_id": action.action_id})
        except Exception as exc:
            # An error can be returned as None or allowed to raise to fail closed
            return Reconciliation(occurred=None, note=f"trace backend query failed: {exc}")

        if not spans:
            return Reconciliation(occurred=None, note="no matching span observed")

        span = spans[0]
        if span.status.is_ok:
            return Reconciliation(
                occurred=True,
                external_id=span.context.span_id,
                note=f"confirmed by span {span.name}",
            )
        elif span.status.is_error:
            return Reconciliation(
                occurred=False,
                note=f"span reported error: {span.status.description}",
            )
        return Reconciliation(occurred=None, note="span in progress or ambiguous")
```

## Recover a ticket after the worker exits

A worker opens a ticket and exits before calling `ledger.complete`. The
operation endpoint returns HTTP 200 for both an active write and a completed
one. A status check alone would treat both as success.

[OperationReceipt](../../examples/operation_receipt.py) checks the body
instead. The example uses a Hexagon operation with a trusted worker that
records the ticket UUID only after the destination confirms the write.
The SDK is optional. The tests pass a read function and run offline.

For a fresh ledger claim, use `claim.action.action_id` as the operation ID
and `claim.action.arguments_hash` as the intent reference. Save the local
run ID, action ID, action type, remote job ID and a new generation UUID in
the host's private dispatch record **before** sending the request. Only the
worker that receives a fresh grant may write. The worker records the ticket
receipt and a separate stop ID when it finishes.

After that worker stops, load the original record from the authorized
workspace. Copy [operation_receipt.py](../../examples/operation_receipt.py)
next to your recovery script. The wheel excludes the examples directory.
The optional binding reads from a configured local control plane with
`hexagon-agent-sdk` 0.3.0.

Use one pending ticket per run. All recovery processes on this host must
share the same private SQLite lease file. Set `lease_path` to its absolute
path. Keep the lease separate from the event store.

```python
from contextlib import closing

from continuum.concurrency import SQLiteLeaseCoordinator
from operation_receipt import hexagon_receipt, settle_ticket

probe = hexagon_receipt(**dispatch_record)
with closing(SQLiteLeaseCoordinator(lease_path)) as leases:
    report = settle_ticket(storage, probe, leases)
```

The remote read happens before the lease. Under the lease the helper
checks the pending action again, so a late read cannot reopen a ticket
another worker has settled. A busy lease or failed lookup stops recovery.
Keep local settlement within the lease lifetime. For a slower or distributed
store, the host must coordinate writers across the entire settlement.

A matching applied receipt supplies the original ticket ID. A missing,
stale or incomplete receipt leaves the action for review. The helper never
reports non-occurrence. It refuses a batch because
`settle_with_reconcilers` visits every pending action in the run.
