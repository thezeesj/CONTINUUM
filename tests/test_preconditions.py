"""Unit tests covering preconditions derivation, bounds, and purity (issue #2165)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from continuum.actions import ActionLedger
from continuum.events import EventType
from continuum.models import ActionStatus, Run
from continuum.recovery.preconditions import EditPoint, _payload_strings, derive
from continuum.storage import RunNotFound, SQLiteStorage


def _storage(tmp_path: Path) -> SQLiteStorage:
    store = SQLiteStorage(str(tmp_path / "preconditions.db"))
    store.create_run(Run(run_id="r1", goal="test"))
    return store


def test_edit_point_validates_non_empty_run_id() -> None:
    with pytest.raises(ValueError):
        EditPoint(run_id="", anchor_sequence=0, candidate_sequence=1)


@pytest.mark.parametrize(("anchor", "candidate"), [(-1, 0), (0, -1), (-2, -1)])
def test_edit_point_validates_sequences_non_negative(anchor: int, candidate: int) -> None:
    with pytest.raises(ValueError):
        EditPoint(run_id="r1", anchor_sequence=anchor, candidate_sequence=candidate)


def test_edit_point_rejects_inverted_span() -> None:
    with pytest.raises(ValueError, match="anchor_sequence"):
        EditPoint(run_id="r1", anchor_sequence=5, candidate_sequence=3)


def test_derive_raises_for_unknown_run(tmp_path: Path) -> None:
    with _storage(tmp_path) as store, pytest.raises(RunNotFound):
        derive(store, EditPoint(run_id="missing", anchor_sequence=0, candidate_sequence=1))


def test_derive_authorization_tracking_boundaries_and_regrant(tmp_path: Path) -> None:
    with _storage(tmp_path) as store:
        e1 = store.append_event(
            "r1", EventType.APPROVAL_GRANTED, {"approval_id": "a0", "subject": "before"}
        )
        e2 = store.append_event(
            "r1", EventType.APPROVAL_GRANTED, {"approval_id": "a1", "subject": "deploy"}
        )
        e3 = store.append_event(
            "r1", EventType.APPROVAL_GRANTED, {"approval_id": "a2", "subject": "pay"}
        )
        store.append_event("r1", EventType.APPROVAL_REVOKED, {"approval_id": "a1"})
        e5 = store.append_event(
            "r1", EventType.APPROVAL_GRANTED, {"approval_id": "a3", "subject": "temp"}
        )
        store.append_event("r1", EventType.APPROVAL_REVOKED, {"approval_id": "a3"})
        e7 = store.append_event(
            "r1", EventType.APPROVAL_GRANTED, {"approval_id": "a3", "subject": "regrant"}
        )
        # Post-candidate revocation must not settle a2 inside (anchor, candidate]
        store.append_event("r1", EventType.APPROVAL_REVOKED, {"approval_id": "a2"})

        res = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=e1.sequence, candidate_sequence=e7.sequence),
        )
        by_id = {item.approval_id: item for item in res.unsettled_authorizations}
        assert set(by_id) == {"a2", "a3"}
        assert by_id["a2"].sequence == e3.sequence
        assert by_id["a3"].sequence == e7.sequence
        assert by_id["a3"].subject == "regrant"
        assert "a0" not in by_id
        assert e2.sequence < e3.sequence < e5.sequence < e7.sequence

        # The anchor is exclusive; the candidate is inclusive.
        up_to_candidate = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=e1.sequence, candidate_sequence=e3.sequence),
        )
        assert {item.approval_id for item in up_to_candidate.unsettled_authorizations} == {
            "a1",
            "a2",
        }
        at_anchor = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=e1.sequence, candidate_sequence=e1.sequence),
        )
        assert at_anchor.unsettled_authorizations == frozenset()


def test_derive_depended_results_key_action_id_and_atomicity(tmp_path: Path) -> None:
    with _storage(tmp_path) as store:
        ledger = ActionLedger(store, "r1")
        outcome = ledger.claim("send_email", {"to": "a@example.com"}, key="email:1")
        act_id = outcome.action.action_id

        # Substring mention before completion must not trigger dependency
        store.append_event("r1", EventType.TASK_UPDATED, {"note": f"prefix {act_id} suffix"})
        ledger.complete("email:1", external_id="msg-1")
        # Reconcile/settle on same ledger key does not count as a dependent step
        store.append_event(
            "r1",
            EventType.ACTION_RECONCILED,
            {
                "key": outcome.key,
                "action": {
                    "action_id": act_id,
                    "run_id": "r1",
                    "action_type": "send_email",
                    "status": ActionStatus.COMPLETED.value,
                },
            },
        )
        outcome2 = ledger.claim("charge_card", {"amount": 10}, key="card:2")
        ledger.complete("card:2", external_id="ch-2")
        ref = store.append_event(
            "r1", EventType.TASK_UPDATED, {"deps": [outcome2.action.action_id]}
        )

        res = derive(
            store, EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=ref.sequence)
        )
        assert len(res.depended_results) == 1
        item = next(iter(res.depended_results))
        assert item.key == outcome2.key
        assert item.action_id == outcome2.action.action_id
        assert item.sequence < ref.sequence

    # A later record for the same key clears the watched completion, so a
    # reference after the settlement no longer creates a dependency.
    cleared_dir = tmp_path / "cleared"
    cleared_dir.mkdir()
    with _storage(cleared_dir) as store:
        ledger = ActionLedger(store, "r1")
        outcome = ledger.claim("send_email", {"to": "b@example.com"}, key="email:2")
        ledger.complete("email:2", external_id="msg-2")
        store.append_event(
            "r1",
            EventType.ACTION_COMPENSATED,
            {
                "key": outcome.key,
                "action": {
                    **outcome.action.model_dump(mode="json"),
                    "status": ActionStatus.COMPENSATED.value,
                },
            },
        )
        after_compensation = store.append_event(
            "r1", EventType.TASK_UPDATED, {"deps": [outcome.action.action_id]}
        )
        cleared = derive(
            store,
            EditPoint(
                run_id="r1", anchor_sequence=0, candidate_sequence=after_compensation.sequence
            ),
        )
        assert cleared.depended_results == frozenset()


def test_derive_references_by_key_and_whole_string_only(tmp_path: Path) -> None:
    with _storage(tmp_path) as store:
        ledger = ActionLedger(store, "r1")
        outcome = ledger.claim("send_email", {"to": "a@example.com"}, key="email:1")
        ledger.complete("email:1", external_id="msg-1")
        partial = store.append_event(
            "r1", EventType.TASK_UPDATED, {"note": f"see {outcome.key} later"}
        )
        assert (
            derive(
                store,
                EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=partial.sequence),
            ).depended_results
            == frozenset()
        )
        by_key = store.append_event(
            "r1",
            EventType.TASK_UPDATED,
            {"nested": {"items": [123, None, outcome.key]}},
        )
        result = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=by_key.sequence),
        )
        assert len(result.depended_results) == 1
        assert next(iter(result.depended_results)).key == outcome.key


def test_derive_string_extraction_skips_non_strings() -> None:
    payload = {
        "text": "alpha",
        "nested": {"list": ["beta", 1, None, True, {"deep": "gamma"}]},
        "numbers": [1, 2.5],
    }
    assert _payload_strings(payload) == frozenset({"alpha", "beta", "gamma"})
    assert _payload_strings({"only_scalars": [1, None, False]}) == frozenset()


def test_derive_uncertain_slots_started_completed_and_malformed(tmp_path: Path) -> None:
    with _storage(tmp_path) as store:
        ledger = ActionLedger(store, "r1")
        open_outcome = ledger.claim("charge_card", {"amount": 50}, key="card:1")
        ledger.claim("notify", {"user": "u1"}, key="notify:1")
        ledger.complete("notify:1", external_id="n-1")
        bad = store.append_event(
            "r1", EventType.ACTION_RECORDED, {"key": "broken:1", "action": "not-an-action"}
        )

        res = derive(
            store, EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=bad.sequence)
        )
        assert len(res.uncertain_slots) == 1
        slot = next(iter(res.uncertain_slots))
        assert slot.key == open_outcome.key
        assert slot.action_id == open_outcome.action.action_id
        assert slot.status == ActionStatus.STARTED.value

        # A slot opened before the anchor is outside the span.
        later = store.append_event("r1", EventType.PERCEPTION_OBSERVED, {"content_hash": "hash-1"})
        anchored_after = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=bad.sequence, candidate_sequence=later.sequence),
        )
        assert anchored_after.uncertain_slots == frozenset()

        # Completed inside the span is not uncertain.
        ledger.complete("card:1", external_id="tx-1")
        complete_seq = store.last_sequence("r1")
        after_complete = derive(
            store, EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=complete_seq)
        )
        assert after_complete.uncertain_slots == frozenset()


def test_derive_merged_stream_order_and_empty_span(tmp_path: Path) -> None:
    with _storage(tmp_path) as store:
        store.append_event("r1", EventType.RUN_STARTED, {"goal": "g"})
        store.append_event(
            "r1", EventType.APPROVAL_GRANTED, {"approval_id": "a1", "subject": "archived"}
        )
        store.compact_run("r1", through_sequence=2)
        revoked = store.append_event("r1", EventType.APPROVAL_REVOKED, {"approval_id": "a1"})
        live = store.append_event(
            "r1", EventType.APPROVAL_GRANTED, {"approval_id": "a2", "subject": "live"}
        )

        archived_only = derive(
            store, EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=2)
        )
        assert {a.approval_id for a in archived_only.unsettled_authorizations} == {"a1"}

        across_streams = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=revoked.sequence),
        )
        assert across_streams.unsettled_authorizations == frozenset()

        all_events = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=live.sequence),
        )
        assert {a.approval_id for a in all_events.unsettled_authorizations} == {"a2"}

        empty_span = derive(
            store,
            EditPoint(run_id="r1", anchor_sequence=live.sequence, candidate_sequence=live.sequence),
        )
        assert empty_span.unsettled_authorizations == frozenset()
        assert empty_span.depended_results == frozenset()
        assert empty_span.uncertain_slots == frozenset()


def test_derive_purity_no_writes_or_clock_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _storage(tmp_path) as store:
        store.append_event("r1", EventType.APPROVAL_GRANTED, {"approval_id": "a1", "subject": "x"})
        before = len(list(store.read_all_events("r1")))

        def _forbid_write(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("derive must not mutate storage")

        def _forbid_clock(*args: Any, **kwargs: Any) -> datetime:
            raise AssertionError("derive must not read wall clock")

        monkeypatch.setattr(store, "append_event", _forbid_write)
        monkeypatch.setattr("continuum.models.utcnow", _forbid_clock)
        res = derive(store, EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=10))
        repeat = derive(store, EditPoint(run_id="r1", anchor_sequence=0, candidate_sequence=10))
        assert res == repeat
        assert len(res.unsettled_authorizations) == 1
        assert len(list(store.read_all_events("r1"))) == before
