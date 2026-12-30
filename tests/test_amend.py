"""Tests for surgical event-log amendment (`continuum amend`, issue #2167)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from continuum.actions import ActionLedger
from continuum.cli import ExitCode, main
from continuum.events import EventType
from continuum.models import Origin, Run
from continuum.recovery.amend import amend_run, parse_refusal_target
from continuum.recovery.fork import approve_fork
from continuum.recovery.gate import EditPreconditionError
from continuum.recovery.restore import approve_restore
from continuum.state.semantic import project
from continuum.storage import SQLiteStorage


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _seed_run_with_checkpoint(db: str, run_id: str = "run_amend") -> int:
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id=run_id, goal="recover safely"))
        store.append_event(
            run_id,
            EventType.DECISION_CREATED,
            {"decision_id": "d1", "decision": "baseline", "reason": "r"},
        )
        state = project(run_id, store.read_events(run_id))
        store.put_version(state, reason="baseline")
        return state.source_sequence


def test_cli_amend_help_lists_subcommands() -> None:
    buf = io.StringIO()
    from continuum.cli.main import build_parser

    parser = build_parser()
    sub = parser._subparsers._group_actions[0].choices["amend"]  # type: ignore[union-attr]
    sub.print_help(file=buf)
    help_text = buf.getvalue()
    assert "remove-event" in help_text
    assert "insert-event" in help_text
    assert "modify-payload" in help_text


def test_amend_insert_event_reconciles_unknown_slot_and_unblocks_restore(tmp_path: Path) -> None:
    db = str(tmp_path / "amend_insert.db")
    anchor = _seed_run_with_checkpoint(db)

    with SQLiteStorage(db) as store:
        ledger = ActionLedger(store, "run_amend")
        claim = ledger.claim("send_email", {"to": "alice@example.com"}, key="mail:1")
        ledger.fail(claim.key, "network timeout", certain=False)
        store.append_event("run_amend", EventType.TASK_UPDATED, {"completed": 1})
        tail_events = store.read_events("run_amend")
        unknown_seq = [e.sequence for e in tail_events if e.type is EventType.ACTION_RECORDED][-1]

    # Restore refuses because mail:1 is UNKNOWN inside (anchor, head].
    refusal_file = tmp_path / "refusal.json"
    code, raw_out, _ = _run_cli(
        "--db",
        db,
        "--json",
        "restore",
        "run_amend",
        "--anchor",
        str(anchor),
        "--reason",
        "rollback",
    )
    assert code == ExitCode.ERROR
    refusal_data = json.loads(raw_out)
    assert refusal_data["refused"] is True
    refusal_file.write_text(raw_out, encoding="utf-8")

    # Insert missing ACTION_RECONCILED via CLI targeting the refusal file.
    reconcile_payload = json.dumps(
        {
            "key": claim.key,
            "action": {
                "action_id": claim.action.action_id,
                "action_type": "send_email",
                "run_id": "run_amend",
                "status": "completed",
                "external_id": "msg-oob-1",
                "side_effect_uncertain": False,
            },
        }
    )
    code, amend_out, amend_err = _run_cli(
        "--db",
        db,
        "amend",
        "insert-event",
        "run_amend",
        "--after-sequence",
        str(unknown_seq),
        "--event-type",
        "ACTION_RECONCILED",
        "--payload",
        reconcile_payload,
        "--refusal-file",
        str(refusal_file),
        "--reason",
        "recorded out-of-band delivery confirmation",
        "--json",
    )
    assert code == ExitCode.OK, amend_err or amend_out
    amend_data = json.loads(amend_out)
    assert amend_data["operation"] == "insert-event"
    assert amend_data["refusal_resolved"] is True
    assert amend_data["before"] is None
    assert amend_data["after"]["type"] == "ACTION_RECONCILED"
    assert amend_data["recomputed_count"] >= 2

    # Hash chain verify passes and action_index has zero drift.
    vcode, _, verr = _run_cli("--db", db, "verify", "run_amend")
    assert vcode == ExitCode.OK, verr
    with SQLiteStorage(db) as store:
        assert store.verify_events("run_amend").ok is True
        assert store.action_index_drift() == 0
        amendments = [e for e in store.read_events("run_amend") if e.type is EventType.AMENDMENT]
        assert len(amendments) == 1
        assert amendments[0].source is Origin.HUMAN
        assert amendments[0].payload["refusal"]["resolved"] is True
        # Original blocked restore now succeeds cleanly.
        approve_restore(
            store, "run_amend", reason="now safe after reconciliation", anchor_sequence=anchor
        )


def test_amend_remove_event_by_event_id_unblocks_fork_and_reseals_chain(tmp_path: Path) -> None:
    db = str(tmp_path / "amend_remove.db")
    _seed_run_with_checkpoint(db)

    with SQLiteStorage(db) as store:
        grant_ev = store.append_event(
            "run_amend",
            EventType.APPROVAL_GRANTED,
            {"approval_id": "apr_spurious", "subject": "deploy"},
        )
        store.append_event("run_amend", EventType.TASK_UPDATED, {"completed": 2})
        with pytest.raises(EditPreconditionError):
            approve_fork(store, "run_amend", reason="branch")

    code, raw_out, err = _run_cli(
        "--db",
        db,
        "--json",
        "amend",
        "remove-event",
        "run_amend",
        "--event-id",
        grant_ev.event_id,
        "--refusal",
        "fork",
        "--anchor",
        "0",
        "--reason",
        "remove duplicate test approval",
    )
    assert code == ExitCode.OK, err
    data = json.loads(raw_out)
    assert data["operation"] == "remove-event"
    assert data["target_event_id"] == grant_ev.event_id
    assert data["before"]["event_id"] == grant_ev.event_id
    assert data["after"] is None
    assert data["refusal_resolved"] is True

    with SQLiteStorage(db) as store:
        assert store.verify_events("run_amend").ok is True
        events = store.read_events("run_amend")
        assert all(e.event_id != grant_ev.event_id for e in events)
        assert [e.sequence for e in events] == list(range(1, len(events) + 1))
        assert events[-1].type is EventType.AMENDMENT
        # Fork now succeeds cleanly without carry_forward.
        child = approve_fork(store, "run_amend", reason="branch after amendment")
        assert child.parent_run_id == "run_amend"


def test_amend_modify_payload_patch_fixes_action_typo_and_updates_index(tmp_path: Path) -> None:
    db = str(tmp_path / "amend_modify.db")
    _seed_run_with_checkpoint(db)

    with SQLiteStorage(db) as store:
        ledger = ActionLedger(store, "run_amend")
        claim = ledger.claim("send_invoce", {"id": "INV-1"}, key="inv:1")
        ledger.complete(claim.key, external_id="inv-ext-1")
        events = store.read_events("run_amend")
        action_seqs = [e.sequence for e in events if e.type is EventType.ACTION_RECORDED]
        assert len(action_seqs) == 2

    code, raw_out, err = _run_cli(
        "--db",
        db,
        "amend",
        "modify-payload",
        "run_amend",
        "--sequence",
        str(action_seqs[1]),
        "--patch",
        json.dumps({"action": {"action_type": "send_invoice"}}),
        "--reason",
        "fix action_type typo",
        "--json",
    )
    assert code == ExitCode.OK, err
    payload = json.loads(raw_out)
    assert payload["diff"]["changed_payload_keys"] == ["action"]
    assert payload["before"]["payload"]["action"]["action_type"] == "send_invoce"
    assert payload["after"]["payload"]["action"]["action_type"] == "send_invoice"

    with SQLiteStorage(db) as store:
        assert store.verify_events("run_amend").ok is True
        assert store.action_index_drift() == 0
        folded = ActionLedger(store, "run_amend").folded()
        assert folded[claim.key].action_type == "send_invoice"


def test_amend_enforces_preconditions_and_refuses_unsafe_mutations(tmp_path: Path) -> None:
    db = str(tmp_path / "amend_guards.db")
    anchor = _seed_run_with_checkpoint(db)

    with SQLiteStorage(db) as store:
        store.append_event(
            "run_amend",
            EventType.APPROVAL_GRANTED,
            {"approval_id": "apr_open", "subject": "prod"},
        )
        ledger = ActionLedger(store, "run_amend")
        claim = ledger.claim("fetch_data", {"id": "row-1"}, key="fetch:row-1")
        ledger.complete(claim.key, external_id="res-1")
        completed_seq = store.last_sequence("run_amend")
        # Downstream PLAN_UPSERT references the completed action key -> depended_result.
        plan_ev = store.append_event(
            "run_amend",
            EventType.PLAN_UPSERT,
            {
                "plan_id": "p1",
                "units": [
                    {
                        "id": "step_use",
                        "title": "use fetched row-1",
                        "status": "done",
                        "evidence_refs": [claim.key],
                    }
                ],
            },
        )
        # Another approval added after anchor leaves 2 unsettled items if removing only 1.
        store.append_event(
            "run_amend",
            EventType.APPROVAL_GRANTED,
            {"approval_id": "apr_second", "subject": "billing"},
        )

        # 1. Removing the depended COMPLETED action refuses with EditPreconditionError.
        with pytest.raises(EditPreconditionError, match="depended"):
            amend_run(
                store,
                "run_amend",
                operation="remove-event",
                sequence=completed_seq,
                reason="try removing depended action",
            )

        # 2. Removing the depended action WITH carry_forward succeeds and records audit trail.
        res = amend_run(
            store,
            "run_amend",
            operation="remove-event",
            sequence=completed_seq,
            reason="explicitly carry depended action across removal",
            carry_forward=[claim.key],
        )
        assert res.amendment_event.type is EventType.AMENDMENT
        assert store.verify_events("run_amend").ok is True

        # 3. With two unsettled approvals, inserting only one APPROVAL_REVOKED with
        #    refusal target still fails unless --allow-partial is set.
        refusal = parse_refusal_target(edit_type="restore", anchor=anchor)
        with pytest.raises(EditPreconditionError):
            amend_run(
                store,
                "run_amend",
                operation="insert-event",
                event_type=EventType.APPROVAL_REVOKED,
                payload={"approval_id": "apr_open"},
                reason="partial revocation without allow_partial",
                refusal=refusal,
            )

        # 4. Protected structural events & invalid positions are refused.
        with pytest.raises(ValueError, match="protected"):
            amend_run(
                store,
                "run_amend",
                operation="remove-event",
                sequence=1,
                reason="try removing RUN_STARTED",
            )
        with pytest.raises(ValueError, match="before RUN_STARTED"):
            amend_run(
                store,
                "run_amend",
                operation="insert-event",
                event_type=EventType.TASK_UPDATED,
                payload={"completed": 1},
                before_sequence=1,
                reason="try inserting before RUN_STARTED",
            )
        with pytest.raises(ValueError, match="non-empty --reason"):
            amend_run(
                store,
                "run_amend",
                operation="remove-event",
                event_id=plan_ev.event_id,
                reason="   ",
            )


def test_amend_rejects_dangling_caused_by_and_archived_events(tmp_path: Path) -> None:
    db = str(tmp_path / "amend_archive.db")
    _seed_run_with_checkpoint(db)

    with SQLiteStorage(db) as store:
        ev_source = store.append_event(
            "run_amend",
            EventType.EVIDENCE_ADDED,
            {"evidence_id": "ev_root", "summary": "root fact"},
        )
        store.append_event(
            "run_amend",
            EventType.DECISION_CREATED,
            {
                "decision_id": "dec_child",
                "decision": "derived",
                "reason": "from ev_root",
                "caused_by": [ev_source.event_id],
            },
        )
        # Removing ev_source while dec_child still cites it via caused_by must fail.
        with pytest.raises(ValueError, match="caused_by"):
            amend_run(
                store,
                "run_amend",
                operation="remove-event",
                event_id=ev_source.event_id,
                reason="would leave dangling causal link",
            )

        # Compact through ev_source and verify archived events cannot be amended.
        store.compact_run("run_amend")
        with pytest.raises(ValueError, match="archived"):
            amend_run(
                store,
                "run_amend",
                operation="remove-event",
                event_id=ev_source.event_id,
                reason="cannot rewrite archived prefix",
            )
        assert store.verify_events("run_amend").ok is True


def test_parse_refusal_target_returns_none_when_unset() -> None:
    assert parse_refusal_target() is None


def test_parse_refusal_target_requires_refusal_for_anchor() -> None:
    with pytest.raises(ValueError, match="--anchor requires --refusal or --refusal-file"):
        parse_refusal_target(anchor=3)


def test_parse_refusal_target_rejects_negative_anchor() -> None:
    with pytest.raises(ValueError, match="anchor sequence must be >= 0"):
        parse_refusal_target(edit_type="fork", anchor=-1)


def test_parse_refusal_target_from_top_level_rationale_file(tmp_path: Path) -> None:
    refusal_file = tmp_path / "top_level.json"
    refusal_file.write_text(
        json.dumps(
            {
                "edit_type": "merge",
                "divergence_sequence": 4,
                "candidate_sequence": 9,
            }
        ),
        encoding="utf-8",
    )
    target = parse_refusal_target(refusal_file=refusal_file)
    assert target is not None
    assert target.edit_type == "merge"
    assert target.anchor_sequence == 4
    assert target.candidate_sequence == 9
    assert target.rationale is not None
    assert target.rationale["divergence_sequence"] == 4


def test_parse_refusal_target_rejects_invalid_refusal_files(tmp_path: Path) -> None:
    not_obj = tmp_path / "list.json"
    not_obj.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="refusal JSON must be an object"):
        parse_refusal_target(refusal_file=not_obj)

    no_rationale = tmp_path / "empty.json"
    no_rationale.write_text(json.dumps({"unrelated": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="contains no rationale object"):
        parse_refusal_target(refusal_file=no_rationale)

    bad_type = tmp_path / "bad_type.json"
    bad_type.write_text(
        json.dumps({"edit_type": "rebase", "anchor_sequence": 1}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported edit_type"):
        parse_refusal_target(refusal_file=bad_type)


def test_parse_refusal_target_branches_and_validation(tmp_path: Path) -> None:
    assert parse_refusal_target() is None

    direct = parse_refusal_target(edit_type="restore", anchor=3)
    assert direct is not None
    assert direct.edit_type == "restore"
    assert direct.anchor_sequence == 3
    assert direct.candidate_sequence is None
    assert direct.rationale is None

    with pytest.raises(ValueError, match="--anchor requires --refusal or --refusal-file"):
        parse_refusal_target(anchor=5)

    with pytest.raises(ValueError, match="anchor sequence must be >= 0"):
        parse_refusal_target(edit_type="fork", anchor=-1)

    non_mapping = tmp_path / "non_mapping.json"
    non_mapping.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="refusal JSON must be an object"):
        parse_refusal_target(refusal_file=non_mapping)

    no_rationale = tmp_path / "no_rationale.json"
    no_rationale.write_text(json.dumps({"unrelated": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="refusal JSON contains no rationale object"):
        parse_refusal_target(refusal_file=no_rationale)

    bad_type = tmp_path / "bad_type.json"
    bad_type.write_text(
        json.dumps({"rationale": {"edit_type": "invalid", "anchor_sequence": 2}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported edit_type"):
        parse_refusal_target(refusal_file=bad_type)

    nested = tmp_path / "nested_rationale.json"
    nested.write_text(
        json.dumps(
            {
                "edit_type": "merge",
                "rationale": {
                    "anchor_sequence": 7,
                    "candidate_sequence": 12,
                },
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_refusal_target(refusal_file=nested)
    assert parsed is not None
    assert parsed.edit_type == "merge"
    assert parsed.anchor_sequence == 7
    assert parsed.candidate_sequence == 12
    assert parsed.rationale == {"anchor_sequence": 7, "candidate_sequence": 12}
