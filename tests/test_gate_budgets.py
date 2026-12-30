"""Tests for recovery-ledger-backed budget enforcement in gate (issue #2171)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from continuum.actions.idempotency import idempotency_key, resolve_authorization_id
from continuum.cli import ExitCode, main
from continuum.events import EventType
from continuum.gate import (
    Decision,
    GateConfigError,
    decide,
    load_gate_budget_config,
    load_gate_config,
)
from continuum.models import Action, ActionStatus, Run
from continuum.recovery.engine import RecoveryEngine
from continuum.recovery.ledger import FileLedgerBackend, MemoryLedgerBackend, RecoveryLedger
from continuum.storage import SQLiteStorage


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _seed_action(
    db: str,
    run_id: str,
    action_type: str,
    rendered: str,
    status: ActionStatus,
    *,
    dep_scope: str | None = None,
) -> None:
    key = str(idempotency_key(action_type, None, scope=run_id, key=rendered))
    action = Action(run_id=run_id, action_type=action_type, status=status, dep_scope=dep_scope)
    with SQLiteStorage(db) as store:
        store.append_event(
            run_id,
            EventType.ACTION_RECORDED,
            {"key": key, "action": action.model_dump(mode="json")},
        )


def _write_gate_and_budgets(
    tmp_path: Path,
    *,
    budgets_data: dict[str, object],
    budget_mode: str | None = None,
    tool_spec_extra: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    budgets_path = tmp_path / "budgets.json"
    budgets_path.write_text(json.dumps(budgets_data), encoding="utf-8")
    tool_spec: dict[str, object] = {"key_template": "invoice:{customer}:{invoice_id}"}
    if tool_spec_extra:
        tool_spec.update(tool_spec_extra)
    gate_payload: dict[str, object] = {
        "tools": {"send_invoice": tool_spec},
        "budgets": "budgets.json",
    }
    if budget_mode is not None:
        gate_payload["budget_mode"] = budget_mode
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(json.dumps(gate_payload), encoding="utf-8")
    return gate_path, budgets_path


# --- gate config parsing ----------------------------------------------------- #


def test_load_gate_budget_config_resolves_relative_path_and_mode(tmp_path: Path) -> None:
    gate_path, budgets_path = _write_gate_and_budgets(
        tmp_path,
        budgets_data={"action_types": {"send_invoice": {"max_attempts": 2}}},
        budget_mode="advisory_only",
    )
    tools = load_gate_config(gate_path)
    assert tools is not None and "send_invoice" in tools

    settings = load_gate_budget_config(gate_path)
    assert settings.budgets_path == budgets_path.resolve()
    assert settings.budget_mode == "advisory_only"


@pytest.mark.parametrize(
    "bad_extra",
    [
        {"budgets": 123},
        {"budgets": "   "},
        {"budget_mode": "warn_only"},
    ],
)
def test_load_gate_config_rejects_invalid_budget_fields(
    tmp_path: Path, bad_extra: dict[str, object]
) -> None:
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(
            {
                "tools": {"send_invoice": {"key_template": "invoice:{id}"}},
                **bad_extra,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(GateConfigError):
        load_gate_config(gate_path)


# --- pure decide() budget enforcement --------------------------------------- #


def test_decide_refuses_when_action_type_budget_exhausted(tmp_path: Path) -> None:
    db = str(tmp_path / "gate.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_1", goal="Send invoices"))

    _seed_action(db, "run_1", "send_invoice", "invoice:acme:7", ActionStatus.STARTED)
    _seed_action(db, "run_1", "send_invoice", "invoice:acme:7", ActionStatus.FAILED)
    _seed_action(db, "run_1", "send_invoice", "invoice:acme:7", ActionStatus.STARTED)

    with SQLiteStorage(db) as store:
        events = store.read_all_events("run_1")

    from continuum.actions.ledger import fold_action_events

    actions_by_key = fold_action_events(events)
    budgets = {"action_types": {"send_invoice": {"max_attempts": 2}}}

    decision: Decision = decide(
        {"send_invoice": {"key_template": "invoice:{customer}:{invoice_id}"}},
        "send_invoice",
        {"customer": "acme", "invoice_id": 7},
        run_id="run_1",
        actions_by_key=actions_by_key,
        events=events,
        budgets=budgets,
    )
    assert decision.allow is False
    assert "BUDGET_EXHAUSTED" in decision.reason
    assert "action_type" in decision.reason
    assert "2 of 2" in decision.reason
    assert "remaining=0" in decision.reason
    assert decision.budget_status is not None
    assert decision.budget_status["exhausted"] is True


def test_decide_refuses_when_authorization_bound_budget_exhausted(tmp_path: Path) -> None:
    auth_id = resolve_authorization_id(
        "send_invoice", None, {"customer": "acme", "invoice_id": "INV-007"}
    )
    assert auth_id is not None

    budgets = {
        "action_types": {"send_invoice": {"max_attempts": 5}},
        "authorization_bound": {
            "send_invoice": {
                auth_id: {"counter": 2, "max_attempts": 2},
            }
        },
    }
    key = str(idempotency_key("send_invoice", None, scope="run_1", key="invoice:acme:INV-007"))
    actions_by_key = {
        key: Action(run_id="run_1", action_type="send_invoice", status=ActionStatus.STARTED)
    }

    exhausted = decide(
        {"send_invoice": {"key_template": "invoice:{customer}:{invoice_id}"}},
        "send_invoice",
        {"customer": "acme", "invoice_id": "INV-007"},
        run_id="run_1",
        actions_by_key=actions_by_key,
        events=[],
        budgets=budgets,
    )
    assert exhausted.allow is False
    assert "BUDGET_EXHAUSTED" in exhausted.reason
    assert "authorization" in exhausted.reason
    assert "2 of 2" in exhausted.reason
    assert "remaining=0" in exhausted.reason

    other_key = str(
        idempotency_key("send_invoice", None, scope="run_1", key="invoice:acme:INV-008")
    )
    other = decide(
        {"send_invoice": {"key_template": "invoice:{customer}:{invoice_id}"}},
        "send_invoice",
        {"customer": "acme", "invoice_id": "INV-008"},
        run_id="run_1",
        actions_by_key={
            other_key: Action(
                run_id="run_1", action_type="send_invoice", status=ActionStatus.STARTED
            )
        },
        events=[],
        budgets=budgets,
    )
    assert other.allow is True
    assert other.budget_status is not None
    assert other.budget_status["exhausted"] is False


def test_decide_refuses_when_dependency_budget_exhausted_in_recovery_ledger() -> None:
    ledger = RecoveryLedger(MemoryLedgerBackend())
    ledger.record_attempt("run_1", dependency="ext:billing", max_attempts=2)
    ledger.record_attempt("run_1", dependency="ext:billing", max_attempts=2)

    budgets = {"dependency_budgets": {"ext:billing": 2}}
    key = str(idempotency_key("send_invoice", None, scope="run_1", key="invoice:acme:7"))
    actions_by_key = {
        key: Action(
            run_id="run_1",
            action_type="send_invoice",
            status=ActionStatus.STARTED,
            dep_scope="ext:billing",
        )
    }

    decision = decide(
        {
            "send_invoice": {
                "key_template": "invoice:{customer}:{invoice_id}",
                "dependency": "ext:billing",
            }
        },
        "send_invoice",
        {"customer": "acme", "invoice_id": 7},
        run_id="run_1",
        actions_by_key=actions_by_key,
        events=[],
        budgets=budgets,
        recovery_ledger=ledger,
    )
    assert decision.allow is False
    assert "BUDGET_EXHAUSTED" in decision.reason
    assert "dependency" in decision.reason
    assert "ext:billing" in decision.reason
    assert "2 of 2" in decision.reason
    assert "remaining=0" in decision.reason


def test_advisory_only_allows_live_claim_with_warning() -> None:
    ledger = RecoveryLedger(MemoryLedgerBackend())
    ledger.record_attempt("run_1", dependency="ext:billing", max_attempts=1)

    budgets = {"dependency_budgets": {"ext:billing": 1}}
    key = str(idempotency_key("send_invoice", None, scope="run_1", key="invoice:acme:7"))
    actions_by_key = {
        key: Action(
            run_id="run_1",
            action_type="send_invoice",
            status=ActionStatus.STARTED,
            dep_scope="ext:billing",
        )
    }

    decision = decide(
        {
            "send_invoice": {
                "key_template": "invoice:{customer}:{invoice_id}",
                "dependency": "ext:billing",
            }
        },
        "send_invoice",
        {"customer": "acme", "invoice_id": 7},
        run_id="run_1",
        actions_by_key=actions_by_key,
        events=[],
        budgets=budgets,
        budget_mode="advisory_only",
        recovery_ledger=ledger,
    )
    assert decision.allow is True
    assert "advisory warning" in decision.reason
    assert "BUDGET_EXHAUSTED" in decision.reason
    assert decision.budget_status is not None
    assert decision.budget_status["exhausted"] is True


# --- CLI gate & --check & resume integration -------------------------------- #


def test_cli_gate_fail_closed_and_check_with_budgets(tmp_path: Path) -> None:
    db = str(tmp_path / "gate.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_1", goal="Send invoices"))

    _seed_action(db, "run_1", "send_invoice", "invoice:acme:7", ActionStatus.STARTED)
    _seed_action(db, "run_1", "send_invoice", "invoice:acme:7", ActionStatus.FAILED)

    gate_path, _ = _write_gate_and_budgets(
        tmp_path,
        budgets_data={"action_types": {"send_invoice": {"max_attempts": 1}}},
        tool_spec_extra={"dependency": "ext:billing"},
    )
    payload_file = tmp_path / "call.json"
    payload_file.write_text(
        json.dumps(
            {
                "tool_name": "send_invoice",
                "tool_input": {"customer": "acme", "invoice_id": 7},
            }
        ),
        encoding="utf-8",
    )

    code, out, err = _run_cli(
        "--db",
        db,
        "--json",
        "gate",
        "--check",
        "--run-id",
        "run_1",
        "--config",
        str(gate_path),
        "--payload-file",
        str(payload_file),
    )
    assert code == 2
    assert "BUDGET_EXHAUSTED" in err
    data = json.loads(out)
    assert data["allow"] is False
    assert data["budget_status"]["exhausted"] is True
    assert data["budget_status"]["checks"][0]["budget_type"] == "action_type"
    assert data["budget_status"]["checks"][0]["attempts"] == 1
    assert data["budget_status"]["checks"][0]["limit"] == 1
    assert data["budget_status"]["checks"][0]["remaining"] == 0

    # Within budget for another run with no exhausted action types: --check exits 0
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_2", goal="Clean run"))
    code_ok, out_ok, _ = _run_cli(
        "--db",
        db,
        "gate",
        "--check",
        "--run-id",
        "run_2",
        "--config",
        str(gate_path),
        "--payload-file",
        str(payload_file),
    )
    assert code_ok == ExitCode.OK
    assert "0/1 used, 1 remaining" in out_ok


def test_cli_gate_advisory_only_allows_live_claim_and_warns(tmp_path: Path) -> None:
    db = str(tmp_path / "gate.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_1", goal="Send invoices"))

    _seed_action(db, "run_1", "send_invoice", "invoice:acme:7", ActionStatus.STARTED)

    gate_path, _ = _write_gate_and_budgets(
        tmp_path,
        budgets_data={"action_types": {"send_invoice": {"max_attempts": 1}}},
        budget_mode="advisory_only",
    )
    payload_file = tmp_path / "call.json"
    payload_file.write_text(
        json.dumps(
            {
                "tool_name": "send_invoice",
                "tool_input": {"customer": "acme", "invoice_id": 7},
            }
        ),
        encoding="utf-8",
    )

    code, out, err = _run_cli(
        "--db",
        db,
        "--json",
        "gate",
        "--run-id",
        "run_1",
        "--config",
        str(gate_path),
        "--payload-file",
        str(payload_file),
    )
    assert code == ExitCode.OK
    assert "BUDGET_EXHAUSTED" in err
    data = json.loads(out)
    assert data["allow"] is True
    assert data["budget_status"]["budget_mode"] == "advisory_only"
    assert data["budget_status"]["exhausted"] is True


def test_cli_gate_fails_closed_on_malformed_budgets_json(tmp_path: Path) -> None:
    db = str(tmp_path / "gate.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_1", goal="Test"))

    (tmp_path / "budgets.json").write_text("{broken", encoding="utf-8")
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(
            {
                "tools": {"send_invoice": {"key_template": "invoice:{id}"}},
                "budgets": "budgets.json",
            }
        ),
        encoding="utf-8",
    )
    payload_file = tmp_path / "call.json"
    payload_file.write_text(
        json.dumps({"tool_name": "send_invoice", "tool_input": {"id": "1"}}),
        encoding="utf-8",
    )

    code, _, err = _run_cli(
        "--db",
        db,
        "gate",
        "--run-id",
        "run_1",
        "--config",
        str(gate_path),
        "--payload-file",
        str(payload_file),
    )
    assert code == 2
    assert "budget registry invalid" in err


def test_recovery_engine_and_resume_surface_exhausted_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = str(tmp_path / "resume.db")
    with SQLiteStorage(db) as store:
        store.create_run_started(Run(run_id="run_1", goal="Recover safely"))
        store.append_event("run_1", EventType.DEPENDENCY_DECLARED, {"resource": "ext:billing"})

    _seed_action(
        db,
        "run_1",
        "send_invoice",
        "invoice:acme:7",
        ActionStatus.STARTED,
        dep_scope="ext:billing",
    )
    _seed_action(
        db,
        "run_1",
        "send_invoice",
        "invoice:acme:7",
        ActionStatus.FAILED,
        dep_scope="ext:billing",
    )

    ledger_dir = tmp_path / "ledger"
    ledger = RecoveryLedger(FileLedgerBackend(str(ledger_dir)))
    ledger.record_attempt("run_1", dependency="ext:billing", max_attempts=1)

    budgets_path = tmp_path / "budgets.json"
    budgets_data = {
        "action_types": {"send_invoice": {"max_attempts": 1}},
        "dependency_budgets": {"ext:billing": 1},
    }
    budgets_path.write_text(json.dumps(budgets_data), encoding="utf-8")

    with SQLiteStorage(db) as store:
        engine = RecoveryEngine(store, ledger=ledger, dependency_budgets=budgets_data)
        decision = engine.assess("run_1")

    assert decision.budget_status is not None
    assert decision.budget_status["exhausted"] is True
    assert any("budget exhausted (action_type)" in r for r in decision.rationale)
    assert any(
        "recovery budget exhausted for dependency: ext:billing" in r for r in decision.rationale
    )
    assert any("budget exhausted (action_type)" in e for e in decision.contract.evidence)
    assert any("budget exhausted (dependency)" in e for e in decision.contract.evidence)

    monkeypatch.setenv("CONTINUUM_LEDGER_DIR", str(ledger_dir))
    monkeypatch.setattr("continuum.budgets.DEFAULT_BUDGETS_PATH", str(budgets_path))
    code, out, _ = _run_cli("--db", db, "--json", "resume", "run_1")
    assert code == ExitCode.REQUIRES_HUMAN
    resumed = json.loads(out)
    assert resumed["budget_status"]["exhausted"] is True
    assert resumed["budget_status"]["exhausted_budgets"]


def test_check_action_budgets_rejects_invalid_budget_mode() -> None:
    from continuum.gate import GateConfigError, check_action_budgets

    with pytest.raises(GateConfigError, match="budget_mode"):
        check_action_budgets(
            "send_invoice",
            {},
            run_id="run_1",
            budgets={"action_types": {"send_invoice": {"max_attempts": 1}}},
            budget_mode="invalid_mode",
        )


def test_check_action_budgets_skips_unconfigured_unused_dependency_with_ledger(
    tmp_path: Path,
) -> None:
    from continuum.gate import check_action_budgets

    ledger = RecoveryLedger(FileLedgerBackend(str(tmp_path / "ledger")))
    result = check_action_budgets(
        "send_invoice",
        {},
        run_id="run_1",
        budgets={"action_types": {"send_invoice": {"max_attempts": 2}}},
        recovery_ledger=ledger,
        dependency="ext:billing",
    )
    assert result is not None
    assert [c["budget_type"] for c in result["checks"]] == ["action_type"]
    assert result["exhausted"] is False


def test_check_action_budgets_dependency_without_ledger() -> None:
    from continuum.gate import check_action_budgets

    result = check_action_budgets(
        "send_invoice",
        {},
        run_id="run_1",
        budgets={
            "action_types": {"send_invoice": {"max_attempts": 2}},
            "dependency_budgets": {"ext:billing": 3},
        },
        recovery_ledger=None,
        dependency="ext:billing",
    )
    assert result is not None
    dep_checks = [c for c in result["checks"] if c["budget_type"] == "dependency"]
    assert len(dep_checks) == 1
    assert dep_checks[0] == {
        "budget_type": "dependency",
        "target": "ext:billing",
        "attempts": 0,
        "limit": 3,
        "remaining": 3,
        "escalated": False,
        "exhausted": False,
    }

    zero_result = check_action_budgets(
        "send_invoice",
        {},
        run_id="run_1",
        budgets={
            "action_types": {"send_invoice": {"max_attempts": 2}},
            "dependency_budgets": {"ext:billing": 0},
        },
        recovery_ledger=None,
        dependency="ext:billing",
    )
    assert zero_result is not None
    assert zero_result["exhausted"] is True
    zero_dep = [c for c in zero_result["checks"] if c["budget_type"] == "dependency"][0]
    assert zero_dep["exhausted"] is True
