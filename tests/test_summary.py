"""Unit tests for informed retry block, attempt lesson, caps, and rendering (issue #2163)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from continuum.events import EventType
from continuum.models import (
    Action,
    ActionStatus,
    Run,
    StateStatus,
    StateValidationResult,
)
from continuum.models import Component as StateComponent
from continuum.models import ComponentValidationEntry as StateStatusEntry
from continuum.recovery.summary import (
    ATTEMPT_LESSON_FIELD_CAP,
    ATTEMPT_LESSON_TOTAL_CAP,
    INFORMED_RETRY_CAP_BYTES,
    _fit,
    build_attempt_lesson,
    build_informed_retry,
    render_attempt_lesson,
    render_informed_retry,
)
from continuum.storage import SQLiteStorage


def _store(tmp_path: Path) -> SQLiteStorage:
    s = SQLiteStorage(str(tmp_path / "summary.db"))
    s.create_run(Run(run_id="r1", goal="g"))
    return s


def _valid_report(entries: list[StateStatusEntry] | None = None) -> StateValidationResult:
    return StateValidationResult(run_id="r1", statuses=entries or [])


def _entry(
    component: StateComponent,
    status: StateStatus = StateStatus.STALE,
    *,
    component_id: str = "",
    detail: str = "",
) -> StateStatusEntry:
    return StateStatusEntry(
        component=component,
        component_id=component_id,
        status=status,
        detail=detail,
    )


def test_build_informed_retry_returns_none_when_clean(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        assert build_informed_retry(store, "r1", validation_report=_valid_report()) is None


def test_build_informed_retry_collects_counts_steps_settlements_and_failures(
    tmp_path: Path,
) -> None:
    with _store(tmp_path) as store:
        store.append_event(
            "r1",
            EventType.RECOVERY_STARTED,
            {
                "mode": "replay",
                "plan": [{"action_name": f"step_{i}"} for i in range(9)]
                + [{"kind": "verify", "target": "db"}, {"kind": "cleanup"}],
            },
        )
        store.append_event("r1", EventType.RECOVERY_COMPLETED, {})
        store.append_event("r1", EventType.RECOVERY_BLOCKED, {})
        store.append_event(
            "r1",
            EventType.ACTION_COMPENSATED,
            {"action_id": "act-c", "action_type": "refund"},
        )
        for i in range(7):
            store.append_event(
                "r1",
                EventType.ACTION_RECONCILED,
                {
                    "action_id": f"act-{i}",
                    "action_type": "email",
                    "status": "completed" if i % 2 == 0 else "failed",
                },
            )
        failures = [
            _entry(
                StateComponent.FINDING,
                component_id=f"f{i}",
                detail=f"detail {i}",
            )
            for i in range(10)
        ]
        uncertain = [
            Action(
                action_id="act-uncertain-001",
                run_id="r1",
                action_type="post_hook",
                status=ActionStatus.UNKNOWN,
            )
        ]
        block = build_informed_retry(
            store,
            "r1",
            validation_report=_valid_report(failures),
            uncertain_actions=uncertain,
        )
        assert block is not None
        assert block["attempts"] == 1
        assert block["completed_recoveries"] == 1
        assert block["blocked_recoveries"] == 1
        assert block["compensations"] == 1
        assert block["last_attempt_mode"] == "replay"
        assert block["last_attempt_steps"] == [
            "step_3",
            "step_4",
            "step_5",
            "step_6",
            "step_7",
            "step_8",
            "verify:db",
            "cleanup",
        ]
        assert len(block["settled_effects"]) == 5
        assert block["settled_effects"][-1]["action_id"] == "act-6"
        assert block["settled_effects"][-1]["occurred"] is True
        assert any(effect["occurred"] is False for effect in block["settled_effects"])
        assert len(block["current_failures"]) == 8
        assert block["current_failures"][-1] == {
            "component": "finding",
            "id": "f9",
            "status": "stale",
            "detail": "detail 9",
        }
        assert block["avoid"]
        assert len(block["avoid"]) <= 6
        assert block["avoid"] == sorted(block["avoid"])
        from continuum.recovery.summary import _avoid_rules

        split_rules = _avoid_rules(failures[:2], uncertain)
        assert any("reconcile before any retry" in rule for rule in split_rules)


def test_build_informed_retry_plan_step_variants_and_avoid_rules(tmp_path: Path) -> None:
    from continuum.recovery.summary import _avoid_rules

    with _store(tmp_path) as store:
        store.append_event(
            "r1",
            EventType.RECOVERY_STARTED,
            {
                "mode": "replay",
                "plan": [
                    {"action_name": "named"},
                    {"kind": "verify", "target": "db"},
                    {"kind": "cleanup"},
                ],
            },
        )
        block = build_informed_retry(store, "r1", validation_report=_valid_report())
        assert block is not None
        assert block["last_attempt_steps"] == ["named", "verify:db", "cleanup"]

    failures = [
        _entry(StateComponent.EXTERNAL_DEPENDENCY, component_id="stripe"),
        _entry(StateComponent.EVIDENCE, component_id="ev"),
        _entry(StateComponent.FINDING, component_id="f"),
        _entry(StateComponent.GOAL),
        _entry(StateComponent.MODEL),
        _entry(StateComponent.APPROVAL),
        _entry(StateComponent.PROGRESS, detail="missing"),
    ]
    rules = _avoid_rules(failures, [])
    assert any("re-pin with --env" in rule for rule in rules)
    assert any("re-derive from its source" in rule for rule in rules)
    assert any("restate it before continuing work" in rule for rule in rules)
    assert any("confirm which model resumes" in rule for rule in rules)
    assert any("obtain a fresh one" in rule for rule in rules)
    assert rules == sorted(rules)
    assert len(rules) == 6
    default_rule = _avoid_rules([_entry(StateComponent.PROGRESS, detail="missing")], [])
    assert default_rule == ["progress: needs repair (missing)"]


def test_fit_eviction_order_and_size_cap() -> None:
    big = "x" * 300
    block: dict[str, Any] = {
        "attempts": 1,
        "avoid": [f"avoid-{i} {big}" for i in range(6)],
        "current_failures": [
            {"component": "finding", "id": f"f{i}", "status": "stale", "detail": big}
            for i in range(3)
        ],
        "settled_effects": [
            {"action_id": f"a{i}", "action_type": "t", "occurred": True} for i in range(3)
        ],
        "last_attempt_steps": [f"step-{i} {big}" for i in range(3)],
    }
    fitted = _fit(block)
    assert len(json.dumps(fitted, sort_keys=True).encode()) <= INFORMED_RETRY_CAP_BYTES
    assert len(fitted["avoid"]) == 4
    assert len(fitted["current_failures"]) <= 3
    assert fitted["settled_effects"] == block["settled_effects"]
    assert fitted["last_attempt_steps"] == block["last_attempt_steps"]

    huge = {
        "avoid": ["a" * 500],
        "current_failures": [
            {"component": "finding", "id": f"f{i}", "status": "stale", "detail": "d" * 1000}
            for i in range(5)
        ],
        "settled_effects": [],
        "last_attempt_steps": [],
    }
    trimmed = _fit(huge)
    assert len(json.dumps(trimmed, sort_keys=True).encode()) <= INFORMED_RETRY_CAP_BYTES
    assert 0 < len(trimmed["current_failures"]) < 5


def test_build_informed_retry_size_fitting(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        big_detail = "d" * 1200
        failures = [
            _entry(StateComponent.FINDING, component_id=f"f{i}", detail=big_detail)
            for i in range(10)
        ]
        block = build_informed_retry(store, "r1", validation_report=_valid_report(failures))
        assert block is not None
        assert len(block["current_failures"]) <= 8
        assert len(json.dumps(block, sort_keys=True).encode()) <= INFORMED_RETRY_CAP_BYTES


def test_build_attempt_lesson_fields_caps_and_determinism(tmp_path: Path) -> None:
    statuses = [
        _entry(
            StateComponent.EXTERNAL_DEPENDENCY,
            component_id="redis",
            detail="x" * 700,
        ),
        _entry(StateComponent.EVIDENCE, component_id="ev1", detail="stale source"),
        _entry(StateComponent.FINDING, component_id="f1", detail="other detail"),
    ]
    decision = SimpleNamespace(
        run_id="r1",
        rationale=["hypothesis failed" + "!" * 700, "second rationale"],
        validation=SimpleNamespace(report=_valid_report(statuses)),
        uncertain_actions=[],
    )
    scars = [
        Action(
            action_id=f"act-{i}",
            run_id="r1",
            action_type="call",
            status=ActionStatus.UNKNOWN,
        )
        for i in range(20)
    ]
    fixed_now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    l1 = build_attempt_lesson(
        decision, uncertain_actions=scars, ledger_entries=[1, 2], now=fixed_now
    )
    l2 = build_attempt_lesson(
        decision, uncertain_actions=scars, ledger_entries=[1, 2], now=fixed_now
    )
    assert l1.attempt_id == l2.attempt_id
    assert len(l1.attempt_id) == 16
    assert l1.falsified == ("hypothesis failed" + "!" * 700)[:ATTEMPT_LESSON_FIELD_CAP]
    assert l1.env_delta == ("x" * 700)[:ATTEMPT_LESSON_FIELD_CAP]
    assert l1.scar_action_ids == [f"act-{i}" for i in range(16)]
    assert l1.next_avoid
    assert len(l1.source_evidence) == 3
    assert all(len(item) <= ATTEMPT_LESSON_FIELD_CAP for item in l1.source_evidence)
    assert l1.created_at == fixed_now

    fallback_statuses = [_entry(StateComponent.EVIDENCE, component_id="ev", detail="fallback")]
    fallback = build_attempt_lesson(
        SimpleNamespace(
            run_id="r1",
            rationale=[],
            validation=SimpleNamespace(report=_valid_report(fallback_statuses)),
        ),
        now=fixed_now,
    )
    assert fallback.falsified == "attempt did not achieve its goal"
    assert fallback.env_delta == "fallback"


def test_build_attempt_lesson_total_size_trimming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    statuses = [
        _entry(StateComponent.EXTERNAL_DEPENDENCY, component_id=f"e{i}", detail="d" * 1000)
        for i in range(20)
    ]
    decision = SimpleNamespace(
        run_id="r1",
        rationale=["r" * 2000],
        validation=SimpleNamespace(report=_valid_report(statuses)),
    )
    scars = [
        Action(
            action_id="s" * 1000,
            run_id="r1",
            action_type="call",
            status=ActionStatus.UNKNOWN,
        )
        for _ in range(20)
    ]
    lesson = build_attempt_lesson(
        decision, uncertain_actions=scars, ledger_entries=[], now=datetime(2026, 12, 27, tzinfo=UTC)
    )
    assert len(json.dumps(lesson.model_dump(mode="json"), sort_keys=True).encode()) <= (
        ATTEMPT_LESSON_TOTAL_CAP
    )
    assert len(lesson.source_evidence) <= 8

    import continuum.security.hashing as hashing

    monkeypatch.setattr(hashing, "stable_hash", lambda _: "")
    fallback = build_attempt_lesson(
        SimpleNamespace(run_id="r1", rationale=[], validation=None),
        now=datetime(2026, 12, 27, tzinfo=UTC),
    )
    assert fallback.attempt_id == "attempt_1"


def test_render_attempt_lesson_model_and_dict(tmp_path: Path) -> None:
    decision = SimpleNamespace(
        run_id="r1",
        rationale=["bad premise"],
        validation=SimpleNamespace(
            report=_valid_report(
                [
                    _entry(
                        StateComponent.EXTERNAL_DEPENDENCY,
                        component_id="redis",
                        detail="env detail",
                    ),
                    _entry(StateComponent.EVIDENCE, component_id="e1", detail="e1"),
                    _entry(StateComponent.EVIDENCE, component_id="e2", detail="e2"),
                    _entry(StateComponent.EVIDENCE, component_id="e3", detail="e3"),
                    _entry(StateComponent.EVIDENCE, component_id="e4", detail="e4"),
                ]
            )
        ),
    )
    scars = [
        Action(
            action_id=f"act-{i}",
            run_id="r1",
            action_type="call",
            status=ActionStatus.UNKNOWN,
        )
        for i in range(8)
    ]
    lesson = build_attempt_lesson(
        decision, uncertain_actions=scars, now=datetime(2026, 12, 27, tzinfo=UTC)
    )
    lines_model = render_attempt_lesson(lesson)
    lines_dict = render_attempt_lesson(lesson.model_dump(mode="json"))
    assert lines_model == lines_dict
    assert lines_model[0].startswith(f"attempt {lesson.attempt_id}: bad premise")
    assert "env delta: env detail" in lines_model
    scar_line = next(line for line in lines_model if line.startswith("scar actions:"))
    assert scar_line.count("act-") == 5
    assert next(line for line in lines_model if line.startswith("next avoid:"))
    evidence_lines = [line for line in lines_model if line.startswith("evidence:")]
    assert len(evidence_lines) == 3
    # Defensive fallback for non-model, non-dict inputs.
    assert render_attempt_lesson(SimpleNamespace(attempt_id="", falsified="fallback")) == [
        "falsified: fallback"
    ]


def test_render_informed_retry_all_sections(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        store.append_event(
            "r1",
            EventType.RECOVERY_STARTED,
            {"mode": "replay", "plan": [{"action_name": "step_a"}]},
        )
        store.append_event("r1", EventType.RECOVERY_COMPLETED, {})
        store.append_event("r1", EventType.RECOVERY_BLOCKED, {})
        store.append_event(
            "r1", EventType.ACTION_COMPENSATED, {"action_id": "act-c", "action_type": "refund"}
        )
        store.append_event(
            "r1",
            EventType.ACTION_RECONCILED,
            {"action_id": "act-1", "action_type": "email", "status": "completed"},
        )
        store.append_event(
            "r1",
            EventType.ACTION_RECONCILED,
            {"action_id": "act-2", "action_type": "charge", "status": "failed"},
        )
        failures = [
            _entry(StateComponent.FINDING, component_id="f1", detail="still stale"),
        ]
        block = build_informed_retry(
            store,
            "r1",
            validation_report=_valid_report(failures),
            uncertain_actions=[
                Action(
                    action_id="act-uncertain-001",
                    run_id="r1",
                    action_type="post_hook",
                    status=ActionStatus.UNKNOWN,
                )
            ],
        )
        assert block is not None
        lines = render_informed_retry(block)
        rendered = "\n".join(lines)
        assert "previous attempt(s): 1" in rendered
        assert "last plan mode: replay" in rendered
        assert "planned then: step_a" in rendered
        assert "recoveries completed: 1" in rendered
        assert "recoveries blocked: 1" in rendered
        assert "compensations applied: 1" in rendered
        assert "settled email: effect confirmed present" in rendered
        assert "settled charge: absence confirmed" in rendered
        assert "still failing: finding:f1 (still stale)" in rendered
        assert "avoid repeating:" in rendered
        assert "provenance:" in rendered
