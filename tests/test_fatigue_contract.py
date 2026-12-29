"""Unit tests for reviewer fatigue contract validation, tracking, and advisory (issue #2166).

Covers ``src/continuum/recovery/fatigue.py`` using real ``SQLiteStorage``,
events, and Pydantic models following the patterns in ``tests/test_webhooks.py``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from continuum.events import Event, EventType
from continuum.models import Origin, Run, utcnow
from continuum.recovery.fatigue import (
    DEFAULT_COMPLEXITY_FLOOR,
    DEFAULT_MIN_BATCH_SIZE,
    DEFAULT_MIN_DECISION_SECONDS,
    FatigueContract,
    FatigueReading,
    _open_parked_events,
    advisory_text,
    evaluate_batch,
    fatigue_advisory,
    load_fatigue_contract,
    open_dwell_seconds,
    open_parked_count,
    record_batch_approval,
    record_review_parked,
)
from continuum.storage import SQLiteStorage


@pytest.fixture
def store() -> Iterator[SQLiteStorage]:
    with SQLiteStorage(":memory:") as storage:
        storage.create_run(Run(run_id="run_1", goal="fatigue test"))
        storage.append_event("run_1", EventType.RUN_STARTED, {"goal": "fatigue test"})
        yield storage


def _events(storage: SQLiteStorage, kind: EventType) -> list[Event]:
    return [e for e in storage.read_all_events("run_1") if e.type is kind]


# --- FatigueContract validation --------------------------------------------- #


@pytest.mark.parametrize("bad_value", [0, 0.0, -0.1, -10.5])
def test_fatigue_contract_validates_positive_min_decision_seconds(bad_value: float) -> None:
    with pytest.raises(ValidationError):
        FatigueContract(min_decision_seconds=bad_value)


@pytest.mark.parametrize("bad_value", [0, -1, -5])
def test_fatigue_contract_validates_min_batch_size(bad_value: int) -> None:
    with pytest.raises(ValidationError):
        FatigueContract(min_batch_size=bad_value)


@pytest.mark.parametrize("bad_floor", ["", "critical", "HIGH", "none", "unknown"])
def test_fatigue_contract_validates_complexity_floor(bad_floor: str) -> None:
    with pytest.raises(ValidationError, match="complexity_floor must be one of"):
        FatigueContract(complexity_floor=bad_floor)


@pytest.mark.parametrize(
    ("floor", "complexity", "item_count", "decision_seconds"),
    [
        ("high", "high", 2, 0.49),
        ("medium", "medium", 3, 0.1),
        ("medium", "high", 2, 0.0),
        ("low", "low", 5, 0.25),
    ],
)
def test_fatigue_contract_trips_all_conditions(
    floor: str,
    complexity: str,
    item_count: int,
    decision_seconds: float,
) -> None:
    contract = FatigueContract(
        min_decision_seconds=0.5,
        min_batch_size=2,
        complexity_floor=floor,
    )
    assert contract.trips(
        item_count=item_count,
        complexity=complexity,
        decision_seconds=decision_seconds,
    )


@pytest.mark.parametrize("item_count", [0, 1])
def test_fatigue_contract_not_trips_batch_too_small(item_count: int) -> None:
    contract = FatigueContract(min_batch_size=2, complexity_floor="low", min_decision_seconds=1.0)
    assert not contract.trips(item_count=item_count, complexity="high", decision_seconds=0.01)


@pytest.mark.parametrize(
    ("floor", "complexity"),
    [
        ("high", "medium"),
        ("high", "low"),
        ("medium", "low"),
        ("low", "unrecognized"),
    ],
)
def test_fatigue_contract_not_trips_complexity_below_floor(floor: str, complexity: str) -> None:
    contract = FatigueContract(min_batch_size=2, complexity_floor=floor, min_decision_seconds=1.0)
    assert not contract.trips(item_count=5, complexity=complexity, decision_seconds=0.01)


@pytest.mark.parametrize("decision_seconds", [0.5, 0.5001, 2.0, 60.0])
def test_fatigue_contract_not_trips_decision_slow_enough(decision_seconds: float) -> None:
    contract = FatigueContract(min_batch_size=2, complexity_floor="high", min_decision_seconds=0.5)
    assert not contract.trips(item_count=4, complexity="high", decision_seconds=decision_seconds)


# --- load_fatigue_contract -------------------------------------------------- #


def test_load_fatigue_contract_absent_file_returns_defaults(tmp_path: Path) -> None:
    contract = load_fatigue_contract(tmp_path / "missing_fatigue.json")
    assert contract.min_decision_seconds == DEFAULT_MIN_DECISION_SECONDS
    assert contract.min_batch_size == DEFAULT_MIN_BATCH_SIZE
    assert contract.complexity_floor == DEFAULT_COMPLEXITY_FLOOR


@pytest.mark.parametrize("raw", ["not json", "{bad", ""])
def test_load_fatigue_contract_rejects_invalid_json(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "fatigue.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid fatigue contract"):
        load_fatigue_contract(path)


@pytest.mark.parametrize("raw", ["[]", '"text"', "42", "true", "null"])
def test_load_fatigue_contract_rejects_non_object(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "fatigue.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_fatigue_contract(path)


@pytest.mark.parametrize(
    "payload",
    [
        {"min_decision_seconds": 0},
        {"min_batch_size": 0},
        {"complexity_floor": "extreme"},
        {"unknown_field": 123},
    ],
)
def test_load_fatigue_contract_rejects_invalid_schema(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    path = tmp_path / "fatigue.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_fatigue_contract(path)


# --- record_review_parked --------------------------------------------------- #


def test_record_review_parked_creates_event(store: SQLiteStorage) -> None:
    ev_no_risk = record_review_parked(
        store,
        "run_1",
        key="k1",
        action_type="db.drop",
        reason="destructive",
    )
    assert ev_no_risk.type is EventType.REVIEW_PARKED
    assert ev_no_risk.source is Origin.DETERMINISTIC
    assert ev_no_risk.payload == {
        "key": "k1",
        "action_type": "db.drop",
        "reason": "destructive",
    }

    ev_with_risk = record_review_parked(
        store,
        "run_1",
        key="k2",
        action_type="email.send",
        reason="external",
        risk_score=0.75,
        source=Origin.HUMAN,
    )
    assert ev_with_risk.payload["risk_score"] == 0.75
    assert ev_with_risk.source is Origin.HUMAN


@pytest.mark.parametrize("bad_score", [-0.01, 1.01, 2.0, "0.5"])
def test_record_review_parked_validates_risk_score(store: SQLiteStorage, bad_score: Any) -> None:
    with pytest.raises(ValueError, match="risk_score must be within"):
        record_review_parked(
            store,
            "run_1",
            key="k_bad",
            action_type="http.post",
            reason="risk check",
            risk_score=bad_score,
        )


# --- _open_parked_events / open_parked_count / open_dwell_seconds ----------- #


def test_open_parked_events_deduplicates_by_key(store: SQLiteStorage) -> None:
    first = record_review_parked(store, "run_1", key="dup", action_type="a", reason="first")
    record_review_parked(store, "run_1", key="dup", action_type="a", reason="second")
    record_review_parked(store, "run_1", key="other", action_type="b", reason="other")

    open_events = _open_parked_events(list(store.read_all_events("run_1")))
    assert [e.payload["key"] for e in open_events] == ["dup", "other"]
    assert open_events[0].event_id == first.event_id


@pytest.mark.parametrize(
    "settlement_type",
    [EventType.ACTION_RECONCILED, EventType.ACTION_COMPENSATED],
)
def test_open_parked_events_evicts_on_reconciled(
    store: SQLiteStorage, settlement_type: EventType
) -> None:
    record_review_parked(store, "run_1", key="k1", action_type="a", reason="r1")
    record_review_parked(store, "run_1", key="k2", action_type="b", reason="r2")
    store.append_event("run_1", settlement_type, {"key": "k1"})

    open_events = _open_parked_events(list(store.read_all_events("run_1")))
    assert [e.payload["key"] for e in open_events] == ["k2"]


def test_open_parked_events_evicts_on_batch_approved(store: SQLiteStorage) -> None:
    record_review_parked(store, "run_1", key="k1", action_type="a", reason="r1")
    record_review_parked(store, "run_1", key="k2", action_type="b", reason="r2")
    record_review_parked(store, "run_1", key="k3", action_type="c", reason="r3")

    # Targeted eviction when action_keys list is present
    store.append_event(
        "run_1",
        EventType.REVIEW_BATCH_APPROVED,
        {"item_count": 2, "action_keys": ["k1", "k3"]},
    )
    open_after_targeted = _open_parked_events(list(store.read_all_events("run_1")))
    assert [e.payload["key"] for e in open_after_targeted] == ["k2"]

    # Full clear when action_keys is missing
    store.append_event("run_1", EventType.REVIEW_BATCH_APPROVED, {"item_count": 1})
    open_after_clear = _open_parked_events(list(store.read_all_events("run_1")))
    assert open_after_clear == []


def test_open_parked_count(store: SQLiteStorage) -> None:
    assert open_parked_count(store, "run_1") == 0
    record_review_parked(store, "run_1", key="k1", action_type="a", reason="r")
    record_review_parked(store, "run_1", key="k1", action_type="a", reason="dup")
    record_review_parked(store, "run_1", key="k2", action_type="b", reason="r")
    assert open_parked_count(store, "run_1") == 2
    store.append_event("run_1", EventType.ACTION_RECONCILED, {"key": "k1"})
    assert open_parked_count(store, "run_1") == 1


def test_open_dwell_seconds_oldest_open(store: SQLiteStorage) -> None:
    ev_old = record_review_parked(store, "run_1", key="old", action_type="a", reason="r")
    record_review_parked(store, "run_1", key="new", action_type="b", reason="r")

    oldest_ts = ev_old.timestamp
    if oldest_ts.tzinfo is None:
        oldest_ts = oldest_ts.replace(tzinfo=UTC)
    now = oldest_ts + timedelta(seconds=12.5)
    dwell = open_dwell_seconds(store, "run_1", now=now)
    assert dwell is not None
    assert dwell == pytest.approx(12.5, abs=0.05)

    # Naive datetime `now` in the past clamps elapsed to 0.0
    past_naive = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
    assert open_dwell_seconds(store, "run_1", now=past_naive) == 0.0


def test_open_dwell_seconds_filters_by_keys(store: SQLiteStorage) -> None:
    ev1 = record_review_parked(store, "run_1", key="k1", action_type="a", reason="r1")
    ts1 = ev1.timestamp if ev1.timestamp.tzinfo else ev1.timestamp.replace(tzinfo=UTC)
    now = ts1 + timedelta(seconds=5.0)

    assert open_dwell_seconds(store, "run_1", action_keys=["missing"], now=now) is None
    filtered = open_dwell_seconds(store, "run_1", action_keys=["k1"], now=now)
    assert filtered is not None
    assert filtered == pytest.approx(5.0, abs=0.05)


def test_open_dwell_seconds_none_when_empty(store: SQLiteStorage) -> None:
    assert open_dwell_seconds(store, "run_1", now=utcnow()) is None


# --- evaluate_batch --------------------------------------------------------- #


def test_evaluate_batch_non_batch_event_returns_none(store: SQLiteStorage) -> None:
    ev = record_review_parked(store, "run_1", key="k1", action_type="a", reason="r")
    assert evaluate_batch(ev) is None


def test_evaluate_batch_missing_dwell_returns_none(store: SQLiteStorage) -> None:
    ev = store.append_event(
        "run_1",
        EventType.REVIEW_BATCH_APPROVED,
        {
            "item_count": 3,
            "reviewer": "alice",
            "complexity": "high",
            "dwell_seconds": None,
            "decision_seconds": None,
        },
        source=Origin.HUMAN,
    )
    assert evaluate_batch(ev) is None


def test_evaluate_batch_fatigued_reading(store: SQLiteStorage) -> None:
    contract = FatigueContract(min_decision_seconds=0.5, min_batch_size=2, complexity_floor="high")
    ev = store.append_event(
        "run_1",
        EventType.REVIEW_BATCH_APPROVED,
        {
            "item_count": 4,
            "reviewer": "alice",
            "complexity": "high",
            "dwell_seconds": 1.0,
            "decision_seconds": 0.25,
        },
        source=Origin.HUMAN,
    )
    reading = evaluate_batch(ev, contract=contract)
    assert isinstance(reading, FatigueReading)
    assert reading.fatigued is True
    assert reading.batch_event_id == ev.event_id
    assert reading.item_count == 4
    assert reading.complexity == "high"
    assert reading.dwell_seconds == 1.0
    assert reading.decision_seconds == 0.25
    assert reading.threshold_seconds == 0.5
    assert "under the 0.5s inspection bound" in reading.reason


def test_evaluate_batch_not_fatigued_reading(store: SQLiteStorage) -> None:
    contract = FatigueContract(min_decision_seconds=0.5, min_batch_size=2, complexity_floor="high")
    ev = store.append_event(
        "run_1",
        EventType.REVIEW_BATCH_APPROVED,
        {
            "item_count": 2,
            "reviewer": "bob",
            "complexity": "high",
            "dwell_seconds": 4.0,
            "decision_seconds": 2.0,
        },
        source=Origin.HUMAN,
    )
    reading = evaluate_batch(ev, contract=contract)
    assert isinstance(reading, FatigueReading)
    assert reading.fatigued is False
    assert reading.decision_seconds == 2.0
    assert "within the 0.5s bound" in reading.reason


# --- record_batch_approval -------------------------------------------------- #


@pytest.mark.parametrize(
    ("item_count", "reviewer", "match"),
    [
        (0, "alice", "item_count must be at least 1"),
        (-2, "alice", "item_count must be at least 1"),
        (2, "", "reviewer must be a non-empty string"),
        (2, None, "reviewer must be a non-empty string"),
    ],
)
def test_record_batch_approval_validates_inputs(
    store: SQLiteStorage,
    item_count: int,
    reviewer: Any,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        record_batch_approval(store, "run_1", item_count=item_count, reviewer=reviewer)


def test_record_batch_approval_computes_decision_seconds(
    store: SQLiteStorage,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad_cfg = tmp_path / "bad_fatigue.json"
    bad_cfg.write_text("{invalid", encoding="utf-8")
    monkeypatch.setattr("continuum.recovery.fatigue.DEFAULT_FATIGUE_PATH", bad_cfg)

    ev = record_review_parked(store, "run_1", key="k1", action_type="a", reason="r")
    ts = ev.timestamp if ev.timestamp.tzinfo else ev.timestamp.replace(tzinfo=UTC)
    now = ts + timedelta(seconds=6.0)

    with caplog.at_level(logging.WARNING):
        batch, signal = record_batch_approval(
            store,
            "run_1",
            item_count=3,
            reviewer="alice",
            claimed_reviewer="claimed_alice",
            action_keys=["k1"],
            now=now,
        )

    assert batch.type is EventType.REVIEW_BATCH_APPROVED
    assert batch.payload["dwell_seconds"] == pytest.approx(6.0, abs=0.05)
    assert batch.payload["decision_seconds"] == pytest.approx(2.0, abs=0.02)
    assert batch.payload["claimed_reviewer"] == "claimed_alice"
    assert "contract_error" in batch.payload
    assert signal is None
    assert "falling back to defaults" in caplog.text


def test_record_batch_approval_emits_signal_when_fatigued(store: SQLiteStorage) -> None:
    contract = FatigueContract(min_decision_seconds=1.0, min_batch_size=2, complexity_floor="high")
    batch, signal = record_batch_approval(
        store,
        "run_1",
        item_count=4,
        reviewer="alice",
        claimed_reviewer="caller_supplied",
        complexity="high",
        dwell_seconds=0.8,
        contract=contract,
    )
    assert batch.type is EventType.REVIEW_BATCH_APPROVED
    assert signal is not None
    assert signal.type is EventType.FATIGUE_SIGNAL_RECORDED
    assert signal.payload["batch_event_id"] == batch.event_id
    assert signal.payload["decision_seconds"] == pytest.approx(0.2)
    assert signal.payload["threshold_seconds"] == 1.0
    assert signal.payload["reviewer"] == "alice"
    assert signal.payload["claimed_reviewer"] == "caller_supplied"


def test_record_batch_approval_prevents_duplicate_signal(store: SQLiteStorage) -> None:
    contract = FatigueContract(min_decision_seconds=1.0, min_batch_size=2, complexity_floor="high")
    batch, first_signal = record_batch_approval(
        store,
        "run_1",
        item_count=3,
        reviewer="alice",
        complexity="high",
        dwell_seconds=0.3,
        contract=contract,
    )
    assert first_signal is not None

    _, second_signal = record_batch_approval(
        store,
        "run_1",
        item_count=3,
        reviewer="alice",
        complexity="high",
        batch_event=batch,
        contract=contract,
    )
    assert second_signal is None
    assert len(_events(store, EventType.FATIGUE_SIGNAL_RECORDED)) == 1


def test_record_batch_approval_idempotent_via_batch_event(store: SQLiteStorage) -> None:
    # Initial approval with no contract trip (low threshold)
    loose = FatigueContract(min_decision_seconds=0.05, min_batch_size=2, complexity_floor="high")
    batch, signal = record_batch_approval(
        store,
        "run_1",
        item_count=2,
        reviewer="alice",
        complexity="high",
        dwell_seconds=0.4,
        contract=loose,
    )
    assert signal is None
    assert len(_events(store, EventType.REVIEW_BATCH_APPROVED)) == 1

    # Re-evaluate the same batch event under a stricter contract without appending a second batch
    strict = FatigueContract(min_decision_seconds=0.5, min_batch_size=2, complexity_floor="high")
    returned_batch, signal_after = record_batch_approval(
        store,
        "run_1",
        item_count=2,
        reviewer="alice",
        complexity="high",
        batch_event=batch,
        contract=strict,
    )
    assert returned_batch.event_id == batch.event_id
    assert signal_after is not None
    assert len(_events(store, EventType.REVIEW_BATCH_APPROVED)) == 1
    assert len(_events(store, EventType.FATIGUE_SIGNAL_RECORDED)) == 1


# --- fatigue_advisory / advisory_text --------------------------------------- #


def test_fatigue_advisory_storage_failure_unavailable() -> None:
    class BrokenStorage:
        def read_all_events(self, run_id: str) -> list[Event]:
            raise RuntimeError("db offline")

    adv = fatigue_advisory(BrokenStorage(), "run_1")  # type: ignore[arg-type]
    assert adv == {
        "status": "unavailable",
        "error": "db offline",
        "fatigued": None,
        "items_parked": None,
        "batches_approved": None,
        "items_approved": None,
        "fatigue_signals": None,
        "median_decision_seconds": None,
        "threshold_seconds": None,
        "latest_signal": None,
    }


def test_fatigue_advisory_contract_fallback(
    store: SQLiteStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom() -> FatigueContract:
        raise ValueError("corrupt contract")

    monkeypatch.setattr("continuum.recovery.fatigue.load_fatigue_contract", _boom)
    adv = fatigue_advisory(store, "run_1")
    assert adv["status"] == "ok"
    assert adv["threshold_seconds"] == DEFAULT_MIN_DECISION_SECONDS


def test_fatigue_advisory_counts_and_median(store: SQLiteStorage) -> None:
    contract = FatigueContract(min_decision_seconds=0.5, min_batch_size=2, complexity_floor="high")
    record_review_parked(store, "run_1", key="k1", action_type="a", reason="r1")
    record_review_parked(store, "run_1", key="k2", action_type="b", reason="r2")

    # decision_seconds = 1.0, 0.2, 0.6 -> median = 0.6
    record_batch_approval(
        store, "run_1", item_count=2, reviewer="alice", dwell_seconds=2.0, contract=contract
    )
    _, sig = record_batch_approval(
        store, "run_1", item_count=2, reviewer="alice", dwell_seconds=0.4, contract=contract
    )
    record_batch_approval(
        store, "run_1", item_count=3, reviewer="bob", dwell_seconds=1.8, contract=contract
    )
    assert sig is not None

    adv = fatigue_advisory(store, "run_1", contract=contract)
    assert adv["status"] == "ok"
    assert adv["fatigued"] is True
    assert adv["items_parked"] == 2
    assert adv["batches_approved"] == 3
    assert adv["items_approved"] == 7
    assert adv["fatigue_signals"] == 1
    assert adv["median_decision_seconds"] == pytest.approx(0.6)
    assert adv["threshold_seconds"] == 0.5
    assert adv["latest_signal"] == sig.payload


def test_advisory_text_unavailable() -> None:
    assert (
        advisory_text({"status": "unavailable", "error": "disk error"})
        == "Reviewer fatigue: unavailable (disk error)."
    )
    assert advisory_text({"status": "unavailable"}) == "Reviewer fatigue: unavailable."


def test_advisory_text_no_batches() -> None:
    assert (
        advisory_text({"status": "ok", "batches_approved": 0})
        == "Reviewer fatigue: no batch approvals recorded yet."
    )


def test_advisory_text_fatigued() -> None:
    text = advisory_text(
        {
            "status": "ok",
            "fatigued": True,
            "batches_approved": 2,
            "fatigue_signals": 1,
            "median_decision_seconds": 0.25,
            "threshold_seconds": 0.5,
        }
    )
    assert text == (
        "Reviewer fatigue: WARNING, 1 signal(s) recorded; median decision "
        "0.250s per item against a 0.5s inspection bound. Advisory only."
    )


def test_advisory_text_ok() -> None:
    text = advisory_text(
        {
            "status": "ok",
            "fatigued": False,
            "batches_approved": 3,
            "fatigue_signals": 0,
            "median_decision_seconds": 1.25,
            "threshold_seconds": 0.5,
        }
    )
    assert text == (
        "Reviewer fatigue: ok, 3 batch approval(s), median decision 1.250s "
        "per item within the 0.5s bound."
    )
