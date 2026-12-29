"""Unit tests covering FatigueContract, loading, evaluation, signals, and advisory (issue #2166)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from continuum.events import EventType
from continuum.models import Origin, Run
from continuum.recovery.fatigue import (
    DEFAULT_COMPLEXITY_FLOOR,
    DEFAULT_MIN_BATCH_SIZE,
    DEFAULT_MIN_DECISION_SECONDS,
    FatigueContract,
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


def _store(tmp_path: Path) -> SQLiteStorage:
    s = SQLiteStorage(str(tmp_path / "fatigue.db"))
    s.create_run(Run(run_id="r1", goal="g"))
    return s


@pytest.mark.parametrize("bad_value", [0, 0.0, -0.1, -10.5])
def test_fatigue_contract_validates_positive_min_decision_seconds(bad_value: float) -> None:
    with pytest.raises(ValidationError):
        FatigueContract(min_decision_seconds=bad_value)


@pytest.mark.parametrize("bad_value", [0, -1, -5])
def test_fatigue_contract_validates_min_batch_size(bad_value: int) -> None:
    with pytest.raises(ValidationError):
        FatigueContract(min_batch_size=bad_value)


@pytest.mark.parametrize("bad_floor", ["", "critical", "HIGH", "none"])
def test_fatigue_contract_validates_complexity_floor(bad_floor: str) -> None:
    with pytest.raises(ValidationError):
        FatigueContract(complexity_floor=bad_floor)


def test_fatigue_contract_trips_all_conditions_and_guards() -> None:
    cfg = FatigueContract(min_decision_seconds=2.0, min_batch_size=3, complexity_floor="medium")
    assert cfg.trips(item_count=3, complexity="high", decision_seconds=0.5) is True
    assert cfg.trips(item_count=4, complexity="medium", decision_seconds=1.99) is True
    assert cfg.trips(item_count=2, complexity="high", decision_seconds=0.5) is False
    assert cfg.trips(item_count=3, complexity="low", decision_seconds=0.5) is False
    assert cfg.trips(item_count=3, complexity="medium", decision_seconds=2.0) is False


def test_load_fatigue_contract_cases(tmp_path: Path) -> None:
    assert load_fatigue_contract(tmp_path / "missing.json") == FatigueContract()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid fatigue contract"):
        load_fatigue_contract(bad_json)

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_fatigue_contract(non_dict)

    invalid_schema = tmp_path / "schema.json"
    invalid_schema.write_text(json.dumps({"min_decision_seconds": -1}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_fatigue_contract(invalid_schema)

    good = tmp_path / "fatigue.json"
    good.write_text(
        json.dumps({"min_decision_seconds": 1.5, "min_batch_size": 4, "complexity_floor": "low"}),
        encoding="utf-8",
    )
    loaded = load_fatigue_contract(good)
    assert loaded.min_decision_seconds == 1.5
    assert loaded.min_batch_size == 4
    assert loaded.complexity_floor == "low"
    assert DEFAULT_MIN_DECISION_SECONDS > 0
    assert DEFAULT_MIN_BATCH_SIZE >= 1
    assert DEFAULT_COMPLEXITY_FLOOR in {"low", "medium", "high"}


def test_record_review_parked_payload_and_risk_validation(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        ev = record_review_parked(
            store, "r1", key="k1", action_type="db.drop", reason="destructive"
        )
        assert ev.type is EventType.REVIEW_PARKED
        assert ev.source is Origin.DETERMINISTIC
        assert ev.payload == {
            "key": "k1",
            "action_type": "db.drop",
            "reason": "destructive",
        }

        with_risk = record_review_parked(
            store,
            "r1",
            key="k2",
            action_type="email.send",
            reason="external",
            risk_score=0.75,
            source=Origin.HUMAN,
        )
        assert with_risk.payload["risk_score"] == 0.75
        assert with_risk.source is Origin.HUMAN

        for bad_score in (-0.1, 1.1, "0.5", None):
            if bad_score is None:
                continue
            with pytest.raises(ValueError, match="risk_score must be within"):
                record_review_parked(
                    store,
                    "r1",
                    key="bad",
                    action_type="x",
                    reason="y",
                    risk_score=bad_score,  # type: ignore[arg-type]
                )


def test_parked_tracking_deduplicates_and_evicts_on_settlement(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        record_review_parked(store, "r1", key="k1", action_type="send", reason="r1")
        record_review_parked(store, "r1", key="k1", action_type="send", reason="dup")
        record_review_parked(store, "r1", key="k2", action_type="send", reason="r2")
        record_review_parked(store, "r1", key="k3", action_type="send", reason="r3")
        assert open_parked_count(store, "r1") == 3

        store.append_event("r1", EventType.ACTION_RECONCILED, {"key": "k1"})
        assert open_parked_count(store, "r1") == 2

        store.append_event("r1", EventType.ACTION_COMPENSATED, {"key": "k2"})
        assert open_parked_count(store, "r1") == 1

        record_review_parked(store, "r1", key="k4", action_type="send", reason="r4")
        store.append_event("r1", EventType.REVIEW_BATCH_APPROVED, {"action_keys": ["k3"]})
        assert open_parked_count(store, "r1") == 1
        assert _open_parked_events(list(store.read_all_events("r1")))[0].payload["key"] == "k4"

        store.append_event("r1", EventType.REVIEW_BATCH_APPROVED, {})
        assert open_parked_count(store, "r1") == 0


def test_open_dwell_seconds_oldest_filtered_and_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    with _store(tmp_path) as store:
        assert open_dwell_seconds(store, "r1", now=t0) is None

        monkeypatch.setattr("continuum.storage.sqlite.utcnow", lambda: t0)
        record_review_parked(store, "r1", key="k1", action_type="send", reason="old")
        monkeypatch.setattr("continuum.storage.sqlite.utcnow", lambda: t0 + timedelta(seconds=60))
        record_review_parked(store, "r1", key="k2", action_type="send", reason="new")

        now = t0 + timedelta(seconds=200)
        assert open_dwell_seconds(store, "r1", now=now) == pytest.approx(200.0)
        assert open_dwell_seconds(store, "r1", action_keys=["k2"], now=now) == pytest.approx(140.0)
        assert open_dwell_seconds(store, "r1", action_keys=["missing"], now=now) is None
        naive_now = now.replace(tzinfo=None)
        assert open_dwell_seconds(store, "r1", now=naive_now) == pytest.approx(200.0)
        assert open_dwell_seconds(store, "r1", now=t0 - timedelta(seconds=5)) == 0.0


def test_evaluate_batch_non_batch_and_missing_dwell(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        ev = store.append_event("r1", EventType.TASK_UPDATED, {"step": 1})
        assert evaluate_batch(ev) is None
        unmeasured = store.append_event(
            "r1", EventType.REVIEW_BATCH_APPROVED, {"item_count": 3, "dwell_seconds": None}
        )
        assert evaluate_batch(unmeasured) is None


def test_evaluate_batch_fatigued_and_not_fatigued_readings(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        fatigued = store.append_event(
            "r1",
            EventType.REVIEW_BATCH_APPROVED,
            {
                "item_count": 4,
                "complexity": "high",
                "dwell_seconds": 2.0,
                "decision_seconds": 0.25,
            },
        )
        reading = evaluate_batch(fatigued)
        assert reading is not None
        assert reading.fatigued is True
        assert reading.batch_event_id == fatigued.event_id
        assert reading.item_count == 4
        assert reading.complexity == "high"
        assert reading.dwell_seconds == 2.0
        assert reading.decision_seconds == 0.25
        assert reading.threshold_seconds == pytest.approx(0.5)
        assert "under the" in reading.reason

        not_fatigued = store.append_event(
            "r1",
            EventType.REVIEW_BATCH_APPROVED,
            {
                "item_count": 1,
                "complexity": "low",
                "dwell_seconds": 45.0,
                "decision_seconds": 45.0,
            },
        )
        ok = evaluate_batch(not_fatigued)
        assert ok is not None
        assert ok.fatigued is False
        assert "within the" in ok.reason


def test_record_batch_approval_validation_and_decision_seconds(tmp_path: Path) -> None:
    with _store(tmp_path) as store:
        with pytest.raises(ValueError, match="item_count"):
            record_batch_approval(store, "r1", item_count=0, reviewer="alice")
        with pytest.raises(ValueError, match="reviewer"):
            record_batch_approval(store, "r1", item_count=1, reviewer="")

        cfg = FatigueContract(min_decision_seconds=5.0, min_batch_size=2, complexity_floor="medium")
        batch, signal = record_batch_approval(
            store,
            "r1",
            item_count=4,
            reviewer="alice",
            complexity="high",
            dwell_seconds=2.0,
            contract=cfg,
            claimed_reviewer="self-claimed",
            action_keys=["k1", "k2"],
        )
        assert signal is not None
        assert batch.payload["decision_seconds"] == pytest.approx(0.5)
        assert batch.payload["claimed_reviewer"] == "self-claimed"
        assert batch.payload["action_keys"] == ["k1", "k2"]
        assert signal.payload["batch_event_id"] == batch.event_id
        assert signal.payload["reason"]
        assert signal.payload["claimed_reviewer"] == "self-claimed"

        _, second = record_batch_approval(
            store, "r1", item_count=4, reviewer="alice", batch_event=batch, contract=cfg
        )
        assert second is None


def test_record_batch_approval_signal_emission_contract_fallback_and_unmeasured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _store(tmp_path) as store:
        cfg = FatigueContract(min_decision_seconds=5.0, min_batch_size=2, complexity_floor="low")
        batch, signal = record_batch_approval(
            store,
            "r1",
            item_count=4,
            reviewer="alice",
            complexity="high",
            dwell_seconds=2.0,
            contract=cfg,
        )
        assert signal is not None
        assert batch.payload["decision_seconds"] == pytest.approx(0.5)
        signals = [
            e for e in store.read_all_events("r1") if e.type is EventType.FATIGUE_SIGNAL_RECORDED
        ]
        assert len(signals) == 1

        no_signal, unmeasured_signal = record_batch_approval(
            store, "r1", item_count=2, reviewer="bob", contract=cfg
        )
        assert unmeasured_signal is None
        assert no_signal.payload["dwell_seconds"] is None
        assert no_signal.payload["decision_seconds"] is None

        def _broken_contract() -> FatigueContract:
            raise ValueError("bad contract")

        monkeypatch.setattr("continuum.recovery.fatigue.load_fatigue_contract", _broken_contract)
        fallback_batch, fallback_signal = record_batch_approval(
            store, "r1", item_count=3, reviewer="carol", dwell_seconds=1.0
        )
        assert fallback_signal is not None
        assert "bad contract" in fallback_batch.payload["contract_error"]


def test_fatigue_advisory_storage_failure_contract_fallback_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _BrokenStore:
        def read_all_events(self, run_id: str) -> Any:
            raise RuntimeError("disk offline")

    broken_adv = fatigue_advisory(_BrokenStore(), "r1")  # type: ignore[arg-type]
    assert broken_adv["status"] == "unavailable"
    assert "disk offline" in broken_adv["error"]
    assert "unavailable" in advisory_text(broken_adv)
    assert "disk offline" in advisory_text(broken_adv)

    with _store(tmp_path) as store:
        record_review_parked(store, "r1", key="k1", action_type="send", reason="r1")

        def _broken_contract() -> FatigueContract:
            raise ValueError("invalid")

        monkeypatch.setattr("continuum.recovery.fatigue.load_fatigue_contract", _broken_contract)
        default_adv = fatigue_advisory(store, "r1")
        assert default_adv["threshold_seconds"] == DEFAULT_MIN_DECISION_SECONDS

        cfg = FatigueContract(min_decision_seconds=5.0, min_batch_size=2, complexity_floor="low")
        record_batch_approval(
            store, "r1", item_count=2, reviewer="a", dwell_seconds=2.0, contract=cfg
        )
        record_batch_approval(
            store, "r1", item_count=4, reviewer="b", dwell_seconds=4.0, contract=cfg
        )
        adv = fatigue_advisory(store, "r1", contract=cfg)
        assert adv["status"] == "ok"
        assert adv["fatigued"] is True
        assert adv["items_parked"] == 1
        assert adv["batches_approved"] == 2
        assert adv["items_approved"] == 6
        assert adv["fatigue_signals"] == 2
        assert adv["median_decision_seconds"] == pytest.approx(1.0)
        assert adv["threshold_seconds"] == 5.0
        assert adv["latest_signal"] is not None
        assert adv["latest_signal"]["reviewer"] == "b"
        assert "WARNING" in advisory_text(adv)
        assert "2 signal(s)" in advisory_text(adv)
        assert "1.000s" in advisory_text(adv)
        assert "5.0s" in advisory_text(adv)


def test_advisory_text_ok_and_no_batches() -> None:
    assert advisory_text({"status": "ok", "batches_approved": 0}) == (
        "Reviewer fatigue: no batch approvals recorded yet."
    )
    ok = {
        "status": "ok",
        "batches_approved": 3,
        "fatigued": False,
        "fatigue_signals": 0,
        "median_decision_seconds": 1.5,
        "threshold_seconds": 0.5,
    }
    text = advisory_text(ok)
    assert "ok, 3 batch approval(s)" in text
    assert "1.500s" in text
    assert "0.5s" in text
    assert advisory_text(
        {"status": "ok", "batches_approved": 1, "median_decision_seconds": None}
    ) == (
        "Reviewer fatigue: ok, 1 batch approval(s), median decision unmeasured per item "
        "within the Nones bound."
    )
