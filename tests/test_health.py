"""Unit tests covering CadenceContract, liveness evaluation, and advisory text (issue #2159)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from continuum.actions import ActionLedger
from continuum.events import EventType
from continuum.models import Run
from continuum.recovery.health import (
    CadenceContract,
    advisory_for_storage,
    advisory_text,
    evaluate,
    load_cadence_contract,
    silence_seconds,
)
from continuum.storage import SQLiteStorage


@pytest.mark.parametrize(
    "bad_scopes",
    [
        {"": 10},
        {"   ": 10},
        {"open_claim": 0},
        {"open_claim": 1.5},
        {"otherwise": -5},
    ],
)
def test_cadence_contract_validates_phase_scopes(bad_scopes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CadenceContract(phase_scopes=bad_scopes)


def test_cadence_contract_threshold_for_phase_selection() -> None:
    cfg = CadenceContract(
        max_silence_seconds=500,
        phase_scopes={"open_claim": 60, "otherwise": 300},
    )
    assert cfg.threshold_for(True) == 60
    assert cfg.threshold_for(False) == 300
    fallback = CadenceContract(max_silence_seconds=400, phase_scopes={})
    assert fallback.threshold_for(True) == 400
    assert fallback.threshold_for(False) == 400


def test_load_cadence_contract_cases(tmp_path: Path) -> None:
    assert load_cadence_contract(tmp_path / "missing.json") == CadenceContract()

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid liveness contract"):
        load_cadence_contract(bad)

    non_obj = tmp_path / "list.json"
    non_obj.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load_cadence_contract(non_obj)

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps({"max_silence_seconds": 0}), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_cadence_contract(bad_schema)

    good = tmp_path / "liveness.json"
    good.write_text(
        json.dumps({"max_silence_seconds": 120, "phase_scopes": {"open_claim": 15}}),
        encoding="utf-8",
    )
    loaded = load_cadence_contract(good)
    assert loaded.max_silence_seconds == 120
    assert loaded.phase_scopes == {"open_claim": 15}


def test_evaluate_cases_and_negative_silence() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    cfg = CadenceContract(
        max_silence_seconds=100,
        phase_scopes={"open_claim": 30, "otherwise": 120},
    )

    no_ev = evaluate(now, None, contract=cfg, has_open_claim=True)
    assert no_ev.breached is False
    assert no_ev.silence_seconds is None
    assert no_ev.phase == "open_claim"
    assert no_ev.threshold_seconds == 30
    assert no_ev.has_open_claim is True
    assert silence_seconds(now, None) is None

    breached = evaluate(now, now - timedelta(seconds=45), contract=cfg, has_open_claim=True)
    assert breached.breached is True
    assert breached.silence_seconds == pytest.approx(45.0)
    assert breached.threshold_seconds == 30
    assert breached.phase == "open_claim"

    otherwise = evaluate(now, now - timedelta(seconds=45), contract=cfg, has_open_claim=False)
    assert otherwise.breached is False
    assert otherwise.phase == "otherwise"
    assert otherwise.threshold_seconds == 120
    assert otherwise.has_open_claim is False

    otherwise_breached = evaluate(
        now, now - timedelta(seconds=130), contract=cfg, has_open_claim=False
    )
    assert otherwise_breached.breached is True
    assert otherwise_breached.threshold_seconds == 120

    skew = evaluate(now, now + timedelta(seconds=20), contract=cfg, has_open_claim=False)
    assert skew.breached is False
    assert skew.silence_seconds == pytest.approx(-20.0)


def test_advisory_for_storage_structured_output_and_text_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = CadenceContract(
        max_silence_seconds=100,
        phase_scopes={"open_claim": 30, "otherwise": 120},
    )
    monkeypatch.setattr("continuum.recovery.health.load_cadence_contract", lambda: cfg)

    db = str(tmp_path / "health.db")
    now = datetime.now(UTC) + timedelta(seconds=5000)
    with SQLiteStorage(db) as store:
        store.create_run(Run(run_id="r1", goal="g"))
        store.append_event("r1", EventType.RUN_STARTED, {"goal": "g"})
        adv = advisory_for_storage(store, "r1", now=now)
        assert adv["breached"] is True
        assert adv["phase"] == "otherwise"
        assert adv["has_open_claim"] is False
        assert adv["threshold_seconds"] == 120
        assert adv["silence_seconds"] is not None
        assert adv["last_event_ts"] is not None
        assert adv["now"] == now.isoformat()
        text = advisory_text(adv)
        assert "Liveness: BREACHED" in text
        assert f"silence {adv['silence_seconds']:.1f}s" in text
        assert "threshold 120s" in text
        assert "phase otherwise" in text

        ActionLedger(store, "r1").claim("send_email", {"to": "a@example.com"})
        open_adv = advisory_for_storage(store, "r1", now=now)
        assert open_adv["phase"] == "open_claim"
        assert open_adv["has_open_claim"] is True
        assert open_adv["threshold_seconds"] == 30
        assert "phase open_claim" in advisory_text(open_adv)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr("continuum.recovery.health.evaluate", _boom)
    fallback = advisory_for_storage(object(), "r1")
    assert fallback == {"breached": False, "silence_seconds": None, "threshold_seconds": None}
    assert "no events yet" in advisory_text(fallback)
    assert advisory_text(
        {"breached": True, "silence_seconds": 12.0, "threshold_seconds": 3600, "phase": "otherwise"}
    ) == (
        "Liveness: BREACHED, silence 12.0s exceeds threshold 3600s (phase otherwise). Advisory only."
    )
    assert (
        advisory_text(
            {
                "breached": False,
                "silence_seconds": 12.0,
                "threshold_seconds": 3600,
                "phase": "otherwise",
            }
        )
        == "Liveness: ok, silence 12.0s within threshold 3600s (phase otherwise)."
    )
