"""Tests for recovery ledger auditing in ``continuum verify`` (issue #2677)."""

from __future__ import annotations

import json
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest

from continuum.cli.exitcodes import ExitCode
from continuum.cli.main import main
from continuum.events import EventType
from continuum.models import Goal, Run, SemanticState, StateCheckpoint, StateStatus
from continuum.recovery.contract import RecoveryContract, seal_contract
from continuum.recovery.ledger import FileLedgerBackend, RecoveryLedger
from continuum.security.hashing import stable_hash
from continuum.storage.sqlite import SQLiteStorage


def _run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = StringIO(), StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def _seed_run(db_path: Path, run_id: str = "run_1", checkpoint_version: int = 1) -> SQLiteStorage:
    storage = SQLiteStorage(str(db_path))
    storage.create_run(Run(run_id=run_id, goal="verify ledger"))
    storage.append_event(
        run_id,
        EventType.RUN_STARTED,
        {"goal": "verify ledger"},
    )
    state = SemanticState(
        run_id=run_id,
        version=checkpoint_version,
        goal=Goal(description="verify ledger"),
        status=StateStatus.VALID,
    )
    storage.put_checkpoint(
        StateCheckpoint(
            run_id=run_id,
            version=checkpoint_version,
            state=state,
        )
    )
    return storage


def _make_contract(run_id: str = "run_1", checkpoint_version: int = 1):
    return seal_contract(
        RecoveryContract(
            run_id=run_id,
            checkpoint_version=checkpoint_version,
            recovery_status="safe_to_resume",
            reason="ok",
        )
    )


def test_verify_succeeds_when_no_ledger_exists(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db)

    code, out, _ = _run_cli("--db", str(db), "verify", "run_1", "--json")
    assert code == ExitCode.OK
    data = json.loads(out)
    assert data["recovery_ledger"]["found"] is False
    assert data["recovery_ledger"]["status"] == "not_found"


def test_verify_ok_with_valid_ledger_and_matching_state(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=2)
    ledger_dir = tmp_path / "ledger"
    ledger = RecoveryLedger(FileLedgerBackend(str(ledger_dir)))
    ledger.append_decision("run_1", _make_contract(checkpoint_version=2))

    ledger_file = next(ledger_dir.glob("*.jsonl"))
    before_bytes = ledger_file.read_bytes()

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir), "--json"
    )
    assert code == ExitCode.OK
    data = json.loads(out)
    rl = data["recovery_ledger"]
    assert rl["found"] is True
    assert rl["status"] == "ok"
    assert rl["chain_ok"] is True
    assert rl["contracts_checked"] == 1
    assert rl["invalid_contracts"] == []
    assert rl["comparable"] is True
    assert rl["drift"] is False
    assert ledger_file.read_bytes() == before_bytes


def test_verify_fails_on_tampered_ledger_chain(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=1)
    ledger_dir = tmp_path / "ledger"
    ledger = RecoveryLedger(FileLedgerBackend(str(ledger_dir)))
    ledger.append_decision("run_1", _make_contract(checkpoint_version=1))

    ledger_file = next(ledger_dir.glob("*.jsonl"))
    raw = ledger_file.read_text(encoding="utf-8").splitlines()
    obj = json.loads(raw[0])
    obj["sequence"] = 999
    ledger_file.write_text(json.dumps(obj) + "\n", encoding="utf-8")

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir), "--json"
    )
    assert code == ExitCode.CORRUPTED
    data = json.loads(out)
    rl = data["recovery_ledger"]
    assert rl["status"] == "failed"
    assert rl["chain_ok"] is False
    assert rl["trusted_through_index"] == 0


def test_verify_fails_on_forged_embedded_contract_even_if_outer_hash_recomputed(
    tmp_path: Path,
) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=1)
    ledger_dir = tmp_path / "ledger"
    backend = FileLedgerBackend(str(ledger_dir))
    ledger = RecoveryLedger(backend)
    ledger.append_decision("run_1", _make_contract(checkpoint_version=1))

    entries = backend.load("run_1")
    forged_contract = entries[0].contract.model_copy(update={"reason": "forged"})
    rebuilt = replace(entries[0], contract=forged_contract, content_hash="")
    rebuilt = replace(rebuilt, content_hash=stable_hash(rebuilt.content()))
    backend.replace("run_1", [rebuilt])

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir), "--json"
    )
    assert code == ExitCode.CORRUPTED
    data = json.loads(out)
    rl = data["recovery_ledger"]
    assert rl["status"] == "failed"
    assert rl["chain_ok"] is True
    assert rl["invalid_contracts"] == [0]


def test_verify_fails_on_live_state_drift_behind_decision_watermark(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=1)
    ledger_dir = tmp_path / "ledger"
    ledger = RecoveryLedger(FileLedgerBackend(str(ledger_dir)))
    ledger.append_decision("run_1", _make_contract(checkpoint_version=3))

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir), "--json"
    )
    assert code == ExitCode.CORRUPTED
    data = json.loads(out)
    rl = data["recovery_ledger"]
    assert rl["status"] == "failed"
    assert rl["comparable"] is True
    assert rl["drift"] is True


def test_verify_not_comparable_when_ledger_has_no_decisions(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=1)
    ledger_dir = tmp_path / "ledger"
    ledger = RecoveryLedger(FileLedgerBackend(str(ledger_dir)))
    ledger.record_attempt("run_1", scope="api")

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir), "--json"
    )
    assert code == ExitCode.OK
    data = json.loads(out)
    rl = data["recovery_ledger"]
    assert rl["found"] is True
    assert rl["status"] == "not_comparable"
    assert rl["comparable"] is False
    assert rl["drift"] is False


def test_verify_fails_closed_on_missing_or_malformed_explicit_ledger_dir(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=1)
    missing_dir = tmp_path / "does_not_exist"

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(missing_dir), "--json"
    )
    assert code == ExitCode.CORRUPTED
    data = json.loads(out)
    assert data["recovery_ledger"]["status"] == "failed"


def test_verify_fails_on_missing_live_checkpoint_for_decision(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    with SQLiteStorage(str(db)) as storage:
        storage.create_run(Run(run_id="run_1", goal="verify ledger"))
        storage.append_event("run_1", EventType.RUN_STARTED, {"goal": "verify ledger"})
    ledger_dir = tmp_path / "ledger"
    ledger = RecoveryLedger(FileLedgerBackend(str(ledger_dir)))
    ledger.append_decision("run_1", _make_contract(checkpoint_version=1))

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir), "--json"
    )
    assert code == ExitCode.CORRUPTED
    data = json.loads(out)
    rl = data["recovery_ledger"]
    assert rl["status"] == "failed"
    assert rl["comparable"] is True
    assert rl["drift"] is True


def test_verify_fails_closed_on_malformed_explicit_ledger_file(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=1)
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    (ledger_dir / "ledger-run_1.jsonl").write_text("{not json\n", encoding="utf-8")

    code, out, _ = _run_cli(
        "--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir), "--json"
    )
    assert code == ExitCode.CORRUPTED
    data = json.loads(out)
    assert data["recovery_ledger"]["status"] == "failed"


def test_verify_fails_closed_on_corrupt_discovered_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=1)
    ledger_dir = tmp_path / ".continuum" / "ledger"
    ledger_dir.mkdir(parents=True)
    (ledger_dir / "ledger-run_1.jsonl").write_text("{not json\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    code, out, _ = _run_cli("--db", str(db), "verify", "run_1", "--json")
    assert code == ExitCode.CORRUPTED
    data = json.loads(out)
    assert data["recovery_ledger"]["status"] == "failed"


def test_verify_human_output_reports_ledger_status(tmp_path: Path) -> None:
    db = tmp_path / "continuum.db"
    _seed_run(db, checkpoint_version=2)
    ledger_dir = tmp_path / "ledger"
    ledger = RecoveryLedger(FileLedgerBackend(str(ledger_dir)))
    ledger.append_decision("run_1", _make_contract(checkpoint_version=2))

    code, out, _ = _run_cli("--db", str(db), "verify", "run_1", "--ledger-dir", str(ledger_dir))
    assert code == ExitCode.OK
    assert "[ok] recovery ledger: ok" in out
