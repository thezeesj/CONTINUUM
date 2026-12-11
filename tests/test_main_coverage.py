"""Targeted coverage tests for small CLI branches with safety implications."""

from __future__ import annotations

import argparse
import importlib
from io import StringIO
from types import SimpleNamespace

import pytest

from continuum.checkpoint.rewind import RewindError
from continuum.cli.main import _mcp_timeout, cmd_rewind
from continuum.events import EventType
from continuum.recovery.gate import EditPreconditionError

cli_main = importlib.import_module("continuum.cli.main")


def test_a_plain_number_parses_as_a_float_timeout() -> None:
    """A usable timeout is just a number, read as a float."""
    assert _mcp_timeout("30") == 30.0
    assert _mcp_timeout("0.5") == 0.5


def test_a_non_numeric_timeout_is_refused() -> None:
    """A value ``float()`` cannot parse is not a usable timeout."""
    for bad in ("soon", ""):
        with pytest.raises(argparse.ArgumentTypeError, match="is not a usable timeout"):
            _mcp_timeout(bad)


def _rewind_args(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "run_id": "run-1",
        "to": "cp-1",
        "carry_forward": [],
        "force": False,
        "dry_run": False,
        "json": False,
        "_palette": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _rewind_result(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "run_id": "run-1",
        "target_checkpoint": SimpleNamespace(
            checkpoint_id="cp-1",
            version=4,
            state=SimpleNamespace(source_sequence=12),
        ),
        "reverted_files": ("a.py",),
        "deleted_files": (),
        "conflicts": (),
        "unrecoverable": (),
        "state_version": 5,
        "resume_mode": "resume",
        "resume_safe": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _Storage:
    def __init__(self, events: list[object] | None = None) -> None:
        self.events = events or []

    def get_run(self, run_id: str) -> object:
        return object()

    def read_events(self, run_id: str) -> list[object]:
        return self.events


def test_cmd_rewind_dry_run_reports_bounded_file_previews(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[tuple[dict[str, object], str]] = []
    result = _rewind_result(
        reverted_files=tuple(f"file-{index}.py" for index in range(6)),
        deleted_files=("old.py",),
        conflicts=("conflict-a", "conflict-b"),
        unrecoverable=("missing-snapshot",),
    )
    monkeypatch.setattr(
        cli_main, "_emit", lambda payload, text, **_: emitted.append((payload, text))
    )
    monkeypatch.setattr(
        "continuum.checkpoint.rewind.rewind_to_checkpoint", lambda *_args, **_kwargs: result
    )

    code = cmd_rewind(_rewind_args(dry_run=True), _Storage(), StringIO(), StringIO())

    assert code == cli_main.ExitCode.OK
    payload, text = emitted[0]
    assert payload["dry_run"] is True
    assert payload["reverted_files"] == list(result.reverted_files)
    assert "file-0.py, file-1.py, file-2.py, file-3.py, file-4.py" in text
    assert "file-5.py" not in text
    assert "conflicts (2): conflict-a; conflict-b" in text
    assert "unrecoverable (1): missing-snapshot" in text


def test_cmd_rewind_refuses_conflicts_without_force(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[tuple[dict[str, object], str]] = []
    result = _rewind_result(conflicts=("edited.py",))
    monkeypatch.setattr(
        cli_main, "_emit", lambda payload, text, **_: emitted.append((payload, text))
    )
    monkeypatch.setattr(
        "continuum.checkpoint.rewind.rewind_to_checkpoint", lambda *_args, **_kwargs: result
    )

    code = cmd_rewind(_rewind_args(), _Storage(), StringIO(), StringIO())

    assert code == cli_main.ExitCode.ERROR
    assert emitted[0][0]["conflicts"] == ["edited.py"]
    assert "Use --force to proceed" in emitted[0][1]


def test_cmd_rewind_renders_precondition_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[tuple[dict[str, object], str]] = []
    refusal = EditPreconditionError(
        "unaccounted edits",
        edit_type="restore",
        derivation=None,
        unaccounted=[],
        rationale={"blockers": ["approval pending"]},
    )
    monkeypatch.setattr(
        cli_main, "_emit", lambda payload, text, **_: emitted.append((payload, text))
    )
    monkeypatch.setattr(cli_main, "_precondition_refusal_text", lambda *_: "rewind refused")
    monkeypatch.setattr(
        "continuum.checkpoint.rewind.rewind_to_checkpoint",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(refusal),
    )

    code = cmd_rewind(_rewind_args(json=True), _Storage(), StringIO(), StringIO())

    assert code == cli_main.ExitCode.ERROR
    assert emitted[0][0]["refused"] is True
    assert emitted[0][0]["edit_type"] == "restore"
    assert emitted[0][1] == "rewind refused"


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (RewindError("checkpoint missing"), "error: checkpoint missing"),
        (RuntimeError("unexpected failure"), "error: rewind failed: unexpected failure"),
    ],
)
def test_cmd_rewind_reports_rewind_failures(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, message: str
) -> None:
    err = StringIO()
    monkeypatch.setattr(
        "continuum.checkpoint.rewind.rewind_to_checkpoint",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
    )

    code = cmd_rewind(_rewind_args(), _Storage(), StringIO(), err)

    assert code == cli_main.ExitCode.ERROR
    assert message in err.getvalue()


def test_cmd_rewind_success_uses_restored_lineage_and_requested_carry_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emitted: list[tuple[dict[str, object], str]] = []
    lineage = SimpleNamespace(
        type=EventType.RUN_RESTORED,
        payload={
            "preconditions": {"preserved": 2},
            "carry_forward": ["approved"],
            "anchor_sequence": 9,
        },
    )
    storage = _Storage([lineage])
    monkeypatch.setattr(
        cli_main, "_emit", lambda payload, text, **_: emitted.append((payload, text))
    )
    monkeypatch.setattr(
        cli_main, "_precondition_preserved_line", lambda *_args, **_kwargs: "2 items preserved"
    )
    monkeypatch.setattr(
        "continuum.checkpoint.rewind.rewind_to_checkpoint",
        lambda *_args, **_kwargs: _rewind_result(deleted_files=("gone.py",)),
    )

    code = cmd_rewind(_rewind_args(carry_forward=["requested"]), storage, StringIO(), StringIO())

    assert code == cli_main.ExitCode.OK
    payload, text = emitted[0]
    assert payload["lineage_event"] == lineage.payload
    assert payload["carry_forward"] == ["approved"]
    assert payload["preconditions"] == {"preserved": 2}
    assert "reverted 1 file(s), deleted 1 file(s)" in text
    assert "2 items preserved" in text
