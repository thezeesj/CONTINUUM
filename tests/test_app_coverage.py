from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from continuum.cli import ExitCode
from continuum.storage import SQLiteStorage
from continuum.tui import app as tui_app
from continuum.tui import run_tui


@pytest.fixture
def db(tmp_path: Path) -> str:
    return str(tmp_path / "tui.db")


def test_run_tui_refuses_when_curses_is_missing(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "curses", None)

    err = io.StringIO()
    code = run_tui(SQLiteStorage(db), err=err)

    assert code == ExitCode.ERROR
    assert "dashboard" in err.getvalue()


def test_run_tui_refuses_without_a_tty(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class _NotATty(io.StringIO):
        def isatty(self) -> bool:
            return False

    monkeypatch.setitem(sys.modules, "curses", types.ModuleType("curses"))
    monkeypatch.setattr(sys, "stdout", _NotATty())

    err = io.StringIO()
    code = run_tui(SQLiteStorage(db), err=err)

    assert code == ExitCode.ERROR
    assert "not a TTY" in err.getvalue()


def test_run_tui_returns_success(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_curses = types.ModuleType("curses")
    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    monkeypatch.setattr(sys, "stdout", _Tty())

    received = []

    def fake_run(*args):
        received.extend(args)
        return ExitCode.OK

    monkeypatch.setattr(tui_app, "_run", fake_run)

    storage = SQLiteStorage(db)
    code = run_tui(
        storage,
        refresh_seconds=0.5,
        database_error="test error",
    )

    assert code == ExitCode.OK
    assert received == [fake_curses, storage, 0.5, "test error"]


def test_run_tui_handles_curses_error(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_curses = types.ModuleType("curses")

    class FakeCursesError(Exception):
        pass

    fake_curses.error = FakeCursesError

    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    monkeypatch.setattr(sys, "stdout", _Tty())

    def raise_curses_error(*args: Any) -> int:
        raise FakeCursesError("terminal too small")

    monkeypatch.setattr(tui_app, "_run", raise_curses_error)

    err = io.StringIO()
    code = run_tui(SQLiteStorage(db), err=err)

    assert code == ExitCode.ERROR
    assert "terminal too small" in err.getvalue()
    assert "dashboard" in err.getvalue()


def test_run_tui_uses_default_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tty(io.StringIO):
        def isatty(self) -> bool:
            return True

    fake_curses = types.ModuleType("curses")
    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    monkeypatch.setattr(sys, "stdout", _Tty())

    received = []

    def fake_run(*args):
        received.extend(args)
        return ExitCode.OK

    monkeypatch.setattr(tui_app, "_run", fake_run)

    code = run_tui(None)

    assert code == ExitCode.OK
    assert received == [fake_curses, None, 0.0, None]
