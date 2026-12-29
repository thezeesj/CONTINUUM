"""Unit tests covering run_with_limits wrapper, timeouts, and thread detachment (issue #2160)."""

from __future__ import annotations

import concurrent.futures
import threading
from typing import Any

import pytest

from continuum.recovery.limits import RecoveryTimeoutError, run_with_limits


def test_recovery_timeout_error_is_timeout_error_subclass() -> None:
    assert issubclass(RecoveryTimeoutError, TimeoutError)


def test_run_with_limits_no_timeout_calls_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_executor(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ThreadPoolExecutor must not be constructed when timeout is None")

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _no_executor)
    assert run_with_limits(lambda x, y=1: x + y, 40, y=2) == 42
    assert run_with_limits(lambda x: x * 3, 7, timeout=None) == 21


@pytest.mark.parametrize("bad_timeout", [0, 0.0, -0.5, -10])
def test_run_with_limits_zero_or_negative_timeout_raises_value_error(bad_timeout: float) -> None:
    called = False

    def _fn() -> str:
        nonlocal called
        called = True
        return "ok"

    with pytest.raises(ValueError, match="positive"):
        run_with_limits(_fn, timeout=bad_timeout)
    assert called is False


def test_run_with_limits_success_within_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    shutdown_calls: list[tuple[bool, bool]] = []
    real_cls = concurrent.futures.ThreadPoolExecutor

    class _SpyExecutor(real_cls):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _SpyExecutor)
    assert run_with_limits(lambda a, b: a + b, 10, 5, timeout=2.0) == 15
    assert shutdown_calls == [(False, True)]


def test_run_with_limits_exception_propagates() -> None:
    def _boom() -> None:
        raise RuntimeError("probe crashed")

    with pytest.raises(RuntimeError, match="probe crashed"):
        run_with_limits(_boom, timeout=2.0)


def test_run_with_limits_timeout_raises_and_detaches_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_calls: list[tuple[bool, bool]] = []
    real_cls = concurrent.futures.ThreadPoolExecutor
    started = threading.Event()
    release = threading.Event()

    class _SpyExecutor(real_cls):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _SpyExecutor)

    def _blocking() -> str:
        started.set()
        release.wait(timeout=5.0)
        return "late"

    try:
        with pytest.raises(RecoveryTimeoutError, match="timed out"):
            run_with_limits(_blocking, timeout=0.2)
        assert started.is_set()
        assert release.is_set() is False
        assert shutdown_calls == [(False, True)]
    finally:
        release.set()
