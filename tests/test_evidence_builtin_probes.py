"""Tests for built-in http_status, sql_query, and s3_head reconciler probes (#2680)."""

from __future__ import annotations

import http.server
import json
import socket
import sqlite3
import subprocess  # nosec B404
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from continuum.actions import ActionLedger
from continuum.models import ActionStatus, Run
from continuum.reconcilers import ReconcilerConfigError, load_reconcilers, settle_run
from continuum.storage import SQLiteStorage


def _write_registry(tmp_path: Path, probes: dict[str, Any]) -> Path:
    path = tmp_path / "reconcilers.json"
    path.write_text(json.dumps({"probes": probes}), encoding="utf-8")
    return path


def _seed_pending(
    db: Path,
    action_type: str,
    arguments: dict[str, Any],
    *,
    key: str = "act:1",
) -> str:
    with SQLiteStorage(str(db)) as store:
        store.create_run_started(Run(run_id="run_1", goal="probe test"))
        outcome = ActionLedger(store, "run_1").claim(action_type, arguments, key=key)
        return outcome.action.action_id


class _ProbeHTTPServer:
    """Context manager for a local HTTP server returning scripted responses."""

    def __init__(self, routes: dict[str, tuple[int, dict[str, str], float]]) -> None:
        self._routes = routes

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _serve(self) -> None:
                path = self.path.split("?")[0]
                status, headers, delay = routes.get(path, (404, {}, 0.0))
                if delay > 0:
                    time.sleep(delay)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()

            def do_GET(self) -> None:
                self._serve()

            def do_HEAD(self) -> None:
                self._serve()

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _ProbeHTTPServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# --- config validation ------------------------------------------------------------ #


@pytest.mark.parametrize(
    "probe_spec",
    [
        {"type": "http_status", "url": "http://localhost:8080/ok", "bogus": 1},
        {"type": "http_status"},
        {"type": "http_status", "url": "ftp://example.com/file"},
        {"type": "http_status", "url": "http://localhost/ok", "method": "POST"},
        {"type": "http_status", "url": "http://localhost/ok", "timeout": 0},
        {"type": "http_status", "url": "http://localhost/ok", "timeout": True},
        {
            "type": "http_status",
            "url": "http://localhost/ok",
            "expected_status": [200, 404],
            "absent_status": 404,
        },
        {"type": "sql_query", "dsn": ":memory:"},
        {"type": "sql_query", "dsn": ":memory:", "query": "SELECT 1", "extra": 1},
        {"type": "sql_query", "dsn": ":memory:", "query": "DELETE FROM items"},
        {"type": "sql_query", "dsn": ":memory:", "query": "UPDATE items SET x = 1"},
        {"type": "sql_query", "dsn": ":memory:", "query": "DROP TABLE items"},
        {"type": "sql_query", "dsn": ":memory:", "query": "SELECT 1; SELECT 2"},
        {"type": "sql_query", "dsn": ":memory:", "query": "PRAGMA user_version"},
        {"type": "sql_query", "dsn": ":memory:", "query": "SELECT 1", "expected_value": [1]},
        {"type": "sql_query", "dsn": ":memory:", "query": "SELECT 1", "expected_count": True},
        {"type": "s3_head"},
        {"type": "s3_head", "bucket": "b"},
        {"type": "s3_head", "url": "http://localhost/ok", "bogus": "x"},
        {"type": "s3_head", "url": "http://localhost/ok", "timeout": -1},
    ],
)
def test_load_reconcilers_rejects_malformed_builtin_specs(
    tmp_path: Path, probe_spec: dict[str, Any]
) -> None:
    path = _write_registry(tmp_path, {"act": probe_spec})
    with pytest.raises(ReconcilerConfigError):
        load_reconcilers(path)


# --- http_status ------------------------------------------------------------------ #


def test_http_status_settles_true_false_and_keeps_ambiguous_unresolved(tmp_path: Path) -> None:
    routes = {
        "/created": (200, {"ETag": '"abc"'}, 0.0),
        "/missing": (404, {}, 0.0),
        "/forbidden": (403, {}, 0.0),
        "/unauth": (401, {}, 0.0),
        "/server-err": (500, {}, 0.0),
        "/redirect": (302, {"Location": "/created"}, 0.0),
        "/slow": (200, {}, 0.5),
    }
    with _ProbeHTTPServer(routes) as srv:
        base = f"http://127.0.0.1:{srv.port}"

        # 200 -> occurred=True
        db1 = tmp_path / "db1.sqlite"
        _seed_pending(db1, "api.call", {"endpoint": f"{base}/created"})
        probes = load_reconcilers(
            _write_registry(
                tmp_path,
                {
                    "api.call": {
                        "type": "http_status",
                        "url_key": "endpoint",
                        "method": "HEAD",
                        "expected_status": [200, 201],
                        "absent_status": 404,
                    }
                },
            )
        )
        rep1 = settle_run(SQLiteStorage(str(db1)), "run_1", probes)
        assert rep1.settled == 1 and rep1.settled_true
        with SQLiteStorage(str(db1)) as store:
            (act1,) = ActionLedger(store, "run_1").all()
            assert act1.status is ActionStatus.COMPLETED
            assert act1.result is not None and act1.result["status"] == 200

        # Credentials in the URL or query string do not persist in evidence.
        db_secret = tmp_path / "db_secret.sqlite"
        _seed_pending(db_secret, "api.call", {"endpoint": f"{base}/created?token=secret"})
        rep_secret = settle_run(SQLiteStorage(str(db_secret)), "run_1", probes)
        assert rep_secret.settled == 1
        with SQLiteStorage(str(db_secret)) as store:
            (act_secret,) = ActionLedger(store, "run_1").all()
            assert act_secret.result is not None
            assert "secret" not in str(act_secret.result)
            assert act_secret.external_id is not None and "secret" not in act_secret.external_id

        # 404 (configured absent_status) -> occurred=False
        db2 = tmp_path / "db2.sqlite"
        _seed_pending(db2, "api.call", {"endpoint": f"{base}/missing"})
        rep2 = settle_run(SQLiteStorage(str(db2)), "run_1", probes)
        assert rep2.settled == 1 and rep2.settled_false
        with SQLiteStorage(str(db2)) as store:
            (act2,) = ActionLedger(store, "run_1").all()
            assert act2.status is ActionStatus.FAILED

        # 401/403/500/302 -> unresolved (never False)
        for path in ("/forbidden", "/unauth", "/server-err", "/redirect"):
            db_u = tmp_path / f"db_{path.strip('/')}.sqlite"
            _seed_pending(db_u, "api.call", {"endpoint": f"{base}{path}"})
            rep_u = settle_run(SQLiteStorage(str(db_u)), "run_1", probes, strict=True)
            assert rep_u.settled == 0
            assert rep_u.unresolved
            with SQLiteStorage(str(db_u)) as store:
                (act_u,) = ActionLedger(store, "run_1").all()
                assert act_u.status is ActionStatus.REQUIRES_REVIEW

        # Timeout -> unresolved (never False)
        db_t = tmp_path / "db_timeout.sqlite"
        _seed_pending(db_t, "api.call", {"endpoint": f"{base}/slow"})
        slow_probes = load_reconcilers(
            _write_registry(
                tmp_path,
                {"api.call": {"type": "http_status", "url_key": "endpoint", "timeout": 0.1}},
            )
        )
        rep_t = settle_run(SQLiteStorage(str(db_t)), "run_1", slow_probes)
        assert rep_t.settled == 0 and rep_t.unresolved

    # Unreachable port -> unresolved (never False)
    db_c = tmp_path / "db_conn.sqlite"
    _seed_pending(db_c, "api.call", {"endpoint": f"http://127.0.0.1:{_unused_port()}/x"})
    rep_c = settle_run(SQLiteStorage(str(db_c)), "run_1", probes)
    assert rep_c.settled == 0 and rep_c.unresolved


# --- sql_query -------------------------------------------------------------------- #


def test_sql_query_sqlite_settles_true_false_and_error(tmp_path: Path) -> None:
    target_db = tmp_path / "app.sqlite"
    with sqlite3.connect(target_db) as conn:
        conn.execute("CREATE TABLE invoices (id TEXT PRIMARY KEY, status TEXT)")
        conn.execute("INSERT INTO invoices VALUES ('INV-1', 'sent')")

    probes = load_reconcilers(
        _write_registry(
            tmp_path,
            {
                "db.send": {
                    "type": "sql_query",
                    "dsn": f"sqlite:///{target_db.as_posix()}",
                    "query": "WITH hit AS (SELECT status FROM invoices WHERE id = ?) SELECT status FROM hit",
                    "param_keys": ["invoice_id"],
                    "expected_value": "sent",
                }
            },
        )
    )

    # Matching row -> occurred=True
    db1 = tmp_path / "c1.sqlite"
    _seed_pending(db1, "db.send", {"invoice_id": "INV-1"})
    rep1 = settle_run(SQLiteStorage(str(db1)), "run_1", probes)
    assert rep1.settled == 1 and rep1.settled_true

    # Both expectations configured: the value must match too.
    both_probes = load_reconcilers(
        _write_registry(
            tmp_path,
            {
                "db.send": {
                    "type": "sql_query",
                    "dsn": f"sqlite:///{target_db.as_posix()}",
                    "query": "SELECT status FROM invoices WHERE id = ?",
                    "param_keys": ["invoice_id"],
                    "expected_count": 1,
                    "expected_value": "paid",
                }
            },
        )
    )
    db_both = tmp_path / "c_both.sqlite"
    _seed_pending(db_both, "db.send", {"invoice_id": "INV-1"})
    rep_both = settle_run(SQLiteStorage(str(db_both)), "run_1", both_probes)
    assert rep_both.settled == 1 and rep_both.settled_false

    # Missing row -> occurred=False
    db2 = tmp_path / "c2.sqlite"
    _seed_pending(db2, "db.send", {"invoice_id": "INV-999"})
    rep2 = settle_run(SQLiteStorage(str(db2)), "run_1", probes)
    assert rep2.settled == 1 and rep2.settled_false

    # Query error (bad table) -> unresolved (never False)
    bad_probes = load_reconcilers(
        _write_registry(
            tmp_path,
            {
                "db.send": {
                    "type": "sql_query",
                    "dsn": f"sqlite:///{target_db.as_posix()}",
                    "query": "SELECT id FROM missing_table",
                }
            },
        )
    )
    db3 = tmp_path / "c3.sqlite"
    _seed_pending(db3, "db.send", {"invoice_id": "INV-1"})
    rep3 = settle_run(SQLiteStorage(str(db3)), "run_1", bad_probes)
    assert rep3.settled == 0 and rep3.unresolved


def test_sql_query_postgres_missing_driver_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "psycopg", None)
    probes = load_reconcilers(
        _write_registry(
            tmp_path,
            {
                "pg.write": {
                    "type": "sql_query",
                    "dsn": "postgresql://user:pass@localhost:5432/db",
                    "query": "SELECT 1",
                }
            },
        )
    )
    db = tmp_path / "c_pg.sqlite"
    _seed_pending(db, "pg.write", {})
    rep = settle_run(SQLiteStorage(str(db)), "run_1", probes, strict=True)
    assert rep.settled == 0
    assert rep.unresolved and "psycopg" in rep.unresolved[0][1]
    with SQLiteStorage(str(db)) as store:
        (act,) = ActionLedger(store, "run_1").all()
        assert act.status is ActionStatus.REQUIRES_REVIEW


# --- s3_head ---------------------------------------------------------------------- #


def test_s3_head_http_endpoint_settles_200_404_and_keeps_errors_unresolved(
    tmp_path: Path,
) -> None:
    routes = {
        "/my-bucket/reports/ok.pdf": (200, {"ETag": '"etag-123"'}, 0.0),
        "/my-bucket//reports/leading.pdf": (200, {}, 0.0),
        "/my-bucket/reports/missing.pdf": (404, {}, 0.0),
        "/my-bucket/reports/denied.pdf": (403, {}, 0.0),
        "/my-bucket/reports/boom.pdf": (500, {}, 0.0),
        "/my-bucket/reports/slow.pdf": (200, {}, 0.5),
    }
    with _ProbeHTTPServer(routes) as srv:
        endpoint = f"http://127.0.0.1:{srv.port}"
        probes = load_reconcilers(
            _write_registry(
                tmp_path,
                {
                    "s3.put": {
                        "type": "s3_head",
                        "endpoint": endpoint,
                        "bucket": "my-bucket",
                        "key_key": "object_key",
                    }
                },
            )
        )

        # 200 -> occurred=True
        db1 = tmp_path / "s3_1.sqlite"
        _seed_pending(db1, "s3.put", {"object_key": "reports/ok.pdf"})
        rep1 = settle_run(SQLiteStorage(str(db1)), "run_1", probes)
        assert rep1.settled == 1 and rep1.settled_true
        with SQLiteStorage(str(db1)) as store:
            (act1,) = ActionLedger(store, "run_1").all()
            assert act1.external_id == '"etag-123"'

        # A leading slash in the key stays part of the object path.
        db_lead = tmp_path / "s3_lead.sqlite"
        _seed_pending(db_lead, "s3.put", {"object_key": "/reports/leading.pdf"})
        rep_lead = settle_run(SQLiteStorage(str(db_lead)), "run_1", probes)
        assert rep_lead.settled == 1 and rep_lead.settled_true

        # 404 -> occurred=False
        db2 = tmp_path / "s3_2.sqlite"
        _seed_pending(db2, "s3.put", {"object_key": "reports/missing.pdf"})
        rep2 = settle_run(SQLiteStorage(str(db2)), "run_1", probes)
        assert rep2.settled == 1 and rep2.settled_false

        # 403 / 500 -> unresolved (never False)
        for obj in ("reports/denied.pdf", "reports/boom.pdf"):
            db_u = tmp_path / f"s3_{obj.split('/')[-1]}.sqlite"
            _seed_pending(db_u, "s3.put", {"object_key": obj})
            rep_u = settle_run(SQLiteStorage(str(db_u)), "run_1", probes)
            assert rep_u.settled == 0 and rep_u.unresolved

        # Timeout -> unresolved
        slow_probes = load_reconcilers(
            _write_registry(
                tmp_path,
                {
                    "s3.put": {
                        "type": "s3_head",
                        "endpoint": endpoint,
                        "bucket": "my-bucket",
                        "key_key": "object_key",
                        "timeout": 0.1,
                    }
                },
            )
        )
        db_t = tmp_path / "s3_slow.sqlite"
        _seed_pending(db_t, "s3.put", {"object_key": "reports/slow.pdf"})
        rep_t = settle_run(SQLiteStorage(str(db_t)), "run_1", slow_probes)
        assert rep_t.settled == 0 and rep_t.unresolved


def test_s3_head_missing_boto3_fails_closed_and_mocked_boto3_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probes = load_reconcilers(
        _write_registry(
            tmp_path,
            {"s3.put": {"type": "s3_head", "bucket": "b", "key": "k"}},
        )
    )

    # Missing boto3 -> unresolved config error, never False
    monkeypatch.setitem(sys.modules, "boto3", None)
    db1 = tmp_path / "b1.sqlite"
    _seed_pending(db1, "s3.put", {})
    rep1 = settle_run(SQLiteStorage(str(db1)), "run_1", probes)
    assert rep1.settled == 0 and rep1.unresolved and "boto3" in rep1.unresolved[0][1]

    # Mocked boto3 / botocore
    class FakeClientError(Exception):
        def __init__(self, status: int, code: str) -> None:
            super().__init__(code)
            self.response = {
                "Error": {"Code": code},
                "ResponseMetadata": {"HTTPStatusCode": status},
            }

    fake_botocore_config = ModuleType("botocore.config")
    fake_botocore_config.Config = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    fake_botocore_exc = ModuleType("botocore.exceptions")
    fake_botocore_exc.ClientError = FakeClientError  # type: ignore[attr-defined]
    fake_botocore = ModuleType("botocore")

    state: dict[str, Any] = {"mode": "ok"}

    class FakeS3Client:
        def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if state["mode"] == "ok":
                return {"ETag": '"boto-etag"'}
            if state["mode"] == "missing":
                raise FakeClientError(404, "NoSuchKey")
            raise FakeClientError(403, "AccessDenied")

    fake_boto3 = ModuleType("boto3")
    fake_boto3.client = lambda *a, **kw: FakeS3Client()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setitem(sys.modules, "botocore", fake_botocore)
    monkeypatch.setitem(sys.modules, "botocore.config", fake_botocore_config)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", fake_botocore_exc)

    db2 = tmp_path / "b2.sqlite"
    _seed_pending(db2, "s3.put", {})
    rep2 = settle_run(SQLiteStorage(str(db2)), "run_1", probes)
    assert rep2.settled == 1 and rep2.settled_true

    state["mode"] = "missing"
    db3 = tmp_path / "b3.sqlite"
    _seed_pending(db3, "s3.put", {})
    rep3 = settle_run(SQLiteStorage(str(db3)), "run_1", probes)
    assert rep3.settled == 1 and rep3.settled_false

    state["mode"] = "denied"
    db4 = tmp_path / "b4.sqlite"
    _seed_pending(db4, "s3.put", {})
    rep4 = settle_run(SQLiteStorage(str(db4)), "run_1", probes)
    assert rep4.settled == 0 and rep4.unresolved


def test_importing_evidence_and_reconcilers_does_not_import_optional_drivers() -> None:
    code = (
        "import sys; "
        "import continuum.evidence; "
        "import continuum.reconcilers; "
        "assert 'psycopg' not in sys.modules; "
        "assert 'boto3' not in sys.modules"
    )
    res = subprocess.run(  # nosec B603  # nosemgrep
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr
