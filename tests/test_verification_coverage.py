"""Targeted coverage tests for continuum.adapters.verification (issues #2434, #2249)."""

from __future__ import annotations

import http.server
import json
import socket
import threading
import urllib.error
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from continuum.adapters.verification import _http_post_json, parse_consensus_response


def test_parse_consensus_response_rejects_unsupported_type_and_non_object() -> None:
    with pytest.raises(ValueError, match="unsupported consensus response type"):
        parse_consensus_response(123)

    with pytest.raises(ValueError, match="consensus response must be a JSON object"):
        parse_consensus_response('["not", "an", "object"]')


def test_parse_consensus_response_requires_boolean_agreed_and_default_reasons() -> None:
    with pytest.raises(ValueError, match="missing boolean 'agreed'"):
        parse_consensus_response({"agreed": "yes"})

    agreed = parse_consensus_response({"agreed": True, "reason": "   "})
    assert agreed.reason == "second model agreed"
    assert agreed.status == "agreed"

    disagreed = parse_consensus_response({"agreed": False})
    assert disagreed.reason == "second model flagged an issue"
    assert disagreed.status == "disagreed"


@pytest.mark.parametrize("bad_conf", [True, "high", -0.1, 1.5, float("nan")])
def test_parse_consensus_response_rejects_invalid_confidence(bad_conf: object) -> None:
    with pytest.raises(ValueError, match="'confidence' must be "):
        parse_consensus_response({"agreed": True, "confidence": bad_conf})


# --- _http_post_json (#2249) ------------------------------------------------ #


@contextmanager
def _json_server(
    *,
    status: int = 200,
    response_body: bytes = b'{"ok": true}',
    wait_event: threading.Event | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    captured: dict[str, Any] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            captured["path"] = self.path
            captured["body"] = self.rfile.read(length)
            captured["headers"] = {k.lower(): v for k, v in self.headers.items()}
            if wait_event is not None:
                wait_event.wait(timeout=2.0)
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(response_body)
            except OSError:
                pass

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/verify", captured
    finally:
        if wait_event is not None:
            wait_event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_http_post_json_posts_payload_and_merges_headers() -> None:
    with _json_server(response_body=b'{"agreed": true, "score": 1}') as (url, captured):
        result = _http_post_json(
            url,
            {"model": "gpt-4o-mini", "prompt": "check"},
            headers={"Authorization": "Bearer secret-token"},
            timeout=2.0,
        )

    assert result == {"agreed": True, "score": 1}
    assert captured["path"] == "/verify"
    assert json.loads(captured["body"].decode("utf-8")) == {
        "model": "gpt-4o-mini",
        "prompt": "check",
    }
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["headers"]["authorization"] == "Bearer secret-token"


def test_http_post_json_allows_empty_payload_and_content_type_override() -> None:
    with _json_server(response_body=b"{}") as (url, captured):
        result = _http_post_json(
            url,
            {},
            headers={"Content-Type": "application/merge-patch+json"},
            timeout=2.0,
        )

    assert result == {}
    assert captured["body"] == b"{}"
    assert captured["headers"]["content-type"] == "application/merge-patch+json"


@pytest.mark.parametrize("raw_body", [b"[]", b"123", b'"text"', b"true", b"null"])
def test_http_post_json_rejects_non_object_json_response(raw_body: bytes) -> None:
    with (
        _json_server(response_body=raw_body) as (url, _),
        pytest.raises(ValueError, match="HTTP provider response must be a JSON object"),
    ):
        _http_post_json(url, {"ping": True}, headers={}, timeout=2.0)


def test_http_post_json_raises_on_invalid_json_response() -> None:
    with (
        _json_server(response_body=b"not-valid-json") as (url, _),
        pytest.raises(json.JSONDecodeError),
    ):
        _http_post_json(url, {"ping": True}, headers={}, timeout=2.0)


def test_http_post_json_raises_on_http_error_status() -> None:
    with (
        _json_server(status=500, response_body=b'{"error": "boom"}') as (url, _),
        pytest.raises(urllib.error.HTTPError) as exc_info,
    ):
        _http_post_json(url, {"ping": True}, headers={}, timeout=2.0)
    assert exc_info.value.code == 500


def test_http_post_json_raises_on_unreachable_endpoint() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    with pytest.raises(urllib.error.URLError):
        _http_post_json(
            f"http://127.0.0.1:{unused_port}/verify",
            {"ping": True},
            headers={},
            timeout=0.5,
        )


def test_http_post_json_raises_on_timeout() -> None:
    release = threading.Event()
    with (
        _json_server(wait_event=release) as (url, _),
        pytest.raises((TimeoutError, urllib.error.URLError)),
    ):
        _http_post_json(url, {"ping": True}, headers={}, timeout=0.05)


def test_http_post_json_rejects_non_serializable_payload() -> None:
    with pytest.raises(TypeError):
        _http_post_json(
            "http://127.0.0.1:1/verify",
            {"bad": object()},
            headers={},
            timeout=0.5,
        )
