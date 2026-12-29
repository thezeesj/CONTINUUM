"""Built-in evidence probes: settle uncertainty from observation, not memory (issue #268).

An action left STARTED by a crash between intercept and complete is the
ledger's most expensive state: resume blocks until a human reconciles it or a
registered probe settles it from reality. Registering a probe per action type
used to mean writing a command by hand (``reconcilers.json``); the registry now
also accepts two built-in probe types that need no external script:

``otel_span``
    A tool-call span recorded by :mod:`continuum.otel` (or by ``observe``, or by
    any hook) already lands in the event log as a ``TOOL_COMPLETED`` /
    ``TOOL_FAILED`` observation. This probe finds one that matches the claim's
    action type and identity tokens *after the claim sequence*, and treats it as
    evidence. The settlement cites the span and event ids, so the chain from
    "settled" back to "what the trace said" is auditable.

``artifact_check``
    For path-scoped actions: did the claimed write actually land? Existence plus
    content digest of a file, reusing the environment snapshot primitives. A
    missing file is evidence of absence, which is what a retry needs.

Both are :class:`~continuum.actions.reconciliation.Reconciler` instances, so
they compose with the existing strategies and dispatch through the same
``reconcile_pending`` / ``settle_run`` paths.

Safety posture, unchanged from the command probes:

- A definitive verdict settles; anything the probe cannot decide stays pending
  (or, in strict mode, escalates to ``REQUIRES_REVIEW``).
- A span that ended in error is neither evidence of occurrence nor clean
  evidence of absence: it returns ``None`` and keeps the human queue intact,
  because turning a failed span into "occurred=False" would license a retry
  against a write that may have landed partially.
- :func:`detect_discrepancies` cross-checks the ledger against the filesystem
  after probing and escalates contradictions to review rather than picking a
  side. Settling and contradicting are separate passes on purpose.
- eBPF collectors (Tetragon, AgentSight) stay out of process. We consume their
  standard JSON through a small adapter that speaks the probe envelope; no BPF
  program ships with CONTINUUM. See ``docs/guides/evidence-reconciliation.md``.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from continuum.actions.reconciliation import Reconciler, Resolution
from continuum.environment.file_snapshot import file_digest
from continuum.events import Event, EventType
from continuum.models import Action, ActionStatus
from continuum.storage.base import Storage

__all__ = [
    "OtelSpanReconciler",
    "ArtifactCheckReconciler",
    "HttpStatusReconciler",
    "SqlQueryReconciler",
    "S3HeadReconciler",
    "validate_readonly_sql",
    "Discrepancy",
    "detect_discrepancies",
    "build_probe",
    "resolve_artifact_path",
    "ebpf_collector_available",
    "OBSERVATION_TOOL_KEYS",
]

#: Attribute keys on a recorded tool observation that identify *which* write it
#: was, in the order the OTel bridge and the hooks extract them. Used to match
#: an observation to the action that claimed it.
OBSERVATION_TOOL_KEYS = ("tool",)

#: Default identity tokens: action-argument keys that must agree with the
#: observation for the span to be about *this* claim rather than a sibling.
_DEFAULT_IDENTITY_KEYS = ("path",)


def _claim_sequence(events: Iterable[Event], action_id: str) -> int | None:
    """Sequence at which ``action_id`` was claimed, or None when not found.

    The fold does not carry sequence numbers, so the claim is located by
    scanning for its ACTION_RECORDED event. Full history: a pending action
    claimed before a compaction has its claim in the archived prefix, and a
    live-only scan would make every one of them look unclaimed (issue #647).
    """
    for event in events:
        if event.type is EventType.ACTION_RECORDED and event.payload.get("action_id") == action_id:
            return event.sequence
    return None


class OtelSpanReconciler(Reconciler):
    """Settles an uncertain action from a recorded tool-call span.

    Looks through the run's observations for a tool span that names the same
    tool as the action's type, agrees on the identity tokens, and was recorded
    after the claim. A matching span that completed is evidence the effect
    landed; a matching span that failed is not evidence of anything decisive
    (see the module docstring) and returns ``None``.
    """

    name = "otel_span"

    def __init__(
        self,
        storage: Storage,
        run_id: str,
        *,
        tool: str | None = None,
        identity_keys: tuple[str, ...] = _DEFAULT_IDENTITY_KEYS,
    ) -> None:
        self._storage = storage
        self._run_id = run_id
        self._tool = tool
        self._identity_keys = identity_keys

    def _matches(self, action: Action, payload: Mapping[str, Any]) -> bool:
        tool = self._tool or action.action_type
        if payload.get("tool") != tool:
            return False
        # Only tokens present on both sides constrain the match; a match
        # requires at least one to agree, so an action with no path to compare
        # cannot settle from the tool's next unrelated write.
        agreed = 0
        for key in self._identity_keys:
            claimed = action.arguments.get(key)
            observed = payload.get(key)
            if claimed is None or observed is None:
                continue
            if claimed != observed:
                return False
            agreed += 1
        return agreed > 0

    def resolve(self, action: Action) -> Resolution | None:
        """Find a matching completed span after the claim and settle from it.

        Returns ``None`` when no span matches, and also when the only matching
        span failed: a failed tool call is not proof the side effect did not
        happen, so it must not license a retry on its own.
        """
        events = list(self._storage.read_all_events(self._run_id))
        claim_at = _claim_sequence(events, action.action_id)
        if claim_at is None:
            # The claim event is the thing being reconciled; without it there is
            # no "after the claim" to search and no provenance to cite.
            return None
        for event in events:
            if event.sequence <= claim_at:
                continue
            if event.type not in (EventType.TOOL_COMPLETED, EventType.TOOL_FAILED):
                continue
            if not self._matches(action, event.payload):
                continue
            if event.type is EventType.TOOL_FAILED:
                continue
            citation = self._citation(event)
            return Resolution(
                occurred=True,
                external_id=(event.payload.get("external_id") or event.event_id),
                result=dict(event.payload),
                note=f"settled from {citation}",
            )
        return None

    @staticmethod
    def _citation(event: Any) -> str:
        span_id = event.payload.get("span_id")
        trace_id = event.payload.get("trace_id")
        parts = [f"event {event.event_id} (seq {event.sequence})"]
        if span_id:
            parts.append(f"span {span_id}")
        if trace_id:
            parts.append(f"trace {trace_id}")
        return " ".join(parts)


class ArtifactCheckReconciler(Reconciler):
    """Settles a path-scoped action by checking whether its artifact exists.

    ``path`` is a literal, or ``path_key`` names the action argument carrying
    the path, so one registry entry serves every target the action writes.
    Existence plus a SHA-256 digest is the evidence; a missing file is evidence
    of absence. When ``expect_sha256`` is given and the present file does not
    match it, the artifact is somebody else's write, so the probe declines
    rather than attributing it to this action.
    """

    name = "artifact_check"

    def __init__(
        self,
        path: str | None = None,
        *,
        path_key: str | None = None,
        expect_sha256: str | None = None,
    ) -> None:
        self._path = path
        self._path_key = path_key
        self._expect_sha256 = expect_sha256

    def resolve(self, action: Action) -> Resolution | None:
        """Check the filesystem for the action's artifact and settle from it."""
        target = resolve_artifact_path({"path": self._path, "path_key": self._path_key}, action)
        if target is None:
            return None
        digest = file_digest(target)
        if digest is None:
            return Resolution(
                occurred=False,
                note=f"artifact absent at {target}",
            )
        if self._expect_sha256 is not None and digest != self._expect_sha256:
            # The file exists but is not this action's write: an earlier run, a
            # different tool, or a partial write. Attribute it to nobody.
            return None
        stat = _stat(target)
        return Resolution(
            occurred=True,
            external_id=digest,
            result={"path": target, "sha256": digest, **(stat or {})},
            note=f"artifact present at {target} (sha256 {digest[:12]})",
        )


def resolve_artifact_path(spec: Mapping[str, Any], action: Action) -> str | None:
    """Resolve the path an artifact_check applies to, from the spec or the action.

    A literal ``path`` wins; otherwise ``path_key`` selects an action argument.
    Returns ``None`` when neither yields a usable string.
    """
    literal = spec.get("path")
    if isinstance(literal, str) and literal:
        return literal
    key = spec.get("path_key")
    if isinstance(key, str) and key:
        value = action.arguments.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _stat(path: str) -> dict[str, Any] | None:
    """Size and mtime of a file, as observation attributes. None on error."""
    try:
        info = Path(path).stat()
    except OSError:
        return None
    return {
        "bytes": info.st_size,
        "mtime": datetime.fromtimestamp(info.st_mtime, tz=UTC).isoformat(),
    }


@dataclass(frozen=True, slots=True)
class Discrepancy:
    """A place where the ledger and the observed world disagree."""

    action_id: str
    action_type: str
    kind: str
    """``completed_but_absent`` or ``present_but_unrecorded``."""

    detail: str

    def as_dict(self) -> dict[str, Any]:
        """Render as plain data for JSON output."""
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "kind": self.kind,
            "detail": self.detail,
        }


def detect_discrepancies(
    storage: Storage,
    run_id: str,
    probes: Mapping[str, Mapping[str, Any]],
    *,
    flag: bool = True,
) -> list[Discrepancy]:
    """Cross-check settled actions against the filesystem and escalate gaps.

    Two contradictions are looked for, both only for action types carrying an
    ``artifact_check`` probe, because those are the ones with an independent
    reality to check against:

    - the ledger says COMPLETED but the artifact is missing (the completion is
      unsupported, and re-settling it false would discard work, so review it);
    - the artifact exists but the ledger never recorded completion (an effect
      outside the log, which no automatic settlement should silently adopt).

    When ``flag`` is true each finding is written through
    :meth:`ActionLedger.flag_for_review`, which sets ``REQUIRES_REVIEW``. The
    write is the point: a finding nobody recorded cannot block a resume.
    """
    from continuum.actions import ActionLedger

    findings: list[tuple[str, Discrepancy]] = []
    ledger = ActionLedger(storage, run_id)
    for key, action in ledger.folded().items():
        spec = probes.get(action.action_type)
        if spec is None or spec.get("type") != ArtifactCheckReconciler.name:
            continue
        probe = ArtifactCheckReconciler(
            spec.get("path"),
            path_key=spec.get("path_key"),
            expect_sha256=spec.get("expect_sha256"),
        )
        resolution = probe.resolve(action)
        if resolution is None:
            # Unattributable: no path resolvable, or a digest mismatch means the
            # file is not this action's write. Neither side can be contradicted.
            continue
        target = resolve_artifact_path(spec, action)
        label = target if target is not None else action.action_type
        present = resolution.occurred
        if action.status is ActionStatus.COMPLETED and not present:
            findings.append(
                (
                    key,
                    Discrepancy(
                        action.action_id,
                        action.action_type,
                        "completed_but_absent",
                        f"ledger records {action.action_type} completed but {label} is missing",
                    ),
                )
            )
        elif action.status is not ActionStatus.COMPLETED and present:
            findings.append(
                (
                    key,
                    Discrepancy(
                        action.action_id,
                        action.action_type,
                        "present_but_unrecorded",
                        f"{label} exists but the ledger never recorded "
                        f"{action.action_type} completed",
                    ),
                )
            )
    if flag:
        for key, finding in findings:
            ledger.flag_for_review(key, finding.detail)
    return [finding for _, finding in findings]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop urllib from following redirects so 3xx responses stay visible."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


def _http_probe_request(
    url: str,
    *,
    method: str,
    headers: Mapping[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str]]:
    """Perform a read-only HTTP request without following redirects.

    Returns ``(status_code, lowercased_headers)``. Network, DNS, TLS, and
    timeout errors propagate to the caller so ``settle_run`` records them as
    unresolved errors rather than evidence of absence.
    """
    req = urllib.request.Request(url, method=method, headers=dict(headers or {}))
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), resp_headers


def _redact_url(url: str) -> str:
    """Return the URL without userinfo, query, or fragment for persistence."""
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = f"{host}:{port}" if port is not None else host
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _resolve_str_arg(
    literal: str | None,
    arg_key: str | None,
    action: Action,
) -> str | None:
    if isinstance(literal, str) and literal:
        return literal
    if isinstance(arg_key, str) and arg_key:
        value = action.arguments.get(arg_key)
        if isinstance(value, str) and value:
            return value
    return None


def _normalize_status_codes(value: Any, *, default: tuple[int, ...] = ()) -> tuple[int, ...]:
    if value is None:
        return default
    if isinstance(value, int) and not isinstance(value, bool):
        return (value,)
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(int(v) for v in value)
    raise ReconcilerConfigError(f"status matcher must be an int or list of ints, got {value!r}")


class HttpStatusReconciler(Reconciler):
    """Settles an uncertain action by probing an HTTP(S) endpoint."""

    name = "http_status"

    def __init__(
        self,
        url: str | None = None,
        *,
        url_key: str | None = None,
        method: str = "GET",
        headers: Mapping[str, str] | None = None,
        expected_status: int | Iterable[int] = (200,),
        absent_status: int | Iterable[int] | None = None,
        timeout: float = 10.0,
    ) -> None:
        upper_method = method.upper()
        if upper_method not in ("GET", "HEAD"):
            raise ReconcilerConfigError(f"http_status method must be GET or HEAD, got {method!r}")
        self._url = url
        self._url_key = url_key
        self._method = upper_method
        self._headers = dict(headers or {})
        self._expected = _normalize_status_codes(expected_status, default=(200,))
        self._absent = _normalize_status_codes(absent_status, default=())
        self._timeout = float(timeout)

    def resolve(self, action: Action) -> Resolution | None:
        target = _resolve_str_arg(self._url, self._url_key, action)
        if target is None:
            return None
        parsed = urlsplit(target)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ReconcilerConfigError(f"http_status URL must be an http(s) URL, got {target!r}")
        status, resp_headers = _http_probe_request(
            target,
            method=self._method,
            headers=self._headers,
            timeout=self._timeout,
        )
        safe_target = _redact_url(target)
        evidence = {
            "url": safe_target,
            "method": self._method,
            "status": status,
            **({"etag": resp_headers["etag"]} if "etag" in resp_headers else {}),
        }
        ext_id = f"{self._method} {safe_target} -> {status}"
        if status in self._expected:
            return Resolution(
                occurred=True,
                external_id=ext_id,
                result=evidence,
                note=f"http_status {self._method} {safe_target} returned {status}",
            )
        if status in self._absent:
            return Resolution(
                occurred=False,
                external_id=ext_id,
                result=evidence,
                note=f"http_status {self._method} {safe_target} returned absent status {status}",
            )
        return None


_SQL_FORBIDDEN_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "GRANT",
        "REVOKE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "MERGE",
        "CALL",
        "COPY",
    }
)

_SQL_STRING_OR_COMMENT_RE = re.compile(
    r"--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"",
    re.DOTALL,
)


def validate_readonly_sql(query: str) -> str:
    """Ensure ``query`` is a single read-only SELECT or WITH statement."""
    if not isinstance(query, str) or not query.strip():
        raise ReconcilerConfigError("sql_query 'query' must be a non-empty SQL string")
    stripped_comments = _SQL_STRING_OR_COMMENT_RE.sub(" ", query).strip()
    if stripped_comments.endswith(";"):
        stripped_comments = stripped_comments[:-1].strip()
    if ";" in stripped_comments:
        raise ReconcilerConfigError("sql_query allows only a single SQL statement")
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", stripped_comments)
    if not tokens:
        raise ReconcilerConfigError("sql_query 'query' contains no SQL statement")
    first = tokens[0].upper()
    if first not in ("SELECT", "WITH"):
        raise ReconcilerConfigError(
            f"sql_query must be a read-only SELECT or WITH statement, got {first!r}"
        )
    forbidden = [tok.upper() for tok in tokens if tok.upper() in _SQL_FORBIDDEN_KEYWORDS]
    if forbidden:
        raise ReconcilerConfigError(
            f"sql_query rejects non-read-only keyword(s): {', '.join(sorted(set(forbidden)))}"
        )
    cleaned = query.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    return cleaned


def _sqlite_target_from_dsn(dsn: str) -> str:
    if dsn == ":memory:" or not dsn.startswith("sqlite:"):
        return dsn
    if dsn == "sqlite:///:memory:" or dsn == "sqlite://:memory:":
        return ":memory:"
    if dsn.startswith("sqlite:///"):
        return dsn[len("sqlite:///") :]
    if dsn.startswith("sqlite://"):
        return dsn[len("sqlite://") :]
    raise ReconcilerConfigError(f"unsupported SQLite DSN {dsn!r}")


class SqlQueryReconciler(Reconciler):
    """Settles an uncertain action by running a read-only SQL query."""

    name = "sql_query"

    def __init__(
        self,
        dsn: str,
        query: str,
        *,
        params: list[Any] | dict[str, Any] | None = None,
        param_keys: list[str] | dict[str, str] | None = None,
        expected_count: int | None = None,
        expected_value: Any = None,
        has_expected_value: bool = False,
        timeout: float = 10.0,
    ) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ReconcilerConfigError("sql_query requires a non-empty 'dsn'")
        self._dsn = dsn.strip()
        self._query = validate_readonly_sql(query)
        self._params = params
        self._param_keys = param_keys
        self._expected_count = expected_count
        self._expected_value = expected_value
        self._has_expected_value = has_expected_value
        self._timeout = float(timeout)

    def _bind_params(self, action: Action) -> list[Any] | dict[str, Any] | None:
        if self._param_keys is not None:
            if isinstance(self._param_keys, list):
                values: list[Any] = []
                for key in self._param_keys:
                    if key not in action.arguments:
                        return None
                    values.append(action.arguments[key])
                return values
            bound: dict[str, Any] = {}
            for sql_name, arg_key in self._param_keys.items():
                if arg_key not in action.arguments:
                    return None
                bound[sql_name] = action.arguments[arg_key]
            return bound
        if self._params is not None:
            return self._params
        return []

    def _execute_sqlite(self, bound: list[Any] | dict[str, Any]) -> list[tuple[Any, ...]]:
        target = _sqlite_target_from_dsn(self._dsn)
        conn = sqlite3.connect(target, timeout=self._timeout)
        deadline = time.monotonic() + self._timeout
        try:
            conn.set_progress_handler(
                lambda: 1 if time.monotonic() > deadline else 0,
                1000,
            )
            conn.execute("PRAGMA query_only = ON")
            cur = conn.execute(self._query, bound)
            return list(cur.fetchall())
        finally:
            conn.close()

    def _execute_postgres(self, bound: list[Any] | dict[str, Any]) -> list[tuple[Any, ...]]:
        try:
            import psycopg
        except ImportError as exc:
            raise ReconcilerConfigError(
                "psycopg is required for PostgreSQL sql_query probes; install the 'postgres' extra"
            ) from exc

        connect_timeout = max(1, int(self._timeout))
        stmt_ms = max(1, int(self._timeout * 1000))
        with psycopg.connect(
            self._dsn,
            connect_timeout=connect_timeout,
            options=f"-c statement_timeout={stmt_ms}",
        ) as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(self._query, bound)
                return list(cur.fetchall())

    def resolve(self, action: Action) -> Resolution | None:
        bound = self._bind_params(action)
        if bound is None:
            return None
        lowered = self._dsn.lower()
        if lowered.startswith(("postgresql://", "postgres://")):
            rows = self._execute_postgres(bound)
        elif lowered == ":memory:" or lowered.startswith("sqlite:") or "://" not in self._dsn:
            rows = self._execute_sqlite(bound)
        else:
            raise ReconcilerConfigError(f"unsupported sql_query DSN scheme in {self._dsn!r}")

        row_count = len(rows)
        first_val = rows[0][0] if row_count > 0 and len(rows[0]) > 0 else None
        checks: list[bool] = []
        if self._expected_count is not None:
            checks.append(row_count == self._expected_count)
        if self._has_expected_value:
            checks.append(row_count > 0 and first_val == self._expected_value)
        matched = all(checks) if checks else row_count > 0

        evidence: dict[str, Any] = {"row_count": row_count}
        if row_count > 0 and len(rows[0]) > 0:
            evidence["first_value"] = first_val
        note = (
            f"sql_query matched ({row_count} row(s))"
            if matched
            else f"sql_query did not match ({row_count} row(s))"
        )
        return Resolution(
            occurred=matched,
            external_id=str(first_val) if matched and first_val is not None else None,
            result=evidence,
            note=note,
        )


class S3HeadReconciler(Reconciler):
    """Settles an uncertain action by probing an S3 or S3-compatible object via HEAD."""

    name = "s3_head"

    def __init__(
        self,
        *,
        url: str | None = None,
        url_key: str | None = None,
        endpoint: str | None = None,
        endpoint_key: str | None = None,
        bucket: str | None = None,
        bucket_key: str | None = None,
        key: str | None = None,
        key_key: str | None = None,
        region: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        session_token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._url = url
        self._url_key = url_key
        self._endpoint = endpoint
        self._endpoint_key = endpoint_key
        self._bucket = bucket
        self._bucket_key = bucket_key
        self._key = key
        self._key_key = key_key
        self._region = region
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key
        self._session_token = session_token
        self._timeout = float(timeout)

    def _resolve_http_head(self, target_url: str, label: str) -> Resolution | None:
        parsed = urlsplit(target_url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ReconcilerConfigError(f"s3_head URL must be an http(s) URL, got {target_url!r}")
        status, resp_headers = _http_probe_request(
            target_url,
            method="HEAD",
            timeout=self._timeout,
        )
        etag = resp_headers.get("etag")
        evidence: dict[str, Any] = {"target": label, "status": status}
        if etag:
            evidence["etag"] = etag
        if status == 200:
            return Resolution(
                occurred=True,
                external_id=etag or label,
                result=evidence,
                note=f"s3_head found object at {label} (200)",
            )
        if status == 404:
            return Resolution(
                occurred=False,
                external_id=label,
                result=evidence,
                note=f"s3_head object absent at {label} (404)",
            )
        return None

    def _resolve_boto3_head(
        self,
        *,
        endpoint: str | None,
        bucket: str,
        key: str,
        access_key: str | None,
        secret_key: str | None,
        session_token: str | None,
        region: str | None,
    ) -> Resolution | None:
        try:
            import boto3
            from botocore.config import Config
            from botocore.exceptions import ClientError
        except ImportError as exc:
            raise ReconcilerConfigError(
                "boto3 is required for credentialed s3_head probes without a pre-signed URL"
            ) from exc

        cfg = Config(
            connect_timeout=self._timeout,
            read_timeout=self._timeout,
            retries={"max_attempts": 1},
        )
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            aws_session_token=session_token,
            config=cfg,
        )
        label = f"s3://{bucket}/{key}"
        try:
            resp = client.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            err = exc.response.get("Error", {}) if hasattr(exc, "response") else {}
            code = str(err.get("Code", ""))
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status == 404 or code in ("404", "NoSuchKey", "NotFound"):
                return Resolution(
                    occurred=False,
                    external_id=label,
                    result={"bucket": bucket, "key": key, "status": 404, "code": code},
                    note=f"s3_head object absent at {label} (404)",
                )
            if status in (401, 403) or (isinstance(status, int) and status >= 500):
                return None
            raise

        etag = resp.get("ETag")
        evidence: dict[str, Any] = {"bucket": bucket, "key": key, "status": 200}
        if etag:
            evidence["etag"] = etag
        return Resolution(
            occurred=True,
            external_id=etag or label,
            result=evidence,
            note=f"s3_head found object at {label} (200)",
        )

    def resolve(self, action: Action) -> Resolution | None:
        direct_url = _resolve_str_arg(self._url, self._url_key, action)
        if direct_url is not None:
            return self._resolve_http_head(direct_url, _redact_url(direct_url))

        bucket = _resolve_str_arg(self._bucket, self._bucket_key, action)
        key = _resolve_str_arg(self._key, self._key_key, action)
        if bucket is None or key is None:
            return None

        endpoint = _resolve_str_arg(self._endpoint, self._endpoint_key, action)
        access_key = self._access_key_id or os.environ.get("AWS_ACCESS_KEY_ID")
        secret_key = self._secret_access_key or os.environ.get("AWS_SECRET_ACCESS_KEY")
        session_token = self._session_token or os.environ.get("AWS_SESSION_TOKEN")
        region = (
            self._region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        )

        if endpoint is not None and not (access_key and secret_key):
            parts = urlsplit(endpoint)
            if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
                raise ReconcilerConfigError(
                    f"s3_head endpoint must be an http(s) URL, got {endpoint!r}"
                )
            base_path = parts.path.rstrip("/")
            obj_path = f"{base_path}/{quote(bucket, safe='')}/{quote(key, safe='/')}"
            target_url = urlunsplit((parts.scheme, parts.netloc, obj_path, "", ""))
            return self._resolve_http_head(target_url, f"s3://{bucket}/{key}")

        return self._resolve_boto3_head(
            endpoint=endpoint,
            bucket=bucket,
            key=key,
            access_key=access_key,
            secret_key=secret_key,
            session_token=session_token,
            region=region,
        )


def build_probe(spec: Mapping[str, Any], storage: Storage, run_id: str) -> Reconciler:
    """Build one of the built-in evidence probes from a registry spec.

    Only handles the built-in types; the command probe is wrapped where the
    registry is parsed (``continuum.reconcilers``), so this function stays free
    of the subprocess dependency and importable from there without a cycle.
    """
    kind = spec.get("type")
    if kind == OtelSpanReconciler.name:
        return OtelSpanReconciler(
            storage,
            run_id,
            tool=spec.get("tool"),
            identity_keys=tuple(spec.get("identity", _DEFAULT_IDENTITY_KEYS)),
        )
    if kind == ArtifactCheckReconciler.name:
        return ArtifactCheckReconciler(
            spec.get("path"),
            path_key=spec.get("path_key"),
            expect_sha256=spec.get("expect_sha256"),
        )
    if kind == HttpStatusReconciler.name:
        return HttpStatusReconciler(
            spec.get("url"),
            url_key=spec.get("url_key"),
            method=spec.get("method", "GET"),
            headers=spec.get("headers"),
            expected_status=spec.get("expected_status", (200,)),
            absent_status=spec.get("absent_status"),
            timeout=float(spec.get("timeout", 10.0)),
        )
    if kind == SqlQueryReconciler.name:
        return SqlQueryReconciler(
            spec.get("dsn", ""),
            spec.get("query", ""),
            params=spec.get("params"),
            param_keys=spec.get("param_keys"),
            expected_count=spec.get("expected_count"),
            expected_value=spec.get("expected_value"),
            has_expected_value="expected_value" in spec,
            timeout=float(spec.get("timeout", 10.0)),
        )
    if kind == S3HeadReconciler.name:
        return S3HeadReconciler(
            url=spec.get("url"),
            url_key=spec.get("url_key"),
            endpoint=spec.get("endpoint"),
            endpoint_key=spec.get("endpoint_key"),
            bucket=spec.get("bucket"),
            bucket_key=spec.get("bucket_key"),
            key=spec.get("key"),
            key_key=spec.get("key_key"),
            region=spec.get("region"),
            access_key_id=spec.get("access_key_id"),
            secret_access_key=spec.get("secret_access_key"),
            session_token=spec.get("session_token"),
            timeout=float(spec.get("timeout", 10.0)),
        )
    raise ReconcilerConfigError(f"unknown probe type {kind!r}")


class ReconcilerConfigError(ValueError):
    """A built-in probe spec cannot be honoured."""


def ebpf_collector_available() -> bool:
    """True when an out-of-process eBPF collector appears usable.

    Linux-only by construction: Tetragon and AgentSight are eBPF tooling, and
    ``shutil.which`` returns ``None`` for a binary that is not on PATH. Tests
    that exercise a real collector skip on a False return, so CI on a machine
    without one stays green without a collector being faked (issue #268 AC4).
    """
    if sys.platform == "win32" or sys.platform == "darwin":
        return False
    return any(shutil.which(name) is not None for name in ("tetra", "agentsight"))
