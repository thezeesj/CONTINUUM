"""Pre-action gating for external side effects (issue #217).

The two-phase action protocol is only as strong as the model's willingness to
follow it. Observation (#210) records what happened; it cannot stop an
unclaimed side effect from firing. Harnesses that support pre-tool-use hooks
which can *deny* a call make enforcement possible at the host layer, outside
the model's control.

This module holds the pure decision logic so it can be tested exhaustively
without a harness:

- :func:`load_gate_config` reads ``.continuum/gate.json``, which registers
  side-effect tools and the stable-key templates that identify their
  operations.
- :func:`render_key` derives the idempotency key from the call's structured
  arguments using the configured template. Keys come from configuration, never
  from LLM-authored strings.
- :func:`decide` answers one question: may this tool call proceed?

The decision rule mirrors the ledger's semantics exactly. A gated call is
allowed only when a live claim (status ``STARTED``) already exists for its
derived key. Anything else is denied with instructions: unclaimed calls are
told how to claim, completed calls are told the effect already happened (this
is the dedup verdict made physical), uncertain calls are told to reconcile,
and closed attempts are told to claim again. When the config file exists but
is malformed the gate fails closed: a file someone wrote is a statement of
intent, and silently letting everything through would defeat it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from continuum.actions.idempotency import idempotency_key
from continuum.events import EventType

if TYPE_CHECKING:
    from continuum.adapters.verification import ConsensusResult, SecondModelConfig

__all__ = [
    "BUDGET_MODES",
    "DEFAULT_ALLOWED_METHODS",
    "DEFAULT_GATE_CONFIG_PATH",
    "Decision",
    "GateBudgetSettings",
    "GateConfigError",
    "MEMORY_KEY_PREFIX",
    "MEMORY_KEY_PREFIXES",
    "MEMORY_REQUIRED_FIELDS",
    "is_memory_template",
    "is_memory_key",
    "split_memory_key",
    "load_gate_config",
    "load_gate_budget_config",
    "check_action_budgets",
    "load_gate_authorizations",
    "authorize_method",
    "load_second_model_config",
    "normalize_key_value",
    "render_key",
    "derive_memory_key",
    "decide",
    "collect_consumed_authorities",
    "is_authority_consumed",
    "collect_argument_values",
    "find_consumed_authority",
    "consumed_authority_reason",
]

#: Allowed enforcement modes for gate budget checks.
BUDGET_MODES = ("fail_closed", "advisory_only")

#: Safe read-only HTTP method default for per-method authorization.
DEFAULT_ALLOWED_METHODS = ("GET",)

#: Where the gate configuration lives, relative to the project root the hook
#: runs in. JSON, matching the existing ``.continuum/mcp-policy.json``
#: convention.
DEFAULT_GATE_CONFIG_PATH = ".continuum/gate.json"

#: Prefix for memory-store keys. The gate treats this as a global namespace
#: so the ledger's ``action_index`` can catch a double-write from a later run.
#: See ``docs/guides/memory_governance.md`` and issue #565 (parent #304).
MEMORY_KEY_PREFIX = "mem:"
MEMORY_KEY_PREFIXES = ("mem:", "memory:")

#: Required placeholders for a memory-store template. ``tenant`` carries the
#: tenancy boundary, ``store_id`` names the backing store, ``record_key`` is
#: the record identity. Different tenants produce different keys, so a key for
#: acme never dedupes against one for globex even when the record_key matches.
MEMORY_REQUIRED_FIELDS = ("store_id", "tenant", "record_key")


class GateConfigError(ValueError):
    """The gate configuration exists but cannot be honoured."""


def collect_consumed_authorities(events: Any) -> dict[str, Any]:
    """Scan events for AUTHORITY_CONSUMED and return map authority_id to event.

    First consumption wins, the log is append-only, but a later
    AUTHORITY_RECONCILED with valid true clears the consumed mark, which
    is how an external probe can re-validate an authority. Valid false
    keeps it blocked, unknown leaves it blocked.
    """
    consumed: dict[str, Any] = {}
    for ev in events:
        ev_type = getattr(ev, "type", None)
        payload = getattr(ev, "payload", {}) or {}
        if ev_type is EventType.AUTHORITY_CONSUMED:
            aid = payload.get("authority_id")
            if isinstance(aid, str) and aid not in consumed:
                consumed[aid] = ev
        elif ev_type is EventType.AUTHORITY_RECONCILED:
            aid = payload.get("authority_id")
            valid = payload.get("valid")
            if isinstance(aid, str) and aid in consumed and valid is True:
                # External probe says authority is still valid, unblock
                del consumed[aid]
    return consumed


def is_authority_consumed(authority_id: str, consumed: Mapping[str, Any] | None) -> bool:
    """True when ``authority_id`` is marked consumed.

    ``consumed`` is the map :func:`collect_consumed_authorities` builds: the
    authority id keyed to the AUTHORITY_CONSUMED ``Event`` that spent it, not to
    a bare payload dict. An empty map or ``None`` means nothing is spent. This
    is the single definition of the check: both :func:`decide` and the gateway's
    ``match_route`` route through it instead of testing membership inline, so the
    two enforcement seams cannot drift apart (#1154).
    """
    if not consumed:
        return False
    return authority_id in consumed


#: Depth the argument walk descends. Nesting beyond this is not a shape any
#: real tool argument takes, and the bound keeps a hostile payload from turning
#: a safety check into unbounded work (issue #1074).
_MAX_ARGUMENT_DEPTH = 8

#: Cap on collected values, for the same reason: the check stops early rather
#: than walk an exhaustively large structure.
_MAX_ARGUMENT_VALUES = 10_000


def collect_argument_values(
    arguments: Any,
    *,
    max_depth: int = _MAX_ARGUMENT_DEPTH,
    max_values: int = _MAX_ARGUMENT_VALUES,
) -> list[str]:
    """Every string value in an argument structure, at any depth.

    The authority-resurrection checks are value-based by design: they match on
    the authority id itself rather than on the field name carrying it, so drift
    in argument *names* cannot resurrect a spent credential (issue #289b).
    Argument *shape* drift defeats a top-level-only scan in exactly the same
    way -- ``{"payment": {"auth_token": "cred-1"}}`` is an ordinary argument
    shape for a credentials tool -- so the walk recurses through nested
    mappings and sequences as well (issue #1074).

    Bounded: the walk stops at ``max_depth`` and after ``max_values`` strings,
    so the check stays cheap on hostile input.
    """
    values: list[str] = []
    stack: list[tuple[Any, int]] = [(arguments, 0)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, str):
            values.append(item)
            if len(values) >= max_values:
                break
            continue
        if depth >= max_depth:
            continue
        if isinstance(item, Mapping):
            stack.extend((value, depth + 1) for value in item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            stack.extend((value, depth + 1) for value in item)
    return values


def find_consumed_authority(
    arguments: Any,
    consumed_authorities: Mapping[str, Any] | None,
) -> tuple[str | None, Any]:
    """The first consumed authority appearing anywhere in ``arguments``.

    Returns ``(authority_id, event)``, or ``(None, None)`` when no argument
    value is a consumed authority. Value-based and shape-agnostic, so a spent
    credential is refused whether it sits at the top level or nested in a dict
    or list (issue #1074). This is the shared scan the gate, the gateway and
    the ledger's claim all use, so the three cannot disagree about depth.
    """
    if not consumed_authorities:
        return None, None
    for value in collect_argument_values(arguments):
        ev = consumed_authorities.get(value)
        if ev is not None:
            return value, ev
    return None, None


def consumed_authority_reason(authority_id: str, ev: Any) -> str:
    """The denial message for a resurrected authority, shared by every enforcer.

    Accepts the event object the storage returns and the dict form some tests
    and callers use, so the message cannot drift between the gate, the gateway
    and the ledger.
    """
    if hasattr(ev, "sequence"):
        seq: Any = ev.sequence
        payload: Any = getattr(ev, "payload", {}) or {}
    else:
        seq = ev.get("sequence", "?")
        payload = ev.get("payload", {}) or {}
    consumer = payload.get("consumer_run_id", "?") if isinstance(payload, Mapping) else "?"
    return (
        f"Authority {authority_id!r} consumed at seq {seq} by run {consumer!r}. "
        "Obtain a fresh authority."
    )


@dataclass(frozen=True)
class GateBudgetSettings:
    """Budget configuration referenced from a gate config file."""

    budgets_path: Path | None = None
    budget_mode: str = "fail_closed"


@dataclass(frozen=True)
class Decision:
    """The outcome of one gate evaluation."""

    allow: bool
    reason: str
    #: Fork candidates (#259): journalled same-type actions this denied call
    #: resembles by resource tokens. Non-empty only on unclaimed denials that
    #: look like deliberate divergence after a restore, never on allow.
    fork_candidates: tuple[Any, ...] = ()
    #: Optional second-model consensus verdict when enabled in gate config (#2168).
    consensus: ConsensusResult | None = None
    #: Structured budget evaluation outcome when budget enforcement is active.
    budget_status: dict[str, Any] | None = None


def is_memory_template(template: str) -> bool:
    """Whether a template governs a memory-store write.

    Memory templates are identified by the ``mem:`` prefix. The prefix makes
    the identity tenant-scoped and global to the store, not to the run, so
    the ledger's ``action_index`` can catch a double-write from a later run.
    """
    return template.startswith(MEMORY_KEY_PREFIXES)


def is_memory_key(rendered: str) -> bool:
    """Whether a rendered key is a memory-store identity."""
    return rendered.startswith(MEMORY_KEY_PREFIXES)


def split_memory_key(rendered: str) -> tuple[str, str] | None:
    """The ``(tenant, record_key)`` a memory key is scoped to, or None.

    A memory key carries the tenant in a fixed position so the boundary is part
    of the identity rather than something the caller asserts alongside it. Two
    shapes are in circulation and both put the tenant third:

    ``mem:{store_id}:{tenant}:{record_key...}`` and
    ``memory:{store_id}:{tenant}:{namespace}:{record_key...}``.

    The record key keeps any colons it contains (``doc:section:1`` is one record
    key, not three segments), so the whole tail after the tenant-identifying
    prefix is returned verbatim. Returns None when the key is not a memory key
    or does not carry enough segments to place the tenant, because a key that
    cannot be parsed cannot be shown to belong to anyone and must not be
    silently attributed (issue #1417).
    """
    if not is_memory_key(rendered):
        return None
    parts = rendered.split(":")
    if rendered.startswith("memory:"):
        # memory:{store_id}:{tenant}:{namespace}:{record_key...}
        if len(parts) < 5:
            return None
        return parts[2], ":".join(parts[4:])
    # mem:{store_id}:{tenant}:{record_key...}
    if len(parts) < 4:
        return None
    return parts[2], ":".join(parts[3:])


def _validate_allowed_methods(location: Path, owner: str, raw_methods: Any) -> tuple[str, ...]:
    if (
        not isinstance(raw_methods, list)
        or not raw_methods
        or not all(isinstance(m, str) and m.strip() for m in raw_methods)
    ):
        raise GateConfigError(
            f"{location}: {owner} 'allowed_methods' must be a non-empty list of HTTP method names"
        )
    return tuple(m.strip().upper() for m in raw_methods)


def _read_raw_gate_config(path: Path) -> tuple[dict[str, Any], Path] | None:
    """Validate and return the raw gate registry mapping plus its resolved path."""
    if not path.exists():
        return None
    location = path.resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateConfigError(f"{location} is not valid JSON ({exc})") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("tools", {}), dict):
        raise GateConfigError(f"{location}: expected {{'tools': {{...}}}}")
    raw_budgets = raw.get("budgets")
    if raw_budgets is not None and (not isinstance(raw_budgets, str) or not raw_budgets.strip()):
        raise GateConfigError(f"{location}: 'budgets' must be a non-empty string path")

    budget_mode = raw.get("budget_mode")
    if budget_mode is not None and (
        not isinstance(budget_mode, str) or budget_mode not in BUDGET_MODES
    ):
        raise GateConfigError(f"{location}: 'budget_mode' must be one of {', '.join(BUDGET_MODES)}")

    raw_second_model = raw.get("second_model")
    if raw_second_model is not None:
        from continuum.adapters.verification import parse_second_model_config

        try:
            parse_second_model_config(raw_second_model, location=f"{location}: second_model")
        except ValueError as exc:
            raise GateConfigError(str(exc)) from exc
    tools = raw.get("tools") or {}
    for tool, spec in tools.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("key_template"), str):
            raise GateConfigError(f"{location}: tool {tool!r} needs a string 'key_template'")
        if spec.get("action_type") is not None and not isinstance(spec.get("action_type"), str):
            raise GateConfigError(f"{location}: tool {tool!r} 'action_type' must be a string")
        for dep_field in ("dependency", "dep_scope"):
            dep_val = spec.get(dep_field)
            if dep_val is not None and not isinstance(dep_val, str):
                raise GateConfigError(f"{location}: tool {tool!r} {dep_field!r} must be a string")
        if spec.get("allowed_methods") is not None:
            _validate_allowed_methods(location, f"tool {tool!r}", spec["allowed_methods"])
        raw_tool_second_model = spec.get("second_model")
        if raw_tool_second_model is not None:
            from continuum.adapters.verification import parse_second_model_config

            try:
                parse_second_model_config(
                    raw_tool_second_model, location=f"{location}: tool {tool!r} second_model"
                )
            except ValueError as exc:
                raise GateConfigError(str(exc)) from exc
        raw_similarity = spec.get("similarity")
        if raw_similarity is not None:
            from continuum.replay_similarity import similarity_backend

            try:
                similarity_backend(raw_similarity)
            except (ValueError, TypeError) as exc:
                raise GateConfigError(
                    f"{location}: tool {tool!r} 'similarity' is invalid: {exc}"
                ) from exc
        template = spec.get("key_template", "")
        if is_memory_template(template):
            import string as _string

            fields = {name for _, name, _, _ in _string.Formatter().parse(template) if name}
            has_tenant = "tenant" in fields or "tenant_id" in fields
            required = (
                ("store_id", "namespace", "record_key")
                if template.startswith("memory:")
                else ("store_id", "record_key")
            )
            missing = [f for f in required if f not in fields]
            if not has_tenant:
                missing.append("tenant")
            required_fields = (
                ("store_id", "tenant", "namespace", "record_key")
                if template.startswith("memory:")
                else MEMORY_REQUIRED_FIELDS
            )
            if missing:
                raise GateConfigError(
                    f"{location}: tool {tool!r} memory template {template!r} "
                    f"must include placeholders {required_fields}, missing {missing}"
                )
    raw_auth = raw.get("authorizations")
    if raw_auth is not None:
        if not isinstance(raw_auth, dict):
            raise GateConfigError(f"{location}: 'authorizations' must be a mapping")
        for auth_key, auth_spec in raw_auth.items():
            if not isinstance(auth_spec, dict):
                raise GateConfigError(f"{location}: authorization {auth_key!r} must be an object")
            if auth_spec.get("allowed_methods") is not None:
                _validate_allowed_methods(
                    location,
                    f"authorization {auth_key!r}",
                    auth_spec["allowed_methods"],
                )
    return raw, location


def load_gate_config(path: Path) -> dict[str, dict[str, Any]] | None:
    """Read the gate registry. Returns None when no configuration exists.

    A missing file means "no gate configured", which is distinct from a file
    that exists and is broken: the latter raises rather than degrading into
    silently passing every call.
    """
    loaded = _read_raw_gate_config(path)
    if loaded is None:
        return None
    raw, _ = loaded
    return dict(raw.get("tools") or {})


def load_gate_budget_config(path: Path) -> GateBudgetSettings:
    """Read optional ``budgets`` path and ``budget_mode`` from a gate config file."""
    loaded = _read_raw_gate_config(path)
    if loaded is None:
        return GateBudgetSettings()
    raw, location = loaded
    raw_budgets = raw.get("budgets")
    budgets_path: Path | None = None
    if isinstance(raw_budgets, str):
        candidate = Path(raw_budgets)
        if candidate.is_absolute():
            budgets_path = candidate
        else:
            beside_config = location.parent / candidate
            if beside_config.exists() or not candidate.exists():
                budgets_path = beside_config
            else:
                budgets_path = candidate.resolve()
    budget_mode = str(raw.get("budget_mode") or "fail_closed")
    return GateBudgetSettings(budgets_path=budgets_path, budget_mode=budget_mode)


def load_gate_authorizations(path: Path) -> dict[str, dict[str, Any]]:
    """Load optional per-authorization ``allowed_methods`` rules from gate config."""
    loaded = _read_raw_gate_config(path)
    if loaded is None:
        return {}
    raw, _ = loaded
    auth = raw.get("authorizations")
    return dict(auth) if isinstance(auth, dict) else {}


def authorize_method(
    config: Mapping[str, Any] | None,
    target: str,
    method: str,
    *,
    authorization_id: str | None = None,
    authorizations: Mapping[str, Any] | None = None,
    default_methods: tuple[str, ...] = DEFAULT_ALLOWED_METHODS,
) -> Decision:
    """Enforce per-method authorization for one tool or authorization bucket.

    Defaults to ``GET`` only unless ``allowed_methods`` explicitly opts into
    mutating HTTP methods.
    """
    normalized_method = str(method).strip().upper()
    allowed: tuple[str, ...] | None = None

    auth_map = authorizations
    if (
        auth_map is None
        and isinstance(config, Mapping)
        and isinstance(config.get("authorizations"), Mapping)
    ):
        auth_map = config["authorizations"]
    tools_map = (
        config["tools"]
        if isinstance(config, Mapping) and isinstance(config.get("tools"), Mapping)
        else config
    )

    if isinstance(auth_map, Mapping):
        for lookup in (authorization_id, target):
            if lookup and isinstance(auth_map.get(lookup), Mapping):
                entry = auth_map[lookup]
                raw_allowed = entry.get("allowed_methods")
                if isinstance(raw_allowed, (list, tuple)):
                    allowed = tuple(str(m).strip().upper() for m in raw_allowed)
                    break

    if allowed is None and isinstance(tools_map, Mapping):
        spec = tools_map.get(target)
        if isinstance(spec, Mapping):
            raw_allowed = spec.get("allowed_methods")
            if isinstance(raw_allowed, (list, tuple)):
                allowed = tuple(str(m).strip().upper() for m in raw_allowed)

    effective_allowed = (
        allowed if allowed is not None else tuple(m.upper() for m in default_methods)
    )
    if normalized_method not in effective_allowed:
        return Decision(
            False,
            f"method {normalized_method!r} is not permitted for {target!r} "
            f"(allowed_methods: {list(effective_allowed)})",
        )
    return Decision(True, f"method {normalized_method!r} permitted for {target!r}")


def load_second_model_config(path: Path) -> SecondModelConfig | None:
    """Read optional ``second_model`` configuration from ``gate.json`` (issue #2168)."""
    if not path.exists():
        return None
    location = path.resolve()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateConfigError(f"{location} is not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise GateConfigError(f"{location}: expected {{'tools': {{...}}}}")
    section = raw.get("second_model")
    if section is None:
        return None
    from continuum.adapters.verification import parse_second_model_config

    try:
        return parse_second_model_config(section, location=f"{location}: second_model")
    except ValueError as exc:
        raise GateConfigError(str(exc)) from exc


def normalize_key_value(value: Any) -> Any:
    """Surrounding whitespace stripped from a string value, others untouched.

    Two calls that name the same resource must derive the same key, and an
    LLM-authored argument routinely arrives as ``" 123 "`` or ``"123\\n"``. Left
    alone, ``invoice: 123 `` and ``invoice:123`` are different ledger keys, so
    the second call finds no live claim of its own and the dedup verdict the
    gate exists to deliver never fires -- the same side effect can happen twice.

    Only ``str`` is touched. A template may carry a format spec (``{amount:.2f}``),
    and stringifying the value first would make that spec raise on the way to a
    key, turning a working configuration into a hard error.

    Public because the enforcing gateway derives keys from HTTP bodies the same
    way (issue #361): one rule in one place, since two copies of an identity
    rule drift into two different identities.
    """
    return value.strip() if isinstance(value, str) else value


def render_key(template: str, tool_input: Mapping[str, Any]) -> str:
    """Substitute ``{field}`` placeholders from the call's arguments.

    Only top-level argument fields are supported in v1. A placeholder with no
    matching argument raises: a template the current call cannot satisfy is a
    configuration problem worth surfacing, not something to paper over with a
    weaker identity. String values are stripped of surrounding whitespace
    (:func:`normalize_key_value`); the template itself is used verbatim.
    """
    import string

    fields = [name for _, name, _, _ in string.Formatter().parse(template) if name]
    missing = [f for f in fields if f not in tool_input]
    if missing:
        raise GateConfigError(
            f"key template {template!r} needs argument(s) {missing} "
            f"but the call supplied {sorted(tool_input)!r}"
        )
    values = {f: normalize_key_value(tool_input[f]) for f in fields}
    if is_memory_template(template):
        # A memory key's segments are colon-delimited, so a colon inside a
        # value shifts them and defeats the positional tenant check the
        # gateway performs on the rendered key (#1149). Reject at the
        # boundary rather than letting an ambiguous key be emitted. Only the
        # placeholders before the terminal segment can shift the positions:
        # a colon in the last field stays inside it and is re-parsed
        # downstream as ":".join(parts[3:]), so record keys like
        # "doc:section:1" keep working. The check reads the formatted value
        # rather than only ``str`` ones: ``normalize_key_value`` passes other
        # types through, and ``str.format`` renders a list such as
        # ``["x:acme:"]`` as ``['x:acme:']``, which carries the same shifting
        # colon without ever being a string.
        guarded = set(fields[:-1])
        for field, value in values.items():
            if field in guarded and ":" in str(value):
                raise GateConfigError(
                    f"memory template {template!r} field {field!r} must not contain ':' "
                    f"(it would shift the key's colon-delimited segments), got {value!r}"
                )
    return template.format(**values)


def _expected_key(action_type: str, run_id: str, rendered: str) -> str:
    """The exact ledger key a claim of this operation must have produced.

    Memory keys (``mem:``) are global to the store, not to the run, so they
    use ``scope=None``. This lets the ledger's ``action_index`` catch a
    double-write from a later run, which is the tenancy and erasure property
    memory governance needs (issue #565). All other keys stay run-scoped.
    """
    if is_memory_key(rendered):
        return str(idempotency_key(action_type, None, scope=None, key=rendered))
    return str(idempotency_key(action_type, None, scope=run_id, key=rendered))


def derive_memory_key(
    tool_input: Mapping[str, Any], *, template: str = "mem:{store_id}:{tenant}:{record_key}"
) -> str:
    """Derive a tenant-scoped memory key from arguments using a template.

    Convenience wrapper around :func:`render_key` that enforces the memory
    convention. The default template matches the documented example
    ``mem:{store_id}:{tenant}:{record_key}`` and the pgvector and Mem0
    examples in ``.continuum/gate.json.example``.
    """
    rendered = render_key(template, tool_input)
    if not is_memory_key(rendered):
        raise GateConfigError(f"memory key must start with {MEMORY_KEY_PREFIX!r}, got {rendered!r}")
    return rendered


def _resolve_gate_dependencies(
    *,
    action_type: str,
    tool_input: Mapping[str, Any],
    spec: Mapping[str, Any],
    existing_action: Any | None,
    dependency: str | None,
) -> list[str]:
    """Collect candidate dependency identifiers for a gated call."""
    from continuum.recovery.ledger import derive_recovery_dependencies, resolve_scope

    explicit: list[str] = []
    for raw_dep in (
        dependency,
        spec.get("dependency"),
        spec.get("dep_scope"),
        tool_input.get("dependency"),
        tool_input.get("dep_scope"),
    ):
        if isinstance(raw_dep, str) and raw_dep.strip():
            explicit.append(raw_dep.strip())

    derived = derive_recovery_dependencies(
        dependencies=explicit or None,
        action=existing_action,
        action_type=action_type,
    )
    resolved: list[str] = []
    for dep in derived:
        norm = resolve_scope(dep) or dep
        if norm not in resolved:
            resolved.append(norm)
    return resolved


def _resolve_authorization_candidate(
    action_type: str,
    tool_input: Mapping[str, Any],
    existing_action: Any | None,
    budgets: Mapping[str, Any],
) -> str | None:
    """Resolve the authorization-bound bucket id for a gated call, if any."""
    from continuum.actions.idempotency import resolve_authorization_id
    from continuum.budgets import AUTHORIZATION_BOUND_KEY

    auth_section = budgets.get(AUTHORIZATION_BOUND_KEY)
    by_type = auth_section.get(action_type, {}) if isinstance(auth_section, Mapping) else {}
    if not isinstance(by_type, Mapping):
        by_type = {}

    candidates: list[str] = []
    explicit_auth = tool_input.get("authorization_id")
    if isinstance(explicit_auth, str) and explicit_auth in by_type:
        candidates.append(explicit_auth)
    recorded_auth = getattr(existing_action, "budget_authorization_id", None)
    if isinstance(recorded_auth, str) and recorded_auth and recorded_auth not in candidates:
        candidates.append(recorded_auth)
    try:
        derived = resolve_authorization_id(action_type, None, tool_input)
    except Exception:
        derived = None
    if isinstance(derived, str) and derived not in candidates:
        candidates.append(derived)

    for candidate in candidates:
        if candidate in by_type:
            return candidate
    return candidates[0] if candidates else None


def check_action_budgets(
    action_type: str,
    tool_input: Mapping[str, Any],
    *,
    run_id: str,
    events: Any | None = None,
    budgets: Mapping[str, Any] | None = None,
    budget_mode: str = "fail_closed",
    recovery_ledger: Any | None = None,
    dependency: str | None = None,
    spec: Mapping[str, Any] | None = None,
    existing_action: Any | None = None,
) -> dict[str, Any] | None:
    """Evaluate action-type, authorization-bound, and dependency budgets for one call."""
    if budget_mode not in BUDGET_MODES:
        raise GateConfigError(f"'budget_mode' must be one of {', '.join(BUDGET_MODES)}")
    if budgets is None and recovery_ledger is None:
        return None

    from continuum.budgets import (
        AUTHORIZATION_BOUND_KEY,
        _max_for,
        attempts_for_type,
        evaluate_budget,
        get_remaining,
        max_attempts_for_dependency,
        would_refuse,
    )

    cfg: Mapping[str, Any] = budgets or {}
    spec_map = spec or {}
    checks: list[dict[str, Any]] = []

    if budgets is not None:
        attempts_so_far = attempts_for_type(events, action_type) if events is not None else 0
        allowed, used, limit = evaluate_budget(cfg, action_type, attempts_so_far)
        remaining = max(0, limit - used)
        checks.append(
            {
                "budget_type": "action_type",
                "target": action_type,
                "attempts": used,
                "limit": limit,
                "remaining": remaining,
                "exhausted": not allowed,
            }
        )

        auth_id = _resolve_authorization_candidate(action_type, tool_input, existing_action, cfg)
        if auth_id is not None:
            auth_section = cfg.get(AUTHORIZATION_BOUND_KEY)
            by_type = auth_section.get(action_type, {}) if isinstance(auth_section, Mapping) else {}
            entry = by_type.get(auth_id) if isinstance(by_type, Mapping) else None
            if isinstance(entry, Mapping):
                refused, _ = would_refuse(cfg, action_type, auth_id)
                rem = get_remaining(cfg, action_type, auth_id)
                auth_used = int(entry.get("counter", 0))
                auth_limit = int(entry["max_attempts"])
                auth_remaining = rem if rem is not None else max(0, auth_limit - auth_used)
                auth_exhausted = bool(refused or auth_remaining == 0)
            else:
                auth_used = 0
                auth_limit = _max_for(action_type, cfg)
                auth_remaining = max(0, auth_limit)
                auth_exhausted = auth_limit == 0
            checks.append(
                {
                    "budget_type": "authorization",
                    "target": f"{action_type}/{auth_id}",
                    "authorization_id": auth_id,
                    "attempts": auth_used,
                    "limit": auth_limit,
                    "remaining": auth_remaining,
                    "exhausted": auth_exhausted,
                }
            )

    deps = _resolve_gate_dependencies(
        action_type=action_type,
        tool_input=tool_input,
        spec=spec_map,
        existing_action=existing_action,
        dependency=dependency,
    )
    for dep in deps:
        dep_limit = max_attempts_for_dependency(cfg, dep) if budgets is not None else None
        if recovery_ledger is not None:
            dep_status = recovery_ledger.budget(
                run_id,
                dependency=dep,
                dependency_budgets=cfg if budgets is not None else None,
            )
            if dep_limit is None and not dep_status.escalated and dep_status.attempts == 0:
                continue
            eff_limit = dep_limit if dep_limit is not None else dep_status.max_attempts
            eff_used = dep_status.attempts
            eff_remaining = 0 if dep_status.escalated else max(0, eff_limit - eff_used)
            eff_exhausted = bool(dep_status.escalated or eff_remaining == 0)
            checks.append(
                {
                    "budget_type": "dependency",
                    "target": dep,
                    "attempts": eff_used,
                    "limit": eff_limit,
                    "remaining": eff_remaining,
                    "escalated": dep_status.escalated,
                    "exhausted": eff_exhausted,
                }
            )
        elif dep_limit is not None:
            checks.append(
                {
                    "budget_type": "dependency",
                    "target": dep,
                    "attempts": 0,
                    "limit": dep_limit,
                    "remaining": max(0, dep_limit),
                    "escalated": False,
                    "exhausted": dep_limit == 0,
                }
            )

    exhausted_checks = [c for c in checks if c["exhausted"]]
    reason = ""
    if exhausted_checks:
        parts = [
            f"{c['budget_type']} budget for {c['target']!r} "
            f"({c['attempts']} of {c['limit']} used, remaining={c['remaining']})"
            for c in exhausted_checks
        ]
        reason = f"BUDGET_EXHAUSTED: {'; '.join(parts)}"

    return {
        "budget_mode": budget_mode,
        "exhausted": bool(exhausted_checks),
        "reason": reason,
        "checks": checks,
        "exhausted_budgets": exhausted_checks,
    }


def _with_budget_status(decision: Decision, budget_status: dict[str, Any] | None) -> Decision:
    """Attach budget status (and advisory warning when applicable) to a Decision."""
    if budget_status is None:
        return decision
    reason = decision.reason
    if (
        decision.allow
        and budget_status.get("exhausted")
        and budget_status.get("budget_mode") == "advisory_only"
    ):
        reason = f"{reason} (advisory warning: {budget_status['reason']})"
    return Decision(
        allow=decision.allow,
        reason=reason,
        fork_candidates=decision.fork_candidates,
        budget_status=budget_status,
    )


def _apply_second_model_consensus(
    decision: Decision,
    *,
    tool_name: str,
    tool_input: Mapping[str, Any],
    second_model: SecondModelConfig | Mapping[str, Any] | None,
    consensus_verifier: Callable[[str], Any] | None,
    primary_reasoning: str,
) -> Decision:
    if not decision.allow or (second_model is None and consensus_verifier is None):
        return decision
    from continuum.security.trust_gate import verify_action

    try:
        result = verify_action(
            action=tool_name,
            context=tool_input,
            primary_reasoning=primary_reasoning,
            config=second_model,
            verifier=consensus_verifier,
        )
    except ValueError as exc:
        return Decision(
            False,
            f"gate configuration error: {exc}",
            budget_status=decision.budget_status,
        )

    if not result.agreed:
        prefix = (
            "SECOND_MODEL_DISAGREED" if result.status == "disagreed" else "SECOND_MODEL_UNAVAILABLE"
        )
        return Decision(
            False,
            f"{prefix}: {result.reason}",
            consensus=result,
            budget_status=decision.budget_status,
        )
    return Decision(
        True,
        decision.reason,
        fork_candidates=decision.fork_candidates,
        consensus=result,
        budget_status=decision.budget_status,
    )


def decide(
    config: Mapping[str, Mapping[str, Any]] | None,
    tool_name: str,
    tool_input: Mapping[str, Any],
    *,
    run_id: str,
    actions_by_key: Mapping[str, Any],
    storage: Any | None = None,
    consumed_authorities: Mapping[str, Any] | None = None,
    method: str | None = None,
    authorizations: Mapping[str, Any] | None = None,
    second_model: SecondModelConfig | Mapping[str, Any] | None = None,
    consensus_verifier: Callable[[str], Any] | None = None,
    primary_reasoning: str | None = None,
    events: Any | None = None,
    budgets: Mapping[str, Any] | None = None,
    budget_mode: str = "fail_closed",
    recovery_ledger: Any | None = None,
    dependency: str | None = None,
) -> Decision:
    """Decide whether one tool call may proceed.

    ``actions_by_key`` maps ledger keys to Action records (the output of
    ``fold_action_events`` over the run's event log). Ungated tools pass
    immediately without touching anything else. When ``storage`` is supplied
    and the rendered key is a memory-store identity (``mem:``), a foreign
    lookup via the ledger's ``action_index`` also denies a duplicate that
    was completed in another run, which is the cross-run tenancy guarantee
    for memory writes (issue #565). Authority resurrection is also checked
    when ``consumed_authorities`` is supplied (issue #289b). When ``budgets``
    or ``recovery_ledger`` are supplied, action-type, authorization-bound,
    and dependency budgets are enforced according to ``budget_mode``.
    When ``method`` is supplied alongside per-method authorization rules,
    ``authorize_method`` enforces ``GET``-only by default unless mutating
    methods are opted in. When ``second_model`` or ``consensus_verifier`` is
    provided for an allowed gated call, second-model consensus runs before
    permitting execution.
    """
    if budget_mode not in BUDGET_MODES:
        raise GateConfigError(f"'budget_mode' must be one of {', '.join(BUDGET_MODES)}")
    verdict = _decide_core(
        config,
        tool_name,
        tool_input,
        run_id=run_id,
        actions_by_key=actions_by_key,
        storage=storage,
        consumed_authorities=consumed_authorities,
        method=method,
        authorizations=authorizations,
        events=events,
        budgets=budgets,
        budget_mode=budget_mode,
        recovery_ledger=recovery_ledger,
        dependency=dependency,
    )
    if not verdict.allow:
        return verdict
    spec = config.get(tool_name) if config is not None else None
    if config is not None and spec is None:
        return verdict
    effective_sm = (
        spec.get("second_model")
        if isinstance(spec, Mapping) and spec.get("second_model") is not None
        else second_model
    )
    reasoning_text = (
        primary_reasoning
        if primary_reasoning is not None
        else str(tool_input.get("reasoning", "") or "")
    )
    return _apply_second_model_consensus(
        verdict,
        tool_name=tool_name,
        tool_input=tool_input,
        second_model=effective_sm,
        consensus_verifier=consensus_verifier,
        primary_reasoning=reasoning_text,
    )


def _decide_core(
    config: Mapping[str, Mapping[str, Any]] | None,
    tool_name: str,
    tool_input: Mapping[str, Any],
    *,
    run_id: str,
    actions_by_key: Mapping[str, Any],
    storage: Any | None = None,
    consumed_authorities: Mapping[str, Any] | None = None,
    method: str | None = None,
    authorizations: Mapping[str, Any] | None = None,
    events: Any | None = None,
    budgets: Mapping[str, Any] | None = None,
    budget_mode: str = "fail_closed",
    recovery_ledger: Any | None = None,
    dependency: str | None = None,
) -> Decision:
    """Evaluate ledger, authority, and key rules prior to second-model consensus."""
    # Authority resurrection check (issue #289b): if any string value in the
    # tool input matches a consumed authority, refuse before any ledger check.
    # The check is value-based rather than field-name based so that drift in
    # argument names does not resurrect spent authority. The scan is also
    # shape-agnostic: a value nested in a dict or list is still found, so
    # nesting the authority one level deep cannot resurrect it either
    # (issue #1074). The message names the original consumption event so the
    # operator can audit the lineage.
    if consumed_authorities:
        spent_id, ev = find_consumed_authority(tool_input, consumed_authorities)
        if spent_id is not None:
            return Decision(False, consumed_authority_reason(spent_id, ev))

    if config is None:
        return Decision(True, "no gate configured")
    spec = config.get(tool_name)
    if spec is None:
        return Decision(True, "tool is not gated")

    if method is not None and (
        spec.get("allowed_methods") is not None or authorizations is not None
    ):
        method_decision = authorize_method(
            config,
            tool_name,
            method,
            authorizations=authorizations,
        )
        if not method_decision.allow:
            return method_decision

    action_type = spec.get("action_type") or tool_name
    try:
        rendered = render_key(spec["key_template"], tool_input)
        expected_key = _expected_key(action_type, run_id, rendered)
    except GateConfigError as exc:
        return Decision(False, f"gate configuration error: {exc}")

    budget_status = check_action_budgets(
        action_type,
        tool_input,
        run_id=run_id,
        events=events,
        budgets=budgets,
        budget_mode=budget_mode,
        recovery_ledger=recovery_ledger,
        dependency=dependency,
        spec=spec,
        existing_action=actions_by_key.get(expected_key),
    )
    if budget_status is not None and budget_status["exhausted"] and budget_mode == "fail_closed":
        return Decision(False, budget_status["reason"], budget_status=budget_status)

    result = _decide_guard(
        tool_name=tool_name,
        spec=spec,
        action_type=action_type,
        rendered=rendered,
        tool_input=tool_input,
        run_id=run_id,
        actions_by_key=actions_by_key,
        storage=storage,
    )
    return _with_budget_status(result, budget_status)


def _decide_guard(
    *,
    tool_name: str,
    spec: Mapping[str, Any],
    action_type: str,
    rendered: str,
    tool_input: Mapping[str, Any],
    run_id: str,
    actions_by_key: Mapping[str, Any],
    storage: Any | None = None,
) -> Decision:
    """Evaluate claim, dedup, and reconciliation guards for one gated call."""

    # Memory-store keys are global to the backing store, not to the run.
    # Besides the local ``actions_by_key`` check below, consult the ledger's
    # action_index when a storage handle is available so a double-write from
    # a later run is caught even though that run's local log is empty.
    if is_memory_key(rendered):
        from continuum.models import ActionStatus

        global_key = _expected_key(action_type, run_id, rendered)
        action = actions_by_key.get(global_key)
        adopted_foreign = False
        if action is None and storage is not None:
            try:
                if getattr(storage, "supports_action_index", False):
                    foreign = storage.foreign_action(global_key, exclude_run=run_id)
                    if foreign is not None:
                        action = foreign
                        adopted_foreign = True
            except Exception:
                action = None
        if action is None:
            from continuum.recovery.fork import detect_fork_candidates

            candidates = tuple(
                detect_fork_candidates(
                    action_type=action_type,
                    tool_input=tool_input,
                    actions_by_key=actions_by_key,
                )
            )
            message = (
                f"side effect {action_type!r} with key {rendered!r} has no ledger claim. "
                f"Call the MCP tool continuum_intercept_action with run_id={run_id!r}, "
                f"action_type={action_type!r}, key={rendered!r} first, then repeat this call."
            )
            if candidates:
                neighbour = candidates[0]
                message += (
                    f" This call resembles journalled action {neighbour.action_id[:14]} "
                    f"({neighbour.status}, shared tokens: {', '.join(neighbour.shared_tokens[:3])}). "
                    f"If it is a deliberate new direction, branch it with: "
                    f"continuum fork {run_id} --reason '<why>' --child <new-run-id>"
                )
            return Decision(False, message, fork_candidates=candidates)
        if action.status is ActionStatus.STARTED:
            if adopted_foreign:
                # A STARTED claim in *another* run for a global memory key is a
                # concurrent write in flight, not this run's live claim. Deny it,
                # matching gateway.match_route, which refuses any foreign action
                # for the same #565 guarantee. Adopting a foreign STARTED as a
                # "live claim" would wave this run through the very cross-run
                # double-write the foreign lookup exists to catch (issue #1375).
                return Decision(
                    False,
                    f"{action_type!r} with key {rendered!r} already has a claim "
                    f"in another run (started); reconcile it first",
                )
            return Decision(True, f"live claim {rendered!r}")
        if action.status is ActionStatus.COMPLETED:
            return Decision(
                False,
                f"{action_type!r} with key {rendered!r} was already completed"
                + (f" (external id {action.external_id!r})" if action.external_id else "")
                + ". Do not repeat it.",
            )
        if action.status is ActionStatus.UNKNOWN:
            return Decision(
                False,
                f"{action_type!r} with key {rendered!r} has an unknown outcome. Call "
                f"continuum_reconcile_action for it before attempting anything further.",
            )
        return Decision(
            False,
            f"the previous attempt of {action_type!r} with key {rendered!r} is closed "
            f"(status {action.status.value}). Claim it again "
            f"through continuum_intercept_action before retrying.",
        )

    from continuum.replayguard import GuardKind
    from continuum.replayguard import evaluate as core_evaluate

    # Semantic dedup is opt-in per tool (issue #1029): a tool that renders a
    # key from free text -- "pay invoice INV-001" vs "settle INV-001" -- misses
    # its own prior claim under exact matching and fires twice. Configured
    # through the registry, defaulting to exact so every other tool is
    # unaffected. Memory keys are deliberately excluded: their duplicate check
    # is cross-run and tenancy-scoped, where a paraphrase match is not evidence
    # of the same write.
    similarity = None
    raw_similarity = spec.get("similarity")
    if raw_similarity is not None:
        try:
            from continuum.replay_similarity import similarity_backend

            similarity = similarity_backend(raw_similarity)
        except (ValueError, TypeError) as exc:
            return Decision(
                False,
                f"gate configuration error: similarity for {tool_name!r} is invalid: {exc}",
            )

    # Single source of truth (#237): the gate classifies through the shared
    # replayguard core, then renders its own registry-aware messages.
    decision = core_evaluate(
        action_type=action_type,
        rendered_key=rendered,
        run_id=run_id,
        actions_by_key=actions_by_key,
        similarity=similarity,
        arguments=tool_input,
    )
    action = actions_by_key.get(decision.key) if decision.key else None

    if decision.kind is GuardKind.ALLOW:
        return Decision(True, f"live claim {rendered!r}")
    if decision.kind is GuardKind.DENY_UNCLAIMED:
        # Fork detection (#259): an unclaimed call whose resource tokens
        # overlap journalled same-type work is what deliberate divergence
        # looks like after a restore. Surface the neighbours and the exact
        # approval command instead of a bare denial.
        from continuum.recovery.fork import detect_fork_candidates

        candidates = tuple(
            detect_fork_candidates(
                action_type=action_type,
                tool_input=tool_input,
                actions_by_key=actions_by_key,
            )
        )
        message = (
            f"side effect {action_type!r} with key {rendered!r} has no ledger claim. "
            f"Call the MCP tool continuum_intercept_action with run_id={run_id!r}, "
            f"action_type={action_type!r}, key={rendered!r} first, then repeat this call."
        )
        if candidates:
            neighbour = candidates[0]
            message += (
                f" This call resembles journalled action {neighbour.action_id[:14]} "
                f"({neighbour.status}, shared tokens: {', '.join(neighbour.shared_tokens[:3])}). "
                f"If it is a deliberate new direction, branch it with: "
                f"continuum fork {run_id} --reason '<why>' --child <new-run-id>"
            )
        return Decision(False, message, fork_candidates=candidates)
    if decision.kind is GuardKind.SKIP_DUPLICATE:
        # A similarity match answers from a differently-keyed prior, so say so:
        # without the note an operator reads this as an exact duplicate and
        # cannot tell the two renderings apart (issue #1029).
        similarity_note = ""
        if decision.matched_by_similarity and similarity is not None:
            similarity_note = (
                f" (matched by {similarity.kind.value} similarity to a prior call,"
                f" not the rendered key)"
            )
        return Decision(
            False,
            f"{action_type!r} with key {rendered!r} was already completed"
            + (f" (external id {action.external_id!r})" if action and action.external_id else "")
            + f". Do not repeat it.{similarity_note}",
        )
    if decision.kind is GuardKind.BLOCK_UNCERTAIN:
        return Decision(
            False,
            f"{action_type!r} with key {rendered!r} has an unknown outcome. Call "
            f"continuum_reconcile_action for it before attempting anything further.",
        )
    return Decision(
        False,
        f"the previous attempt of {action_type!r} with key {rendered!r} is closed "
        f"(status {action.status.value if action else 'unknown'}). Claim it again "
        f"through continuum_intercept_action before retrying.",
    )
