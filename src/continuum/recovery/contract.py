"""The recovery contract.

A contract is the machine-readable answer to "what am I allowed to do now?".
It names what was verified, what was invalidated, what must happen before
normal work resumes, and (critically) the *single* next permitted action.

One action, not a set. If a contract listed everything currently allowed, an
agent could pick the convenient one and skip reconciling the side effect it was
supposed to resolve first. Naming exactly one step makes the gate enforceable
and the ordering meaningful.

Contracts are deterministic: the same state, environment and ledger always
produce a byte-identical contract. That is what makes them auditable, diffable
and safe to compare in tests. They are sealed with an integrity hash for the
same reason checkpoints are: a contract that could be edited between issue and
enforcement would gate nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from continuum.environment.diff import EnvironmentDiff, ResourceChange, ResourceDelta
from continuum.models import (
    CONTRACT_VERSION,
    Action,
    Component,
    RecoveryContract,
    RecoverySafety,
    StateStatus,
    StateValidationResult,
    utcnow,
)
from continuum.recovery.ledger import BudgetStatus
from continuum.recovery.planner import RepairPlan
from continuum.security.hashing import hash_content, to_json
from continuum.state.validator import ValidationOutcome

__all__ = [
    "CONTRACT_DIGEST_FIELDS",
    "CONTRACT_VERSIONS",
    "CURRENT_CONTRACT_VERSION",
    "ContractVersionSpec",
    "ContractVerification",
    "canonical_digest_input",
    "contract_digest",
    "SUPPORTED_CONTRACT_VERSIONS",
    "build_contract",
    "render_budget",
    "render_contract",
    "seal_contract",
    "verify_contract",
    "verify_contract_detailed",
]


# --------------------------------------------------------------------------- #
# Compatibility versions (issue #764)
# --------------------------------------------------------------------------- #
# The contract's integrity hash covers a *published* field set, not "whatever
# the model happens to define today". That distinction is what makes a contract
# sealed by one build verifiable by another, including one that does not yet
# know a field the producer added.
#
# Each version pins the digest input exactly: which fields are covered, and
# which are deliberately excluded. A verifier that recognizes the version
# recomputes the digest over exactly that set. One that does not recognizes
# the version as unknown and fails closed (see ``verify_contract_detailed``)
# rather than hashing whatever it happens to have and silently disagreeing.
#
# Adding an optional, non-hash-covered field is *not* a version bump: an old
# verifier ignores it and the digest is unchanged. A version bumps only when a
# field's coverage changes -- it newly enters or leaves the digest, or its
# canonical serialization changes shape.


@dataclass(frozen=True)
class ContractVersionSpec:
    """The published digest rules for one contract compatibility version.

    ``covered`` and ``excluded`` partition the contract's fields. ``excluded``
    is the explicit, auditable record of what the hash *does not* protect, so
    a reader never has to infer it from the absence of a name.
    """

    version: int
    covered: frozenset[str]
    excluded: frozenset[str]
    #: Why this version exists, and what a verifier must know about it.
    note: str = ""

    @property
    def digest_fields(self) -> frozenset[str]:
        """The covered field names, sorted-collapsed for a stable digest input."""
        return self.covered


#: Fields no version ever covers. These are bookkeeping, not terms: the hash
#: itself, and ``created_at``, which is wall-clock metadata an identical
#: re-assessment would otherwise change (see ``canonical_digest_input``).
_ALWAYS_EXCLUDED: frozenset[str] = frozenset({"integrity_hash", "created_at", "contract_version"})

#: Fields every version covers. These are the contract's terms, and they have
#: been covered since the first sealed contract.
_BASE_COVERED: frozenset[str] = frozenset(
    {
        "run_id",
        "checkpoint_version",
        "recovery_status",
        "verified",
        "invalidated",
        "required_actions",
        "next_allowed_action",
        "post_checkpoint_observations",
        "liveness",
        "triggering_risks",
    }
)

#: Version 0: the contract as it existed before Phase 1's explanatory fields.
#: ``evidence`` and ``reason`` did not exist, so the digest covers nothing
#: under them. A v0 contract has no ``contract_version`` key on the wire at
#: all; it loads as v0 via the field default, and verifies against these rules.
_V0_COVERED: frozenset[str] = _BASE_COVERED

#: Version 1: the current contract. ``evidence`` and ``reason`` entered the
#: digest (Phase 1), so a contract sealed under either version can be told
#: apart by the field set its hash covers rather than by guessing.
_V1_COVERED: frozenset[str] = _BASE_COVERED | frozenset({"evidence", "reason"})

CONTRACT_VERSIONS: tuple[ContractVersionSpec, ...] = (
    ContractVersionSpec(
        version=0,
        covered=_V0_COVERED,
        excluded=_ALWAYS_EXCLUDED | frozenset({"evidence", "reason"}),
        note=(
            "The pre-Phase-1 contract: no evidence or reason fields, so the "
            "digest covers nothing under them. This is the version a legacy "
            "payload carries implicitly."
        ),
    ),
    ContractVersionSpec(
        version=1,
        covered=_V1_COVERED,
        excluded=_ALWAYS_EXCLUDED,
        note=(
            "The current contract: evidence and reason are hash-covered. "
            "Liveness carries one wall-clock reading (last_append_age) that is "
            "stripped from the digest input because two assessments of an "
            "unchanged run would otherwise seal different hashes."
        ),
    ),
)


def _spec_for_version(version: int) -> ContractVersionSpec:
    """The published spec for ``version``.

    Raises ``KeyError`` for an unknown version: this is a programming error by
    a caller that had a version string it never validated, and a silent
    fallback here would hash an invented field set.
    """
    for spec in CONTRACT_VERSIONS:
        if spec.version == version:
            return spec
    raise KeyError(
        f"unknown contract version {version}; supported: {sorted(SUPPORTED_CONTRACT_VERSIONS)}"
    )


#: The newest version this build can seal and verify.
CURRENT_CONTRACT_VERSION: int = CONTRACT_VERSION

#: All versions this build recognizes, whether or not it still seals them.
SUPPORTED_CONTRACT_VERSIONS: frozenset[int] = frozenset(spec.version for spec in CONTRACT_VERSIONS)

#: The digest fields of the version this build seals, for callers that want the
#: current rules without naming a version.
CONTRACT_DIGEST_FIELDS: frozenset[str] = _spec_for_version(CURRENT_CONTRACT_VERSION).covered


def _identifier(component: Component, component_id: str | None) -> str:
    return f"{component.value}:{component_id}" if component_id else component.value


def _namespaced(entry: Any) -> str:
    """The component identifier, with the rule that reported it (issue #761).

    A rule's findings are namespaced by its identifier so an operator reading
    ``invalidated`` or ``evidence`` can tell a built-in finding from a domain
    one, and can see *which* domain rule spoke. Built-in findings carry no
    suffix and read exactly as before.
    """
    ident = _identifier(entry.component, entry.component_id)
    if not entry.rule:
        return ident
    return f"{ident} [rule:{entry.rule}]"


def render_budget(budget: BudgetStatus) -> str:
    """One evidence line naming the budget scope and what it has left.

    Counts and the scope name only: why the attempts failed and what they
    touched are not budget facts, so they stay out of anything a contract
    prints (issue #744).
    """
    label = budget.scope if budget.scope is not None else "global"
    line = f"recovery budget: scope {label}: {budget.attempts} of {budget.max_attempts} attempts used, {budget.remaining} remaining"
    if budget.escalated:
        return f"{line}; human required (escalated)"
    if budget.exhausted:
        return f"{line}; exhausted, human required"
    return line


def _liveness_digest_value(liveness: Any) -> Any:
    """``liveness`` with its one wall-clock reading stripped.

    ``last_append_age`` is seconds since the last append at assessment time, so
    it differs between two assessments of an otherwise identical run. Sealing
    it would give one run two hashes for one state. The verdict fields
    (``breached``, ``threshold_seconds``, ``phase``, ``breaches``) stay
    covered. A non-dict ``liveness`` is returned unchanged, so a legacy
    payload carrying a bare value still digests.

    Published in ``docs/contract_compatibility.md`` and reproduced
    independently by ``continuum.recovery.conformance``, so both seams strip
    exactly this key.
    """
    if isinstance(liveness, dict):
        return {k: v for k, v in liveness.items() if k != "last_append_age"}
    return liveness


def canonical_digest_input(contract: RecoveryContract, version: int) -> str:
    """The canonical bytes the integrity hash covers, for one version.

    This is the published digest input an external verifier reproduces: canonical
    JSON (sorted keys, no insignificant whitespace, ASCII) over exactly the
    version's covered fields. It never depends on model field order or on the
    set of fields a later build happens to add.

    The digest is ``sha256`` over these bytes as UTF-8. Hashing the *string*
    rather than re-parsing it is deliberate: an independent verifier must
    reproduce the digest from the published bytes alone, and re-canonicalizing
    an already-canonical string would double-encode it.
    """
    spec = _spec_for_version(version)
    dumped = contract.model_dump(mode="json")
    payload: dict[str, Any] = {
        name: value for name, value in dumped.items() if name in spec.covered
    }
    if "liveness" in payload:
        payload["liveness"] = _liveness_digest_value(payload["liveness"])
    return to_json(payload)


def contract_digest(contract: RecoveryContract, version: int) -> str:
    """The integrity digest of ``contract`` under one version's published rules.

    ``sha256`` over the canonical digest input bytes. This is the single place
    the digest is computed, so sealing and verifying cannot drift apart.
    """
    return hash_content(canonical_digest_input(contract, version).encode("utf-8"))


@dataclass(frozen=True)
class ContractVerification:
    """The outcome of verifying a contract, with the reason a verifier needs.

    ``verify_contract`` keeps its boolean contract; this is the surface a
    diagnostic caller (CLI, dashboard, conformance suite) wants, because
    "does not verify" alone cannot tell a sealed-before-evidence legacy
    contract from a tampered one.
    """

    verified: bool
    #: The version whose digest rules were applied, when known.
    version: int | None = None
    #: The versions actually tried, in order, for an audit trail.
    tried_versions: tuple[int, ...] = field(default_factory=tuple)
    #: Human-readable, actionable reason for the outcome.
    reason: str = ""


def _verify_against_version(contract: RecoveryContract, version: int) -> str | None:
    """The digest of ``contract`` under ``version``'s rules, or None.

    Returns None rather than raising when the contract cannot be hashed under
    these rules: the caller treats that as "this version does not apply", which
    is a normal compatibility outcome, not an error.
    """
    digest = contract_digest(contract, version)
    return digest if contract.integrity_hash == digest else None


def verify_contract_detailed(contract: RecoveryContract) -> ContractVerification:
    """Verify a contract and report which version's rules accepted it.

    Compatibility policy, applied in order:

    * An unknown ``contract_version`` fails closed. A verifier that does not
      know a version cannot know what its hash covers, so it must not guess;
      it reports the unsupported version and the ones it does know.
    * Otherwise the contract's own version is tried first, then the older
      versions whose digest rules still accept it. That fallback is the
      documented path for a legacy contract that predates a covered field:
      its stored hash was computed without it, so the current-version digest
      cannot match, but the legacy one does.
    * A contract with no integrity hash never verifies, for any version.
    """
    if contract.integrity_hash is None:
        return ContractVerification(
            verified=False,
            version=contract.contract_version,
            reason="no integrity hash: the contract was never sealed",
        )

    declared = contract.contract_version
    if declared not in SUPPORTED_CONTRACT_VERSIONS:
        return ContractVerification(
            verified=False,
            version=declared,
            reason=(
                f"unsupported contract version {declared}: this build verifies "
                f"{sorted(SUPPORTED_CONTRACT_VERSIONS)}, and will not guess what "
                "a newer version's hash covers"
            ),
        )

    # The declared version first: it is what the producer says it sealed under.
    # Then older versions in descending order, which is the only direction a
    # compatibility path can run -- a newer version's digest covers fields the
    # stored hash cannot, so it can never match a contract sealed beneath it.
    order = [declared, *(v for v in sorted(SUPPORTED_CONTRACT_VERSIONS) if v < declared)]
    for version in order:
        if _verify_against_version(contract, version) is not None:
            return ContractVerification(
                verified=True,
                version=version,
                tried_versions=tuple(order),
                reason=(
                    "verified against the contract's declared version"
                    if version == declared
                    else f"verified against legacy version {version} (declared {declared})"
                ),
            )
    return ContractVerification(
        verified=False,
        version=declared,
        tried_versions=tuple(order),
        reason=(
            f"integrity hash does not match any supported digest (tried versions "
            f"{order}); the contract's terms changed after sealing, or it was "
            "sealed by a build whose field coverage this one does not recognize"
        ),
    )


def seal_contract(contract: RecoveryContract) -> RecoveryContract:
    """Attach an integrity hash covering the contract's published terms."""
    return contract.model_copy(
        update={
            "integrity_hash": contract_digest(contract, CURRENT_CONTRACT_VERSION),
            "contract_version": CURRENT_CONTRACT_VERSION,
        }
    )


def verify_contract(contract: RecoveryContract) -> bool:
    """Whether a contract still matches the terms it was sealed with.

    Boolean wrapper over ``verify_contract_detailed`` for callers that only
    need the verdict. Use the detailed form for diagnostics.
    """
    return verify_contract_detailed(contract).verified


def build_contract(
    *,
    run_id: str,
    checkpoint_version: int,
    safety: RecoverySafety,
    validation: ValidationOutcome,
    plan: RepairPlan,
    reason: str | None = None,
    evidence: list[str] | None = None,
    uncertain_actions: Iterable[Action] = (),
    scope: Iterable[str] | None = None,
    budget: BudgetStatus | None = None,
    budget_notes: Iterable[str] = (),
    post_checkpoint_observations: list[dict[str, Any]] | None = None,
    liveness: dict[str, object] | None = None,
    triggering_risks: list[str] | None = None,
    admissibility: Any | None = None,
) -> RecoveryContract:
    """Assemble a sealed, deterministic contract.

    ``verified`` and ``invalidated`` are sorted so two runs over equivalent
    state produce identical contracts regardless of dictionary iteration order.

    ``reason`` and ``evidence`` are threaded from information the engine,
    validator, and action ledger already produced; they are never invented.
    ``reason`` defaults to the validation report's reason when the caller
    supplies none, and ``evidence`` includes the validator's per-component
    details along with any uncertain actions and non-unchanged environment
    deltas, so a contract is always self-explaining.

    When ``scope`` names specific dependency resources, the contract records that
    the recovery was localized to them, so an auditor can see at a glance that
    clean parts of the state were intentionally preserved. ``budget`` carries
    that scoping to the attempt allowance (issue #744): it records which
    dependency's budget the recovery charges and how much of it remains.
    """
    verified: list[str] = []
    invalidated: list[str] = []

    # A degraded fold (issue #383) changes what "verified" can claim: those
    # components were checked against the last-good prefix only, so an
    # unqualified list would assert an assurance the run cannot support, and a
    # machine keying on verified/invalidated would read the contract as clean
    # over a log that stops folding. Qualify every entry and record the break.
    state = validation.state
    projection_broken = (
        state.status is StateStatus.INVALID and state.unprojectable_at_sequence is not None
    )
    for entry in validation.report.statuses:
        name = _namespaced(entry)
        if entry.status is StateStatus.VALID:
            if projection_broken:
                name = f"{name} (through sequence {state.source_sequence})"
            verified.append(name)
        else:
            invalidated.append(f"{name} ({entry.status.value})")
    if admissibility is not None and not admissibility.admissible:
        for d in admissibility.details:
            invalidated.append(
                f"action:{d['action_id']} at position {d['chain_position']} ({d['reason']})"
            )
    if projection_broken:
        invalidated.append(
            f"projection (invalid: log stops folding at sequence {state.unprojectable_at_sequence})"
        )

    # A repair step is only "the next allowed action" under a mode that
    # permits repair. A risk-driven ROLLBACK or ABORT can coexist with a
    # non-empty plan, and advertising the plan's first step there would hand
    # any caller gating on permits() a green light on a run the engine has
    # declared must not proceed (issue #1058). Under REQUIRES_HUMAN, only a step
    # requiring human intervention may be named (issue #1388); automatic
    # machine steps are withheld. required_actions still lists the work for an
    # auditor; nothing is permitted until the mode changes or a human intervenes.
    if safety in (RecoverySafety.BLOCKED, RecoverySafety.UNSAFE):
        next_action = None
    elif safety is RecoverySafety.REQUIRES_HUMAN:
        next_action = plan.first.action_name if (plan.first and plan.first.requires_human) else None
    else:
        next_action = plan.first.action_name if plan.first else None

    if reason is None:
        reason = validation.report.reason
    evidence = _validation_evidence(validation.report) if evidence is None else list(evidence)
    if admissibility is not None and not admissibility.admissible:
        for d in admissibility.details:
            evidence.append(
                f"blocking commitment: action {d['action_id']} at position {d['chain_position']} type {d['action_type']} consumed {d['consumed_inputs']} reason {d['reason']}"
            )
        evidence = sorted(set(evidence))
    if projection_broken:
        # The validation details describe the prefix and cannot name the break;
        # without this the contract's evidence would read as a complete audit.
        evidence = [
            *evidence,
            f"projection stopped at sequence {state.unprojectable_at_sequence} "
            f"({state.unprojectable_event_type}): {state.unprojectable_reason}",
        ]
    scope_set: frozenset[str] | None = frozenset(scope) if scope is not None else None
    uncertain_lines = _uncertain_action_evidence(uncertain_actions)
    if uncertain_lines:
        evidence = [*evidence, *uncertain_lines]
    env_diff_lines = _environment_diff_evidence(validation.environment_diff, scope=scope_set)
    if env_diff_lines:
        evidence = [*evidence, *env_diff_lines]
    if scope_set is not None:
        named = sorted(scope_set)
        if named:
            evidence = [
                *evidence,
                f"localized recovery scoped to: {', '.join(named)}",
            ]
    # The budget line follows the localization line deliberately: the scope
    # says what the repair was confined to, the budget says what that confinement
    # cost. A scope that fell back to the run-wide bucket is reported as such,
    # because a reader who saw a named scope here and none above would assume
    # the localization applied when it did not (issue #744).
    if budget is not None:
        evidence = [*evidence, render_budget(budget)]
    for note in budget_notes:
        if note and note not in evidence:
            evidence = [*evidence, note]

    contract = RecoveryContract(
        run_id=run_id,
        checkpoint_version=checkpoint_version,
        contract_version=CURRENT_CONTRACT_VERSION,
        recovery_status=safety,
        verified=sorted(verified),
        invalidated=sorted(invalidated),
        required_actions=[step.action_name for step in plan.steps],
        next_allowed_action=next_action,
        evidence=evidence,
        reason=reason,
        post_checkpoint_observations=post_checkpoint_observations or [],
        liveness=liveness,
        triggering_risks=triggering_risks or [],
        created_at=utcnow(),
    )
    return seal_contract(contract)


def _validation_evidence(report: StateValidationResult) -> list[str]:
    """Existing validation evidence, as human-readable strings.

    These are exactly the per-component details the validator already produced;
    nothing here is fabricated. Sorted so the contract stays deterministic.
    """
    return sorted(f"{_namespaced(e)}: {e.detail}" for e in report.statuses if e.detail)


_MAX_EVIDENCE_VALUE_LEN = 128
_MAX_EVIDENCE_DETAIL_LEN = 200
_SECRET_SINGLE_WORDS: frozenset[str] = frozenset(
    {
        "apikey",
        "apikeys",
        "credential",
        "credentials",
        "passwd",
        "password",
        "passwords",
        "secret",
        "secrets",
        "token",
        "tokens",
    }
)
_SECRET_WORD_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("api", "key"),
        ("api", "keys"),
        ("auth", "key"),
        ("auth", "keys"),
        ("private", "key"),
        ("private", "keys"),
    }
)
_BIDI_CONTROLS: frozenset[int] = frozenset(
    {
        0x061C,
        0x200E,
        0x200F,
        0x202A,
        0x202B,
        0x202C,
        0x202D,
        0x202E,
        0x2066,
        0x2067,
        0x2068,
        0x2069,
    }
)
_EDGE_WRAP_CHARS = "\"'()[]{}<>,;"
_SECRET_PREFIXES = (
    ("sk_live_", 14),
    ("sk_test_", 14),
    ("pk_live_", 14),
    ("pk_test_", 14),
    ("sk-", 13),
    ("ghp_", 14),
    ("gho_", 14),
    ("ghu_", 14),
    ("ghs_", 14),
    ("ghr_", 14),
    ("github_pat_", 21),
)


def _name_words(name: str) -> list[str]:
    """Split an identifier into lowercase ASCII alphanumeric words in O(n) time."""
    words: list[str] = []
    current: list[str] = []
    for ch in name.lower():
        if ch.isascii() and ch.isalnum():
            current.append(ch)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def _is_secret_name(name: str) -> bool:
    """Whether a resource or key name refers to a credential (singular or plural)."""
    words = _name_words(name)
    if any(word in _SECRET_SINGLE_WORDS for word in words):
        return True
    return any((words[i], words[i + 1]) in _SECRET_WORD_PAIRS for i in range(len(words) - 1))


def _is_base64url_or_dot(text: str) -> bool:
    return all(ch.isascii() and (ch.isalnum() or ch in "_-.") for ch in text)


def _is_secret_token(raw: str) -> bool:
    """Whether a single non-whitespace token matches a recognizable credential format."""
    if not raw:
        return False
    lower = raw.lower()
    for prefix, min_len in _SECRET_PREFIXES:
        if lower.startswith(prefix) and len(raw) >= min_len:
            return True
    if raw.startswith("AKIA") and len(raw) == 20 and raw.isascii() and raw.isalnum():
        return True
    return raw.startswith("eyJ") and len(raw) >= 9 and _is_base64url_or_dot(raw)


def _scrub_url_userinfo(token: str) -> str:
    """Redact the password portion of scheme://user:pass@host without regex backtracking."""
    scheme_idx = token.find("://")
    if scheme_idx < 0:
        return token
    auth_start = scheme_idx + 3
    slash_idx = token.find("/", auth_start)
    authority_end = slash_idx if slash_idx >= 0 else len(token)
    at_idx = token.rfind("@", auth_start, authority_end)
    if at_idx < 0:
        return token
    colon_idx = token.find(":", auth_start, at_idx)
    if colon_idx < 0 or colon_idx == auth_start:
        return token
    return f"{token[: colon_idx + 1]}[redacted]{token[at_idx:]}"


def _split_edge_punctuation(token: str) -> tuple[str, str, str]:
    start = 0
    end = len(token)
    while start < end and token[start] in _EDGE_WRAP_CHARS:
        start += 1
    while end > start and token[end - 1] in _EDGE_WRAP_CHARS:
        end -= 1
    return token[:start], token[start:end], token[end:]


def _scrub_single_token(token: str) -> tuple[str, bool]:
    """Scrub one non-whitespace token and report whether the next token must be redacted."""
    prefix, core, suffix = _split_edge_punctuation(token)
    if not core:
        return token, False

    lower_core = core.lower()
    if lower_core in ("bearer", "basic"):
        return token, True

    if (core.endswith(":") or core.endswith("=")) and _is_secret_name(core[:-1]):
        return token, True

    if "://" in core and "@" in core:
        return f"{prefix}{_scrub_url_userinfo(core)}{suffix}", False

    for sep in ("=", ":"):
        sep_idx = core.find(sep)
        if sep_idx > 0 and _is_secret_name(core[:sep_idx]):
            return f"{prefix}{core[: sep_idx + 1]}[redacted]{suffix}", False

    if _is_secret_token(core):
        return f"{prefix}[redacted]{suffix}", False

    return token, False


def _scrub_inline_secrets(text: str) -> str:
    """Replace recognizable inline credentials in strict O(n) time without regex."""
    out: list[str] = []
    redact_next = False
    n = len(text)
    i = 0
    while i < n:
        if text[i].isspace():
            start = i
            while i < n and text[i].isspace():
                i += 1
            out.append(text[start:i])
            continue

        start = i
        while i < n and not text[i].isspace():
            i += 1
        token = text[start:i]
        if redact_next:
            prefix, _, suffix = _split_edge_punctuation(token)
            out.append(f"{prefix}[redacted]{suffix}")
            redact_next = False
            continue

        scrubbed, redact_next = _scrub_single_token(token)
        out.append(scrubbed)
    return "".join(out)


def _escape_control_chars(text: str) -> str:
    """Escape line breaks, C0/C1 controls, bidi controls, and lone surrogates."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\x{code:02x}")
        elif (
            0x80 <= code <= 0x9F
            or code in (0x2028, 0x2029)
            or code in _BIDI_CONTROLS
            or 0xD800 <= code <= 0xDFFF
        ):
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _sanitize_evidence_token(value: str, *, max_len: int = _MAX_EVIDENCE_VALUE_LEN) -> str:
    """Redact recognizable credentials, keep text single-line, and bound length."""
    cleaned = _escape_control_chars(_scrub_inline_secrets(value))
    if len(cleaned) > max_len:
        return f"{cleaned[:max_len]}..."
    return cleaned


def _format_env_value(resource: str, value: str) -> str:
    """Format an environment version or checksum safely for sealed evidence.

    Resource names or values matching credential patterns are replaced with a
    fixed redaction marker so neither raw secrets nor offline-guessable
    digests enter sealed contract terms.
    """
    _, core, _ = _split_edge_punctuation(value.strip())
    if _is_secret_name(resource) or _is_secret_token(core):
        return "[redacted]"
    return _sanitize_evidence_token(value, max_len=_MAX_EVIDENCE_VALUE_LEN)


def _format_env_detail(resource: str, detail: str) -> str:
    """Sanitize and bound an environment delta detail string."""
    if _is_secret_name(resource):
        return "[redacted]"
    return _sanitize_evidence_token(detail, max_len=_MAX_EVIDENCE_DETAIL_LEN)


def _format_uncertain_action(action: Action) -> str:
    """Format one uncertain action for contract evidence without raw payloads.

    Raw ``arguments`` and ``result`` payloads are deliberately excluded so
    secrets and large objects never enter sealed contract terms (issue #2678).
    """
    parts = [
        f"uncertain action: {_sanitize_evidence_token(action.action_id)}",
        f"type={_sanitize_evidence_token(action.action_type)}",
        f"status={action.status.value}",
    ]
    if action.dep_scope:
        parts.append(f"dep_scope={_sanitize_evidence_token(action.dep_scope)}")
    if action.external_id:
        parts.append(f"external_id={_sanitize_evidence_token(action.external_id)}")
    return " ".join(parts)


def _uncertain_action_evidence(uncertain_actions: Iterable[Action]) -> list[str]:
    """Deterministic evidence lines for uncertain side effects (issue #2678)."""
    ordered = sorted(
        uncertain_actions,
        key=lambda a: (
            a.action_id,
            a.action_type,
            a.status.value,
            a.dep_scope or "",
            a.external_id or "",
        ),
    )
    return [_format_uncertain_action(action) for action in ordered]


def _format_environment_delta(delta: ResourceDelta) -> str:
    """Format one non-unchanged environment delta for contract evidence."""
    resource = _sanitize_evidence_token(delta.resource)
    kind = delta.change.value
    before = _format_env_value(delta.resource, delta.before) if delta.before is not None else None
    after = _format_env_value(delta.resource, delta.after) if delta.after is not None else None
    if delta.change is ResourceChange.CHANGED:
        if before is not None and after is not None:
            return f"environment diff: {resource} {kind} ({before} -> {after})"
        if before is not None:
            return f"environment diff: {resource} {kind} (was {before})"
        if after is not None:
            return f"environment diff: {resource} {kind} (now {after})"
        return f"environment diff: {resource} {kind}"
    if delta.change is ResourceChange.REMOVED:
        if before is not None:
            return f"environment diff: {resource} {kind} (was {before})"
        return f"environment diff: {resource} {kind}"
    if delta.change is ResourceChange.ADDED:
        if after is not None:
            return f"environment diff: {resource} {kind} ({after})"
        return f"environment diff: {resource} {kind}"

    # ResourceChange.UNKNOWN
    details: list[str] = []
    if before is not None and after is not None:
        details.append(f"{before} -> {after}")
    elif before is not None:
        details.append(f"was {before}")
    elif after is not None:
        details.append(f"now {after}")
    if delta.detail:
        details.append(_format_env_detail(delta.resource, delta.detail))
    if details:
        return f"environment diff: {resource} {kind} ({'; '.join(details)})"
    return f"environment diff: {resource} {kind}"


def _environment_diff_evidence(
    environment_diff: EnvironmentDiff,
    *,
    scope: frozenset[str] | None = None,
) -> list[str]:
    """Deterministic evidence lines for non-unchanged environment deltas (issue #2678).

    When ``scope`` is provided, only deltas for resources inside that scope are
    included so localized recovery contracts do not cite out-of-scope drift.
    """
    interesting = [
        delta
        for delta in environment_diff.deltas
        if delta.change is not ResourceChange.UNCHANGED
        and (scope is None or delta.resource in scope)
    ]
    ordered = sorted(
        interesting,
        key=lambda d: (d.resource, d.change.value, d.before or "", d.after or "", d.detail),
    )
    return [_format_environment_delta(delta) for delta in ordered]


def render_contract(contract: RecoveryContract) -> str:
    """Human-readable rendering of a contract."""
    lines = [
        f"run_id:            {contract.run_id}",
        f"checkpoint:        v{contract.checkpoint_version}",
        f"recovery_status:   {contract.recovery_status.value}",
    ]
    if contract.verified:
        lines.append(f"verified:          {', '.join(contract.verified)}")
    if contract.invalidated:
        lines.append(f"invalidated:       {', '.join(contract.invalidated)}")
    if contract.required_actions:
        lines.append("required_actions:")
        lines += [f"  - {a}" for a in contract.required_actions]
    # "continue" is only honest when resuming is actually permitted. A
    # requires_human contract with no next step must not render permission
    # into prose the gate never issued (issue #385 review).
    fallback = (
        "continue"
        if contract.recovery_status is RecoverySafety.SAFE_TO_RESUME
        else "none (settle required_actions first)"
    )
    lines.append(f"next_allowed:      {contract.next_allowed_action or fallback}")
    # The RISK_OBSERVED ids that drove the verdict, so an operator reading the
    # contract can see which observation produced it instead of only its
    # consequence (issue #1424). Empty when the verdict came from drift alone.
    if contract.triggering_risks:
        lines.append("triggering_risks:")
        lines += [f"  - {risk_id}" for risk_id in contract.triggering_risks]
    if contract.reason:
        lines.append(f"reason:            {contract.reason}")
    if contract.evidence:
        lines.append("evidence:")
        lines += [f"  - {e}" for e in contract.evidence]
    if contract.post_checkpoint_observations:
        lines.append("files changed since last checkpoint:")
        for entry in contract.post_checkpoint_observations:
            if entry.get("truncated"):
                lines.append(f"  ... {entry['omitted']} earlier observation(s) omitted")
            else:
                lines.append(
                    f"  [{entry['status']}] {entry['path']} ({entry['tool']}, seq {entry['sequence']})"
                )
    return "\n".join(lines)
