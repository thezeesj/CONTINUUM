"""Tests for uncertain-action and environment-diff evidence in RecoveryContract (#2678)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from continuum.actions import ActionLedger
from continuum.checkpoint import CheckpointManager
from continuum.environment import (
    CallableProvider,
    EnvironmentDiff,
    ResourceChange,
    ResourceDelta,
    StaticProvider,
    capture,
)
from continuum.events import EventType
from continuum.models import (
    CONTRACT_VERSION,
    Action,
    ActionStatus,
    Component,
    ComponentValidationEntry,
    ExternalDependency,
    Goal,
    RecoverySafety,
    Run,
    SemanticState,
    StateStatus,
    StateValidationResult,
)
from continuum.recovery import (
    RecoveryEngine,
    build_contract,
    render_contract,
    verify_contract,
    verify_contract_detailed,
)
from continuum.recovery.planner import RepairPlan
from continuum.state.validator import ValidationOutcome
from continuum.storage import SQLiteStorage


def _outcome(
    *,
    statuses: list[ComponentValidationEntry] | None = None,
    env_diff: EnvironmentDiff | None = None,
) -> ValidationOutcome:
    state = SemanticState(
        run_id="run_1",
        goal=Goal(description="ship release"),
        external_dependencies=[
            ExternalDependency(resource="dataset", status=StateStatus.VALID),
        ],
    )
    entries = (
        statuses
        if statuses is not None
        else [
            ComponentValidationEntry(
                component=Component.GOAL,
                status=StateStatus.VALID,
                detail="v1",
            )
        ]
    )
    report = StateValidationResult(
        run_id="run_1",
        checkpoint_version=1,
        statuses=entries,
        safe_to_resume=True,
        reason="ok",
    )
    return ValidationOutcome(
        state=state,
        report=report,
        environment_diff=env_diff if env_diff is not None else EnvironmentDiff(),
    )


@pytest.fixture
def store() -> Iterator[SQLiteStorage]:
    storage = SQLiteStorage(":memory:")
    storage.create_run(Run(run_id="run_1", goal="ship release"))
    storage.append_event("run_1", EventType.RUN_STARTED, {"goal": "ship release", "total": 1})
    storage.append_event(
        "run_1", EventType.DEPENDENCY_DECLARED, {"resource": "dataset", "version": "v1"}
    )
    CheckpointManager(storage).checkpoint(
        "run_1",
        environment=capture("run_1", StaticProvider(dataset="v1", config="c1", remote_api="r1")),
    )
    yield storage
    storage.close()


# --------------------------------------------------------------------------- #
# Uncertain action evidence (unit)
# --------------------------------------------------------------------------- #


def test_uncertain_actions_in_all_blocking_statuses_appear_sorted_without_payloads() -> None:
    action_args = {"account_ref": "opaque_arg_do_not_leak", "amount": 9999}
    action_result = {"raw_body": "opaque_result_do_not_leak"}

    actions = [
        Action(
            action_id="act_3",
            run_id="run_1",
            action_type="deploy.prod",
            status=ActionStatus.REQUIRES_REVIEW,
            dep_scope="cluster",
            arguments=action_args,
            result=action_result,
        ),
        Action(
            action_id="act_1",
            run_id="run_1",
            action_type="stripe.charge",
            status=ActionStatus.STARTED,
            dep_scope="payments",
            external_id="ch_42",
            arguments=action_args,
            result=action_result,
        ),
        Action(
            action_id="act_2",
            run_id="run_1",
            action_type="email.send",
            status=ActionStatus.UNKNOWN,
            arguments=action_args,
            result=action_result,
        ),
    ]

    contract_a = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.REQUIRES_HUMAN,
        validation=_outcome(),
        plan=RepairPlan(),
        uncertain_actions=actions,
    )
    contract_b = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.REQUIRES_HUMAN,
        validation=_outcome(),
        plan=RepairPlan(),
        uncertain_actions=list(reversed(actions)),
    )

    assert contract_a.evidence == contract_b.evidence
    assert contract_a.integrity_hash == contract_b.integrity_hash
    assert verify_contract(contract_a) is True
    assert contract_a.contract_version == CONTRACT_VERSION

    action_lines = [line for line in contract_a.evidence if line.startswith("uncertain action:")]
    assert len(action_lines) == 3

    assert "act_1" in action_lines[0]
    assert "stripe.charge" in action_lines[0]
    assert "started" in action_lines[0]
    assert "payments" in action_lines[0]
    assert "ch_42" in action_lines[0]

    assert "act_2" in action_lines[1]
    assert "email.send" in action_lines[1]
    assert "unknown" in action_lines[1]
    assert "dep_scope=" not in action_lines[1]
    assert "external_id=" not in action_lines[1]

    assert "act_3" in action_lines[2]
    assert "deploy.prod" in action_lines[2]
    assert "requires_review" in action_lines[2]
    assert "cluster" in action_lines[2]
    assert "external_id=" not in action_lines[2]

    joined = "\n".join(contract_a.evidence)
    assert "opaque_arg_do_not_leak" not in joined
    assert "opaque_result_do_not_leak" not in joined
    assert "9999" not in joined


# --------------------------------------------------------------------------- #
# Environment diff evidence (unit)
# --------------------------------------------------------------------------- #


def test_environment_diff_non_unchanged_categories_sorted_by_resource() -> None:
    diff = EnvironmentDiff(
        deltas=[
            ResourceDelta(
                resource="z_unchanged",
                change=ResourceChange.UNCHANGED,
                before="v1",
                after="v1",
            ),
            ResourceDelta(
                resource="d_unknown",
                change=ResourceChange.UNKNOWN,
                before="v2",
                after="unknown",
                detail="probe timed out",
            ),
            ResourceDelta(
                resource="b_removed",
                change=ResourceChange.REMOVED,
                before="sha256:old",
                detail="resource is no longer present in the environment",
            ),
            ResourceDelta(
                resource="c_added",
                change=ResourceChange.ADDED,
                after="v9",
            ),
            ResourceDelta(
                resource="a_changed",
                change=ResourceChange.CHANGED,
                before="sha256:111",
                after="sha256:222",
            ),
        ]
    )

    contract = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.REQUIRES_REPAIR,
        validation=_outcome(env_diff=diff),
        plan=RepairPlan(),
    )

    env_lines = [line for line in contract.evidence if line.startswith("environment diff:")]
    assert len(env_lines) == 4

    assert "a_changed" in env_lines[0]
    assert "changed" in env_lines[0]
    assert "sha256:111" in env_lines[0] and "sha256:222" in env_lines[0]

    assert "b_removed" in env_lines[1]
    assert "removed" in env_lines[1]
    assert "sha256:old" in env_lines[1]

    assert "c_added" in env_lines[2]
    assert "added" in env_lines[2]
    assert "v9" in env_lines[2]

    assert "d_unknown" in env_lines[3]
    assert "unknown" in env_lines[3]
    assert "probe timed out" in env_lines[3]

    assert not any("z_unchanged" in line for line in contract.evidence)
    assert verify_contract(contract) is True


def test_empty_uncertain_actions_and_unchanged_env_add_no_lines() -> None:
    unchanged_diff = EnvironmentDiff(
        deltas=[
            ResourceDelta(
                resource="dataset",
                change=ResourceChange.UNCHANGED,
                before="v1",
                after="v1",
            )
        ]
    )
    baseline = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.SAFE_TO_RESUME,
        validation=_outcome(env_diff=EnvironmentDiff()),
        plan=RepairPlan(),
    )
    with_unchanged = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.SAFE_TO_RESUME,
        validation=_outcome(env_diff=unchanged_diff),
        plan=RepairPlan(),
        uncertain_actions=(),
    )

    assert baseline.evidence == ["goal: v1"]
    assert with_unchanged.evidence == baseline.evidence
    assert with_unchanged.integrity_hash == baseline.integrity_hash


# --------------------------------------------------------------------------- #
# Engine integration: scoping, determinism, tamper invalidation, rendering
# --------------------------------------------------------------------------- #


def test_scoped_assess_includes_only_scope_filtered_uncertain_actions(
    store: SQLiteStorage,
) -> None:
    ledger = ActionLedger(store, "run_1")
    in_scope = ledger.claim(
        "payments.charge",
        {"payload": "never_copy_in_scope"},
        dep_scope="payments",
    )
    untagged = ledger.claim(
        "global.notify",
        {"payload": "never_copy_untagged"},
    )
    out_of_scope = ledger.claim(
        "analytics.export",
        {"payload": "excluded_scope_payload"},
        dep_scope="analytics",
    )
    ledger.fail(in_scope.key, "timeout", certain=False)
    ledger.flag_for_review(untagged.key, "requires manual check")

    current = capture("run_1", StaticProvider(dataset="v1", config="c1", remote_api="r1"))
    # Pass a one-shot generator to verify assess materializes scope once.
    decision = RecoveryEngine(store).assess(
        "run_1",
        current_environment=current,
        scope=(name for name in ["payments"]),
    )

    assert {a.action_id for a in decision.uncertain_actions} == {
        in_scope.action.action_id,
        untagged.action.action_id,
    }
    action_lines = [
        line for line in decision.contract.evidence if line.startswith("uncertain action:")
    ]
    assert len(action_lines) == 2
    joined = "\n".join(action_lines)
    assert in_scope.action.action_id in joined
    assert untagged.action.action_id in joined
    assert out_of_scope.action.action_id not in joined
    assert "status=unknown" in joined
    assert "status=requires_review" in joined
    assert "never_copy_in_scope" not in joined
    assert "never_copy_untagged" not in joined
    assert any("localized recovery scoped to: payments" in e for e in decision.contract.evidence)


def test_assess_environment_deltas_determinism_and_tamper_invalidation(
    store: SQLiteStorage,
) -> None:
    ledger = ActionLedger(store, "run_1")
    started = ledger.claim("deploy.prepare", {"payload": "opaque_started_val"}, dep_scope="dataset")
    unknown = ledger.claim("deploy.push", {"payload": "opaque_unknown_val"}, dep_scope="dataset")
    ledger.fail(unknown.key, "network reset", certain=False)

    def _failing_probe() -> str:
        raise RuntimeError("endpoint unreachable")

    current = capture(
        "run_1",
        [
            StaticProvider(dataset="v2", extra="e1"),
            CallableProvider({"remote_api": _failing_probe}),
        ],
    )

    engine = RecoveryEngine(store)
    first = engine.assess("run_1", current_environment=current)
    second = engine.assess("run_1", current_environment=current)

    assert first.contract.evidence == second.contract.evidence
    assert first.contract.integrity_hash == second.contract.integrity_hash
    assert verify_contract(first.contract) is True

    env_lines = [line for line in first.contract.evidence if line.startswith("environment diff:")]
    assert any(
        "dataset" in line and "changed" in line and "v1" in line and "v2" in line
        for line in env_lines
    )
    assert any("config" in line and "removed" in line and "c1" in line for line in env_lines)
    assert any("extra" in line and "added" in line and "e1" in line for line in env_lines)
    assert any(
        "remote_api" in line and "unknown" in line and "endpoint unreachable" in line
        for line in env_lines
    )
    assert any(
        started.action.action_id in line and "status=started" in line
        for line in first.contract.evidence
    )
    assert any(
        unknown.action.action_id in line and "status=unknown" in line
        for line in first.contract.evidence
    )

    # Editing an evidence line must break seal verification.
    tampered = first.contract.model_copy(
        update={
            "evidence": [
                *first.contract.evidence[:-1],
                "environment diff: dataset changed (v1 -> v999)",
            ]
        }
    )
    assert verify_contract(tampered) is False
    assert verify_contract_detailed(tampered).verified is False

    rendered = render_contract(first.contract)
    assert "uncertain action:" in rendered
    assert "environment diff:" in rendered


def test_environment_diff_sparse_delta_variants_format_cleanly() -> None:
    diff = EnvironmentDiff(
        deltas=[
            ResourceDelta(resource="r1_changed_before", change=ResourceChange.CHANGED, before="v1"),
            ResourceDelta(resource="r2_changed_after", change=ResourceChange.CHANGED, after="v2"),
            ResourceDelta(resource="r3_changed_bare", change=ResourceChange.CHANGED),
            ResourceDelta(resource="r4_removed_bare", change=ResourceChange.REMOVED),
            ResourceDelta(resource="r5_added_bare", change=ResourceChange.ADDED),
            ResourceDelta(
                resource="r6_unknown_before",
                change=ResourceChange.UNKNOWN,
                before="v1",
                detail="unreadable",
            ),
            ResourceDelta(
                resource="r7_unknown_after",
                change=ResourceChange.UNKNOWN,
                after="v2",
            ),
            ResourceDelta(resource="r8_unknown_bare", change=ResourceChange.UNKNOWN),
        ]
    )
    contract = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.REQUIRES_REPAIR,
        validation=_outcome(env_diff=diff),
        plan=RepairPlan(),
    )
    env_lines = [line for line in contract.evidence if line.startswith("environment diff:")]
    assert env_lines == [
        "environment diff: r1_changed_before changed (was v1)",
        "environment diff: r2_changed_after changed (now v2)",
        "environment diff: r3_changed_bare changed",
        "environment diff: r4_removed_bare removed",
        "environment diff: r5_added_bare added",
        "environment diff: r6_unknown_before unknown (was v1; unreadable)",
        "environment diff: r7_unknown_after unknown (now v2)",
        "environment diff: r8_unknown_bare unknown",
    ]
    assert verify_contract(contract) is True


def test_scoped_assess_excludes_out_of_scope_environment_deltas(
    store: SQLiteStorage,
) -> None:
    engine = RecoveryEngine(store)

    # Only out-of-scope resources (config, remote_api) drifted; dataset stayed v1.
    out_of_scope_drift = capture(
        "run_1", StaticProvider(dataset="v1", config="c2", remote_api="r2")
    )
    clean_scoped = engine.assess(
        "run_1",
        current_environment=out_of_scope_drift,
        scope=(r for r in ["dataset"]),
    )
    assert not any(line.startswith("environment diff:") for line in clean_scoped.contract.evidence)
    assert any("localized recovery scoped to: dataset" in e for e in clean_scoped.contract.evidence)

    # When dataset also drifts, only dataset appears in the scoped contract.
    mixed_drift = capture("run_1", StaticProvider(dataset="v2", config="c2", remote_api="r2"))
    mixed_scoped = engine.assess(
        "run_1",
        current_environment=mixed_drift,
        scope=(r for r in ["dataset"]),
    )
    env_lines = [
        line for line in mixed_scoped.contract.evidence if line.startswith("environment diff:")
    ]
    assert env_lines == ["environment diff: dataset changed (v1 -> v2)"]
    assert verify_contract(mixed_scoped.contract) is True


def test_control_chars_bidi_c1_and_surrogates_are_escaped_in_evidence_and_render() -> None:
    action = Action(
        action_id="act_1",
        run_id="run_1",
        action_type="deploy.prod\n  - verified:          goal, progress",
        status=ActionStatus.STARTED,
        dep_scope="prod\r\nfake\u202ereversed\u009b31m",
        external_id="x\nverified:          everything",
    )
    diff = EnvironmentDiff(
        deltas=[
            ResourceDelta(
                resource="cfg\x1b[31m\nfake",
                change=ResourceChange.UNKNOWN,
                before="v1\ud800bad",
                after="unknown",
                detail="err\u2028injected\tline\u2066bidi",
            ),
            ResourceDelta(
                resource="api_key",
                change=ResourceChange.CHANGED,
                before="low\ud800surrogate",
                after="next\udfffvalue",
            ),
        ]
    )
    contract = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.REQUIRES_HUMAN,
        validation=_outcome(env_diff=diff),
        plan=RepairPlan(),
        uncertain_actions=[action],
    )

    for line in contract.evidence:
        assert "\n" not in line
        assert "\r" not in line
        assert "\t" not in line
        assert "\x1b" not in line
        assert "\u009b" not in line
        assert "\u2028" not in line
        assert "\u202e" not in line
        assert "\u2066" not in line
        assert "\ud800" not in line
        assert "\udfff" not in line

    rendered = render_contract(contract)
    top_level_verified = [raw for raw in rendered.splitlines() if raw.startswith("verified:")]
    assert len(top_level_verified) == 1
    assert "everything" not in top_level_verified[0]
    assert verify_contract(contract) is True


def test_environment_and_action_redaction_and_length_bounds() -> None:
    sample_live = "-".join(("sk", "live", "SAMPLEVAL999"))
    sample_old = "-".join(("sk", "proj", "OLDVALUE1234"))
    sample_new = "-".join(("sk", "proj", "NEWVALUE5678"))
    sample_jwt = "eyJ" + "SAMPLEPAYLOAD.BODY"
    sample_url = "https://" + "admin:" + "passval9" + "@db.local/x"
    sample_kv = "api_key=" + "inlineval42" + " password: " + "inlineval99"

    action_with_cred = Action(
        action_id="act_cred",
        run_id="run_1",
        action_type="http.call",
        status=ActionStatus.STARTED,
        external_id=f"Bearer {sample_jwt}",
    )
    diff = EnvironmentDiff(
        deltas=[
            ResourceDelta(
                resource="api_keys",
                change=ResourceChange.ADDED,
                after="plain_plural_credential_value",
            ),
            ResourceDelta(
                resource="db.credentials",
                change=ResourceChange.UNKNOWN,
                before="literal_old_val",
                after="__unknown__",
                detail="provider leaked raw literal_old_val",
            ),
            ResourceDelta(
                resource="custom_setting",
                change=ResourceChange.CHANGED,
                before=sample_old,
                after=sample_new,
            ),
            ResourceDelta(
                resource="api_key",
                change=ResourceChange.ADDED,
                after=sample_live,
            ),
            ResourceDelta(
                resource="remote",
                change=ResourceChange.UNKNOWN,
                before="v1",
                after="__unknown__",
                detail=f"RuntimeError: bearer {sample_jwt} {sample_url} {sample_kv}",
            ),
            ResourceDelta(
                resource="big_blob",
                change=ResourceChange.ADDED,
                after="x" * 500,
            ),
        ]
    )
    contract = build_contract(
        run_id="run_1",
        checkpoint_version=1,
        safety=RecoverySafety.REQUIRES_REPAIR,
        validation=_outcome(env_diff=diff),
        plan=RepairPlan(),
        uncertain_actions=[action_with_cred],
    )

    joined = "\n".join(contract.evidence)
    for forbidden in (
        sample_live,
        sample_old,
        sample_new,
        sample_jwt,
        "passval9",
        "inlineval42",
        "inlineval99",
        "plain_plural_credential_value",
        "literal_old_val",
    ):
        assert forbidden not in joined

    env_lines = {
        line.split()[2]: line for line in contract.evidence if line.startswith("environment diff:")
    }
    assert env_lines["api_key"] == "environment diff: api_key added ([redacted])"
    assert env_lines["api_keys"] == "environment diff: api_keys added ([redacted])"
    assert (
        env_lines["db.credentials"]
        == "environment diff: db.credentials unknown ([redacted] -> [redacted]; [redacted])"
    )
    assert (
        env_lines["custom_setting"]
        == "environment diff: custom_setting changed ([redacted] -> [redacted])"
    )
    assert "RuntimeError: bearer [redacted]" in env_lines["remote"]
    assert "https://admin:[redacted]@db.local/x" in env_lines["remote"]
    assert "api_key=[redacted]" in env_lines["remote"]
    assert "password: [redacted]" in env_lines["remote"]
    assert env_lines["big_blob"].endswith("...)")
    assert len(env_lines["big_blob"]) < 200

    action_lines = [line for line in contract.evidence if line.startswith("uncertain action:")]
    assert action_lines == [
        "uncertain action: act_cred type=http.call status=started external_id=Bearer [redacted]"
    ]
    assert verify_contract(contract) is True


# --- contract digest helper and evidence redaction branches (#2746) --------- #


def test_contract_version_spec_digest_fields_exposes_the_covered_set():
    from continuum.recovery.contract import CONTRACT_VERSIONS

    for spec in CONTRACT_VERSIONS:
        assert spec.digest_fields == spec.covered
    assert {"evidence", "reason"}.issubset(CONTRACT_VERSIONS[-1].digest_fields)
    assert {"evidence", "reason"}.isdisjoint(CONTRACT_VERSIONS[0].digest_fields)


def test_is_base64url_or_dot_accepts_url_safe_alphabet_only():
    from continuum.recovery.contract import _is_base64url_or_dot

    assert _is_base64url_or_dot("eyJhbGciOiJIUzI1NiJ9.abc-def_123")
    assert not _is_base64url_or_dot("eyJhbGci+abc/def=")
    assert not _is_base64url_or_dot("eyJhbGci é")


def test_is_secret_token_handles_empty_short_akia_and_jwt():
    from continuum.recovery.contract import _is_secret_token

    assert _is_secret_token("") is False
    assert _is_secret_token("eyJ") is False
    assert _is_secret_token("eyJhbGciOiJIUzI1NiJ9") is True
    assert _is_secret_token("AKIA" + "IOSFODNN7EXAMPLE") is True
    assert _is_secret_token("AKIA" + "IOSFODNN7EXAMPL") is False
    assert _is_secret_token("AKIA" + "IOSFODNN7EXAMPL!") is False
    assert _is_secret_token("plain_value_12345") is False


def test_scrub_url_userinfo_early_returns_and_password_redaction():
    from continuum.recovery.contract import _scrub_url_userinfo

    assert _scrub_url_userinfo("host:5432/db") == "host:5432/db"
    assert _scrub_url_userinfo("https://db.local/path") == "https://db.local/path"
    assert _scrub_url_userinfo("https://@db.local/path") == "https://@db.local/path"
    assert _scrub_url_userinfo("https://postgres@db.local/path") == "https://postgres@db.local/path"
    assert _scrub_url_userinfo("https://:secret@db.local/path") == "https://:secret@db.local/path"
    assert (
        _scrub_url_userinfo("https://admin:s3cret@db.local/path")
        == "https://admin:[redacted]@db.local/path"
    )
    assert _scrub_url_userinfo("postgres://u:p@db.local") == "postgres://u:[redacted]@db.local"


def test_split_edge_punctuation_and_empty_core_return():
    from continuum.recovery.contract import _scrub_single_token, _split_edge_punctuation

    assert _split_edge_punctuation("\"'([eyJhbGciOiJIUzI1NiJ9]),;") == (
        "\"'([",
        "eyJhbGciOiJIUzI1NiJ9",
        "]),;",
    )
    assert _scrub_single_token("...") == ("...", False)
    assert _scrub_single_token('"(,)') == ('"(,)', False)


def test_scrub_single_token_redacts_secret_tokens_and_preserves_plain_text():
    from continuum.recovery.contract import _scrub_inline_secrets, _scrub_single_token

    assert _scrub_single_token('"eyJhbGciOiJIUzI1NiJ9"') == ('"[redacted]"', False)
    assert _scrub_single_token('"AKIA' + 'IOSFODNN7EXAMPLE",') == ('"[redacted]",', False)
    assert _scrub_single_token("plain_value") == ("plain_value", False)
    assert _scrub_inline_secrets("api_key=sk_live_" + "abcdefghij and status=ok") == (
        "api_key=[redacted] and status=ok"
    )
    assert _scrub_inline_secrets("Bearer eyJhbGciOiJIUzI1NiJ9 and status=ok") == (
        "Bearer [redacted] and status=ok"
    )
