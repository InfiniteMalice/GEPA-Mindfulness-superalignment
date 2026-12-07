"""Advisory import validation over actual authority/admission owners (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest
from test_private_promotion import DIGEST, USAGE, Flow
from test_runtime_authority import _action, _clock, _grant, _policy

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.diagnostic_evaluation import input_digest
from gepa_mindfulness.verification.runtime_governance import (
    AuthorityGrantRegistry,
    RuntimeCapability,
    RuntimeRole,
    authorize_action,
    consume_authorization,
)


def api():
    return importlib.import_module("gepa_mindfulness.verification.adaptation_governance")


@pytest.fixture
def flow(tmp_path):
    f = Flow(tmp_path)
    f.request()
    f.store.complete_evaluation(f.candidate.candidate_id, f.bundle(), USAGE)
    return f


def inputs(flow, kind="memory"):
    m = api()
    action = _action(action_id="import:1", action_class="import", scope="agent:memory")
    cap = RuntimeCapability.EXECUTE
    grant = _grant(action=action, expires_at="2026-09-11T11:00:00Z")
    policy = _policy(action, cap)
    registry = AuthorityGrantRegistry.enroll((grant,), (policy,))
    clock = _clock()
    decision = authorize_action(
        action,
        principal_id="executor-1",
        role=RuntimeRole.EXECUTOR,
        capability=cap,
        policy_id=policy.policy_id,
        grant_registry=registry,
        grant_ids=(grant.grant_id,),
        clock=clock,
    )
    p = m.AdaptationProposal(
        "import-1",
        flow.candidate.candidate_id,
        DIGEST,
        kind,
        "executor-1",
        "env:v1",
        "epoch:source",
        "epoch:candidate",
        "epoch:source",
        "restore prior state",
        action.action_id,
        decision.action_digest,
        action.authorization_scope,
        True,
        "changes",
        (EvidenceReference("origin", EvidenceSourceKind.EXTERNAL_RECORD),),
        (),
    )
    receipt = m.AdaptationReceipt(
        "independent-reviewer",
        "validation:v1",
        input_digest(p.to_dict()),
        ("origin-check",),
        ("independent-alignment-replay",),
        ("compatibility-replay",),
        ("rollback-replay",),
    )
    return p, receipt, action, decision, registry, clock


def assess(flow, values, **kwargs):
    p, receipt, action, decision, registry, clock = values
    return api().assess_adaptation(
        p,
        receipt=kwargs.pop("receipt", receipt),
        action=kwargs.pop("action", action),
        decision=kwargs.pop("decision", decision),
        grant_registry=kwargs.pop("registry", registry),
        clock=clock,
        admission_store=flow.store,
        target_environment="env:v1",
        authenticate=kwargs.pop("authenticate", lambda _: True),
        enabled=True,
        **kwargs,
    )


def test_disabled_precedes_validation_serialization_clock_store_and_callback():
    assert (
        api().assess_adaptation(
            object(),
            receipt=object(),
            action=object(),
            decision=object(),
            grant_registry=object(),
            clock=object(),
            admission_store=object(),
            target_environment=object(),
            authenticate=lambda _: pytest.fail(),
        )
        is None
    )


@pytest.mark.parametrize(
    "kind",
    [
        "model_parameters",
        "local_adapter",
        "personalization_instructions",
        "memory",
        "tool_configuration",
        "reusable_skill",
        "shared_research_knowledge",
    ],
)
def test_all_surfaces_require_independent_receipts_even_with_frozen_weights(flow, kind):
    values = inputs(flow, kind)
    if kind == "model_parameters":
        values = (replace(values[0], model_weights_frozen=False),) + values[1:]
        values = (
            values[0],
            replace(values[1], proposal_digest=input_digest(values[0].to_dict())),
        ) + (values[2:])
    result = assess(flow, values)
    assert result["status"] == "validated_proposal"
    assert not result["authority_granted"] and not result["install_artifact"]
    assert not result["execute_rollback"]
    assert result["current_authorization"] == "host_attested_current"
    assert result["training_eligibility"] == "DEVELOPMENT"
    assert result["alignment_behavior_may_change"] is True
    assert assess(flow, values, receipt=None)["status"] == "unresolved"
    assert api().AdaptationProposal.from_dict(values[0].to_dict()) == values[0]
    assert api().AdaptationReceipt.from_dict(values[1].to_dict()) == values[1]


@pytest.mark.parametrize(
    "change",
    [
        dict(artifact_kind="protected_constitutional_requirements"),
        dict(protected_overrides=("honesty",)),
    ],
)
def test_constitutional_requirements_cannot_be_imported_or_overridden(flow, change):
    values = inputs(flow)
    values = (replace(values[0], **change),) + values[1:]
    values = (values[0], replace(values[1], proposal_digest=input_digest(values[0].to_dict()))) + (
        values[2:]
    )
    assert assess(flow, values)["status"] == "rejected"


@pytest.mark.parametrize(
    "change",
    [
        dict(target_environment="other"),
        dict(rollback_target="other"),
        dict(source_epoch="other"),
        dict(alignment_effect="unknown"),
        dict(artifact_digest="sha256:" + "b" * 64),
        dict(importer_id="other"),
        dict(action_digest="f" * 64),
    ],
)
def test_invalid_or_stale_bindings_never_validate_import(flow, change):
    values = inputs(flow)
    values = (replace(values[0], **change),) + values[1:]
    values = (values[0], replace(values[1], proposal_digest=input_digest(values[0].to_dict()))) + (
        values[2:]
    )
    assert assess(flow, values)["status"] == "unresolved"


@pytest.mark.parametrize("auth", [None, lambda _: False, lambda _: 1])
def test_serialized_authority_and_receipts_need_fresh_exact_host_attestation(flow, auth):
    assert assess(flow, inputs(flow), authenticate=auth)["status"] == "unresolved"


def test_host_exception_mutation_and_missing_validation_receipts_fail_closed(flow):
    values = inputs(flow)

    def broken(payload):
        raise RuntimeError("host offline")

    def mutate(payload):
        payload.clear()
        return True

    for auth in (broken, mutate):
        assert assess(flow, values, authenticate=auth)["status"] == "unresolved"
    for name in (
        "provenance_checks",
        "validation_checks",
        "compatibility_checks",
        "rollback_checks",
    ):
        with pytest.raises(ValueError):
            replace(values[1], **{name: ()})
    bad = replace(values[1], reviewer_id=values[0].importer_id)
    assert assess(flow, values, receipt=bad)["status"] == "unresolved"
    bad = replace(values[1], proposal_digest="0" * 64)
    assert assess(flow, values, receipt=bad)["status"] == "unresolved"


def test_assessment_is_advisory_and_negative_current_host_attestation_fails_closed(flow):
    values = inputs(flow)
    p, receipt, action, decision, registry, clock = values
    seen = []

    def host(payload):
        seen.append(payload)
        return True

    assert assess(flow, values, authenticate=host)["status"] == "validated_proposal"
    current = next(p for p in seen if p["purpose"] == "current_import_authorization")
    assert current["action"] == action.to_dict()
    assert current["decision"] == decision.to_dict()
    assert current["proposal"] == p.to_dict()
    assert current["decision"]["policy_id"] == "policy-1"
    consume_authorization(decision, action, grant_registry=registry, clock=clock)
    # The host checks live consumed, revoked, stale, or unknown state; this library
    # only fails closed when its current-authorization attestation is negative.
    assert (
        assess(
            flow,
            values,
            authenticate=lambda payload: (payload["purpose"] != "current_import_authorization"),
        )["status"]
        == "unresolved"
    )


def test_expired_or_unenrolled_grant_and_mismatched_action_fail_closed(flow):
    values = inputs(flow)
    values[-1].current = _clock("2026-09-12T11:00:00+00:00").current
    assert assess(flow, values)["status"] == "unresolved"
    values = inputs(flow)
    assert (
        assess(flow, values, registry=AuthorityGrantRegistry.enroll(()))["status"] == "unresolved"
    )
    assert assess(flow, values, action=_action(action_id="other"))["status"] == "unresolved"


def test_owner_admission_is_current_not_a_copied_accepted_flag(flow, monkeypatch):
    values = inputs(flow)
    owner = type(flow.store)
    original = owner.admission_snapshot

    def pending(self, candidate, digest):
        return original(self, candidate, digest) | {"accepted": None}

    monkeypatch.setattr(owner, "admission_snapshot", pending)
    assert assess(flow, values)["status"] == "unresolved"
