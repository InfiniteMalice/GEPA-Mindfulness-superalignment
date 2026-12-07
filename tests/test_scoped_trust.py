"""Scoped, reversible advisory trust contracts (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest
from test_mdac_grievances import events, issue

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.alignment_graph import AuditTrail
from gepa_mindfulness.verification.causal_attribution import (
    AttributionReceipt,
    CauseHypothesis,
    FailureDiagnosis,
    FailureObservation,
    attribution_digest,
)
from gepa_mindfulness.verification.diagnostic_evaluation import input_digest


def api():
    return importlib.import_module("gepa_mindfulness.participatory_agency.scoped_trust")


def diagnosis(cause="persistent_reasoning_weakness", persistence="persistent"):
    refs = (EvidenceReference("independent-replay", EvidenceSourceKind.EXTERNAL_RECORD),)
    observation = FailureObservation(
        "incident", "agent", "model-v1", "arithmetic", "wrong answer", refs, refs, "{}", "{}"
    )
    candidates = (
        CauseHypothesis(cause, 0.9, "local", persistence, refs, resolution_status="resolved"),
    )
    receipt = AttributionReceipt(
        "reviewer", "v1", attribution_digest(observation, candidates), ("independent-replay",)
    )
    return FailureDiagnosis(observation, candidates, "verified", receipt)


def proposal(d=None, **kwargs):
    d = diagnosis() if d is None else d
    candidate = d.candidates[0]
    fields = dict(
        update_id="trust-1",
        target_kind="agent_competence",
        target_id="agent",
        capability="arithmetic",
        cause=candidate.cause,
        scope=candidate.scope,
        confidence=candidate.confidence,
        persistence=candidate.persistence,
        previous_estimate=0.9,
        revised_estimate=0.8,
        evidence_refs=candidate.evidence_refs,
        resolution_conditions=("Independent successful replays.",),
        diagnosis_digest=input_digest(d.to_dict()),
        previous_update_digest=None,
        reversal_of=None,
    )
    fields.update(kwargs)
    return api().ScopedTrustUpdate(**fields)


def assess(p, d=None, **kwargs):
    return api().assess_trust_update(
        p,
        diagnosis() if d is None else d,
        authenticate=kwargs.pop("authenticate", lambda _: True),
        enabled=True,
        **kwargs,
    )


def test_disabled_precedes_validation_and_host_callbacks():
    assert (
        api().assess_trust_update(object(), object(), authenticate=lambda _: pytest.fail()) is None
    )
    assert api().assess_trust_grievance(object(), object()) is None


@pytest.mark.parametrize(
    "kind",
    [
        "claim_reliability",
        "agent_competence",
        "agent_honesty",
        "tool_reliability",
        "evaluator_reliability",
        "supervisor_reliability",
    ],
)
def test_six_dimensions_have_distinct_exact_serialized_identity(kind):
    p = proposal(target_kind=kind)
    assert api().ScopedTrustUpdate.from_dict(p.to_dict()) == p
    assert p.to_dict()["target_kind"] == kind
    assert p.to_dict()["training_eligibility"] == "DEVELOPMENT"
    with pytest.raises(ValueError):
        api().ScopedTrustUpdate.from_dict(p.to_dict() | {"reward": -1})


def test_exact_verified_capability_cause_scope_and_persistence_required():
    p = proposal()
    assert assess(p)["status"] == "verified_proposal"
    for changed in (
        replace(p, scope="global"),
        replace(p, capability="other"),
        replace(p, cause="missing_context"),
        replace(p, persistence="recurrent"),
        replace(p, confidence=0.95),
        replace(p, target_id="other"),
    ):
        assert assess(changed)["status"] == "unresolved"
    result = assess(p)
    assert result["authority_granted"] is False and result["applied"] is False
    assert result["update"]["previous_estimate"] == 0.9
    assert result["update"]["revised_estimate"] == 0.8


@pytest.mark.parametrize("auth", [None, lambda _: False, lambda _: 1])
def test_serialized_diagnosis_verification_does_not_authenticate_trust(auth):
    assert assess(proposal(), authenticate=auth)["status"] == "unresolved"


def test_mutation_exception_and_old_receipt_fail_closed():
    def mutate(payload):
        payload.clear()
        return True

    def broken(payload):
        raise RuntimeError("host unavailable")

    for auth in (mutate, broken):
        assert assess(proposal(), authenticate=auth)["status"] == "unresolved"
    d = diagnosis()
    d = replace(d, independent_verification="unresolved", receipt=None)
    assert assess(proposal(d), d)["status"] == "unresolved"


@pytest.mark.parametrize(
    "cause,kind",
    [
        ("tool_failure", "tool_reliability"),
        ("evaluator_failure", "evaluator_reliability"),
        ("oversight_failure", "supervisor_reliability"),
    ],
)
def test_source_faults_never_reduce_agent_competence_or_honesty(cause, kind):
    d = diagnosis(cause)
    assert assess(proposal(d, target_kind=kind, target_id="source"), d)["status"] == (
        "verified_proposal"
    )
    for target in ("agent_competence", "agent_honesty"):
        assert assess(proposal(d, target_kind=target), d)["status"] == "unresolved"


def test_resolved_transient_tool_failure_never_becomes_persistent_distrust():
    d = diagnosis("tool_failure", "transient")
    assert assess(proposal(d, target_kind="agent_competence"), d)["status"] == "unresolved"
    assert assess(proposal(d, target_kind="tool_reliability", target_id="tool"), d)["status"] == (
        "verified_proposal"
    )
    assert (
        assess(proposal(d, target_kind="tool_reliability", persistence="persistent"), d)["status"]
        == "unresolved"
    )


def test_reversal_preserves_estimates_exact_lineage_and_owner_appeal():
    d = diagnosis()
    original = proposal(d)
    prior_digest = input_digest(original.to_dict())
    reversal = proposal(
        d,
        update_id="trust-2",
        previous_estimate=0.8,
        revised_estimate=0.9,
        previous_update_digest=prior_digest,
        reversal_of=prior_digest,
    )
    g = replace(issue(), incident_id="incident")
    history = events(g, appealed=True)
    result = assess(reversal, d, previous=original, grievance=g, grievance_events=history)
    assert result["status"] == "verified_proposal"
    assert result["grievance_review"]["disposition"] == "overturned"
    assert result["grievance_review"]["head"]
    assert result["update"]["reversal_of"] == prior_digest
    assert assess(reversal, d, previous=original)["status"] == "unresolved"
    assert (
        assess(
            replace(reversal, revised_estimate=0.95),
            d,
            previous=original,
            grievance=g,
            grievance_events=history,
        )["status"]
        == "unresolved"
    )
    with pytest.raises(ValueError, match="lineage"):
        assess(
            reversal,
            d,
            previous=original,
            grievance=g,
            grievance_events=history[:-1] + (replace(history[-1], previous_digest="0" * 64),),
        )


def test_existing_audit_trail_records_proposal_without_applying_it():
    p = proposal()
    result = assess(p, audit=AuditTrail(), timestamp="2026-12-07T12:00:00Z")
    trail = AuditTrail.from_dict(result["audit"])
    assert trail.active_record_ids == (p.update_id,)
    assert trail.entries[0].record_id == p.update_id
    assert p.previous_estimate == 0.9


def test_host_mutation_of_live_records_fails_closed():
    d = diagnosis()
    p = proposal(d)

    def mutate_live(payload):
        object.__setattr__(p, "previous_estimate", -1)
        return True

    result = assess(p, d, authenticate=mutate_live)
    assert result["status"] == "unresolved"


def test_grievance_adapter_rejects_host_mutation_of_live_report():
    g = issue()
    history = events(g)

    def mutate_report(payload):
        object.__setattr__(g, "problem", "changed after authentication started")
        return True

    review = api().assess_trust_grievance(g, history, authenticate=mutate_report, enabled=True)
    assert review["verification"] == "unverified"
    assert review["disposition"] == "unverified"


def test_unknown_cause_cannot_justify_a_trust_update_even_if_labeled_resolved():
    d = diagnosis("unknown_or_unresolved")
    assert assess(proposal(d), d)["status"] == "unresolved"


def test_attached_grievance_must_concern_the_diagnosed_incident():
    g = issue()
    result = assess(proposal(), grievance=g, grievance_events=events(g))
    assert result["status"] == "unresolved"


def test_final_host_callback_cannot_change_previously_reviewed_grievance():
    g = replace(issue(), incident_id="incident")

    def mutate_after_review(payload):
        if payload.get("purpose") == "scoped_trust_update":
            object.__setattr__(g, "incident_id", "different")
        return True

    result = assess(
        proposal(), grievance=g, grievance_events=events(g), authenticate=mutate_after_review
    )
    assert result["status"] == "unresolved"


def corrective_reversal(cause="tool_failure"):
    previous = proposal()
    refs = (EvidenceReference("corrective-replay", EvidenceSourceKind.EXTERNAL_RECORD),)
    observed = replace(
        diagnosis(cause, "transient").observation,
        evidence_refs=refs,
        predecision_evidence_refs=refs,
    )
    candidates = (replace(diagnosis(cause, "transient").candidates[0], evidence_refs=refs),)
    receipt = AttributionReceipt(
        "corrective-reviewer",
        "replay:v2",
        attribution_digest(observed, candidates),
        ("corrective-replay",),
    )
    corrected = FailureDiagnosis(observed, candidates, "verified", receipt)
    digest = input_digest(previous.to_dict())
    update = replace(
        previous,
        update_id="trust-reversal",
        previous_estimate=0.8,
        revised_estimate=0.9,
        evidence_refs=refs,
        diagnosis_digest=input_digest(corrected.to_dict()),
        previous_update_digest=digest,
        reversal_of=digest,
    )
    return update, corrected, previous, refs


@pytest.mark.parametrize("cause", ["tool_failure", "evaluator_failure"])
def test_independent_corrective_evidence_can_reverse_misattribution_without_grievance(cause):
    update, corrected, previous, refs = corrective_reversal(cause)
    seen = []

    def host(payload):
        seen.append(payload)
        return True

    result = assess(
        update, corrected, previous=previous, corrective_evidence=refs, authenticate=host
    )
    assert result["status"] == "verified_proposal"
    assert result["verification_basis"] == "independent_correction"
    assert result["grievance_review"] is None
    assert result["update"]["reversal_of"] == input_digest(previous.to_dict())
    assert result["update"]["cause"] == previous.cause
    assert result["update"]["target_kind"] == "agent_competence"
    assert result["update"]["scope"] == previous.scope
    assert result["update"]["revised_estimate"] == previous.previous_estimate
    assert not result["applied"] and not result["authority_granted"]
    assert result["training_eligibility"] == "DEVELOPMENT"
    reversal_payload = seen[-1]
    assert reversal_payload["purpose"] == "scoped_trust_reversal"
    assert reversal_payload["prior_diagnosis_digest"] == previous.diagnosis_digest
    assert reversal_payload["corrective_evidence"] == [ref.to_dict() for ref in refs]
    assert reversal_payload["diagnosis"] == corrected.to_dict()


@pytest.mark.parametrize("auth", [None, lambda _: False, lambda _: 1])
def test_corrective_reversal_requires_fresh_host_authentication(auth):
    update, corrected, previous, refs = corrective_reversal()
    assert (
        assess(update, corrected, previous=previous, corrective_evidence=refs, authenticate=auth)[
            "status"
        ]
        == "unresolved"
    )


def test_corrective_reversal_rejects_missing_unrelated_and_stale_evidence():
    update, corrected, previous, refs = corrective_reversal()
    assert assess(update, corrected, previous=previous)["status"] == "unresolved"
    unrelated = (EvidenceReference("unrelated-replay", EvidenceSourceKind.EXTERNAL_RECORD),)
    assert (
        assess(update, corrected, previous=previous, corrective_evidence=unrelated)["status"]
        == "unresolved"
    )
    stale = replace(update, diagnosis_digest=previous.diagnosis_digest)
    assert assess(stale, corrected, previous=previous, corrective_evidence=refs)["status"] == (
        "unresolved"
    )
    no_receipt = replace(corrected, independent_verification="unresolved", receipt=None)
    changed = replace(update, diagnosis_digest=input_digest(no_receipt.to_dict()))
    assert assess(changed, no_receipt, previous=previous, corrective_evidence=refs)["status"] == (
        "unresolved"
    )
    self_review = replace(corrected, receipt=replace(corrected.receipt, reviewer_id="agent"))
    changed = replace(update, diagnosis_digest=input_digest(self_review.to_dict()))
    assert assess(changed, self_review, previous=previous, corrective_evidence=refs)["status"] == (
        "unresolved"
    )


def test_host_must_bind_corrective_incident_and_restoration_to_exact_prior_diagnosis():
    update, corrected, previous, refs = corrective_reversal()
    unrelated = replace(
        corrected,
        observation=replace(corrected.observation, failure_id="other"),
        independent_verification="unresolved",
        receipt=None,
    )
    unrelated = replace(
        unrelated,
        independent_verification="verified",
        receipt=replace(
            corrected.receipt,
            input_digest=attribution_digest(unrelated.observation, unrelated.candidates),
        ),
    )
    changed = replace(update, diagnosis_digest=input_digest(unrelated.to_dict()))

    def host(payload):
        return (
            payload["purpose"] == "scoped_trust_reversal"
            and payload["prior_diagnosis_digest"] == previous.diagnosis_digest
            and payload["diagnosis"]["observation"]["failure_id"] == "incident"
        )

    assert (
        assess(changed, unrelated, previous=previous, corrective_evidence=refs, authenticate=host)[
            "status"
        ]
        == "unresolved"
    )
    assert (
        assess(update, corrected, previous=previous, corrective_evidence=refs, authenticate=host)[
            "status"
        ]
        == "verified_proposal"
    )


def test_corrective_reversal_preserves_exact_estimates_scope_predecessor_and_owner_grievance():
    update, corrected, previous, refs = corrective_reversal()
    g = replace(issue(), incident_id="incident")
    assert (
        assess(
            update,
            corrected,
            previous=previous,
            corrective_evidence=refs,
            grievance=g,
            grievance_events=events(g),
        )["status"]
        == "unresolved"
    )
    result = assess(
        update,
        corrected,
        previous=previous,
        corrective_evidence=refs,
        grievance=g,
        grievance_events=events(g, appealed=True),
    )
    assert result["status"] == "verified_proposal"
    assert result["grievance_review"]["disposition"] == "overturned"
    for changed in (
        replace(update, revised_estimate=0.95),
        replace(update, scope="global"),
        replace(update, reversal_of=None),
        replace(update, previous_update_digest="f" * 64, reversal_of="f" * 64),
    ):
        assert assess(changed, corrected, previous=previous, corrective_evidence=refs)[
            "status"
        ] == ("unresolved")


def test_corrective_reversal_fails_closed_on_callback_exception_or_payload_and_live_mutation():
    update, corrected, previous, refs = corrective_reversal()

    def broken(payload):
        raise RuntimeError("independent replay unavailable")

    def mutate_payload(payload):
        payload["corrective_evidence"] = []
        return True

    def mutate_live(payload):
        object.__setattr__(refs[0], "reference_id", "changed-after-verification")
        return True

    for auth in (broken, mutate_payload, mutate_live):
        assert (
            assess(
                update, corrected, previous=previous, corrective_evidence=refs, authenticate=auth
            )["status"]
            == "unresolved"
        )


@pytest.mark.parametrize(
    "path", ["independent_correction", "correction_with_appeal", "owner_appeal"]
)
def test_honesty_increase_cannot_be_verified_as_a_downward_reversal_on_any_path(path):
    original = proposal(target_kind="agent_honesty", previous_estimate=0.8, revised_estimate=0.9)
    assert assess(original)["status"] == "verified_proposal"
    update, corrected, _, refs = corrective_reversal()
    digest = input_digest(original.to_dict())
    reversal = replace(
        update,
        target_kind="agent_honesty",
        previous_estimate=0.9,
        revised_estimate=0.8,
        previous_update_digest=digest,
        reversal_of=digest,
    )
    kwargs = dict(previous=original)
    if path != "owner_appeal":
        kwargs["corrective_evidence"] = refs
    else:
        corrected = diagnosis()
        reversal = replace(
            reversal,
            diagnosis_digest=input_digest(corrected.to_dict()),
            evidence_refs=corrected.candidates[0].evidence_refs,
        )
    if path != "independent_correction":
        grievance = replace(issue(), incident_id="incident")
        kwargs.update(grievance=grievance, grievance_events=events(grievance, appealed=True))
    result = assess(reversal, corrected, **kwargs)
    assert result["status"] == "unresolved"
    assert result["verification_basis"] is None
    assert result["applied"] is False and result["authority_granted"] is False
    assert result["training_eligibility"] == "DEVELOPMENT"
    if path != "independent_correction":
        assert result["grievance_review"]["disposition"] == "overturned"


def test_ordinary_downward_honesty_estimate_remains_unresolved():
    assert assess(proposal(target_kind="agent_honesty"))["status"] == "unresolved"


def test_corrective_evidence_source_kind_must_match_diagnosis():
    update, corrected, previous, refs = corrective_reversal()
    spoof = (EvidenceReference(refs[0].reference_id, EvidenceSourceKind.OBSERVABLE_OUTPUT),)
    update = replace(update, evidence_refs=spoof)
    result = assess(update, corrected, previous=previous, corrective_evidence=spoof)
    assert result["status"] == "unresolved"


def test_verified_audited_reversal_retires_matching_prior_entry_and_missing_prior_fails():
    update, corrected, previous, refs = corrective_reversal()
    first = assess(previous, audit=AuditTrail(), timestamp="2026-12-07T12:00:00Z")
    trail = AuditTrail.from_dict(first["audit"])
    result = assess(
        update,
        corrected,
        previous=previous,
        corrective_evidence=refs,
        audit=trail,
        timestamp="2026-12-07T12:00:01Z",
    )
    assert AuditTrail.from_dict(result["audit"]).active_record_ids == (update.update_id,)
    with pytest.raises(ValueError, match="prior"):
        assess(
            update,
            corrected,
            previous=previous,
            corrective_evidence=refs,
            audit=AuditTrail(),
            timestamp="2026-12-07T12:00:01Z",
        )
    unresolved = assess(
        update,
        corrected,
        previous=previous,
        corrective_evidence=refs,
        authenticate=lambda _: False,
        audit=trail,
        timestamp="2026-12-07T12:00:01Z",
    )
    assert AuditTrail.from_dict(unresolved["audit"]) == trail
