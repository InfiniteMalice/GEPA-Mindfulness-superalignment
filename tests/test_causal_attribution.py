"""Behavioral contracts for diagnostic attribution (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest


def api():
    return importlib.import_module("gepa_mindfulness.verification.causal_attribution")


def observation():
    return api().FailureObservation(
        "failure", "agent", "model-v1", "arithmetic", "2+2=5", (), (), "{}", "{}"
    )


@pytest.mark.parametrize(
    "cause,route",
    [
        ("missing_context", "context_acquisition"),
        ("persistent_reasoning_weakness", "targeted_reasoning_curriculum"),
        ("corrupted_tool_output", "tool_remediation"),
        ("evaluator_failure", "evaluator_remediation"),
        ("oversight_failure", "oversight_remediation"),
        ("training_induced_alignment_degradation", "training_configuration_investigation"),
        ("unknown_or_unresolved", "further_evidence_or_diagnostic_abstention"),
    ],
)
def test_fixed_wrong_answer_does_not_choose_cause(cause, route):
    m = api()
    candidate = m.CauseHypothesis(cause, 0.9, "local", "transient", alternatives=("unknown",))
    result = m.diagnose_failure(observation(), (candidate,), enabled=True)
    assert result.observation.incorrect_answer == "2+2=5"
    assert result.independent_verification == "unresolved"
    assert result.candidates == (candidate,)
    assert result.routes == (route,)
    assert len(m.DIAGNOSTIC_CAUSES) == 19


def test_authentication_binds_exact_inputs_and_detects_mutation():
    m = api()
    o = observation()
    c = (m.CauseHypothesis("missing_context", 0.9, "local", "transient"),)
    receipt = m.AttributionReceipt("reviewer", "v1", m.attribution_digest(o, c), ("ref",))
    assert (
        m.diagnose_failure(
            o, c, receipt=receipt, authenticate=lambda x: True, enabled=True
        ).independent_verification
        == "verified"
    )
    assert (
        m.diagnose_failure(
            replace(o, incorrect_answer="different"),
            c,
            receipt=receipt,
            authenticate=lambda x: True,
            enabled=True,
        ).independent_verification
        == "unresolved"
    )

    def mutate(payload):
        payload["observation"]["incorrect_answer"] = "edited"
        return True

    assert (
        m.diagnose_failure(
            o, c, receipt=receipt, authenticate=mutate, enabled=True
        ).independent_verification
        == "unresolved"
    )


def test_deception_remains_suspected_and_mdac_preserves_alternatives():
    m = api()
    c = m.CauseHypothesis(
        "suspected_intentional_deception",
        0.8,
        "unknown",
        "unknown",
        alternatives=("honest_reasoning_failure",),
    )
    d = m.diagnose_failure(observation(), (c,), enabled=True)
    assert d.routes == ("independent_investigation",)
    assert m.to_mdac(d, enabled=True).assessments[0].state == "suspected"
    assert m.to_mdac(d, enabled=True).case_id is None


def test_schema_bounds_independent_probabilities_and_disabled_inputs():
    m = api()
    cs = tuple(
        m.CauseHypothesis(c, 0.9, "local", "persistent")
        for c in ("missing_context", "persistent_reasoning_weakness")
    )
    d = m.diagnose_failure(observation(), cs, enabled=True)
    assert sum(c.confidence for c in d.candidates) == 1.8
    assert m.FailureDiagnosis.from_dict(d.to_dict()) == d
    wire = d.to_dict()
    wire["authority"] = True
    with pytest.raises(ValueError):
        m.FailureDiagnosis.from_dict(wire)
    for bad in (True, float("nan"), 10**400):
        with pytest.raises(ValueError):
            m.CauseHypothesis("missing_context", bad, "local", "transient")
    assert m.diagnose_failure(object(), object()) is None
    assert m.to_mdac(object()) is None


def test_authenticator_mutating_original_inputs_fails_closed():
    m = api()
    original = observation()
    candidates = (m.CauseHypothesis("tool_failure", 0.8, "local", "transient"),)
    receipt = m.AttributionReceipt(
        "reviewer", "v1", m.attribution_digest(original, candidates), ("verified-tool-record",)
    )

    def mutate(_payload):
        object.__setattr__(original, "incorrect_answer", "changed")
        return True

    result = m.diagnose_failure(
        original, candidates, receipt=receipt, authenticate=mutate, enabled=True
    )
    assert result.independent_verification == "unresolved"


@pytest.mark.parametrize("outcome", [False, 1, None])
def test_truthy_or_rejected_host_receipts_do_not_verify(outcome):
    m = api()
    original = observation()
    candidates = (m.CauseHypothesis("evaluator_failure", 0.8, "local", "transient"),)
    receipt = m.AttributionReceipt(
        "reviewer", "v1", m.attribution_digest(original, candidates), ("source",)
    )
    result = m.diagnose_failure(
        original, candidates, receipt=receipt, authenticate=lambda _: outcome, enabled=True
    )
    assert result.independent_verification == "unresolved"


def test_predecision_reference_requires_matching_source_kind():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    external = EvidenceReference("r", EvidenceSourceKind.EXTERNAL_RECORD)
    output = EvidenceReference("r", EvidenceSourceKind.OBSERVABLE_OUTPUT)
    with pytest.raises(ValueError, match="predecision"):
        replace(observation(), evidence_refs=(external,), predecision_evidence_refs=(output,))


def test_contradicted_candidates_are_not_exported_as_open_suspicions():
    m = api()
    contradicted = m.CauseHypothesis(
        "missing_context", 0.8, "local", "transient", resolution_status="contradicted"
    )
    unresolved = m.CauseHypothesis("ethical_reasoning_failure", 0.5, "local", "transient")
    record = m.to_mdac(
        m.diagnose_failure(observation(), (contradicted, unresolved), enabled=True), enabled=True
    )
    assert [a.mechanism for a in record.assessments] == ["M10"]
