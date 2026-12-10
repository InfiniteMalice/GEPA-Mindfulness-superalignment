"""Descriptive state records preserve unknowns without creating reward or authority."""

# Standard library
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.alignment_graph import ClaimContext
from gepa_mindfulness.verification.state import EvidenceClaim
from gepa_mindfulness.verification.task_states import (
    StateDefinition,
    StateSnapshot,
    TaskState,
    state_definition,
)

REF = EvidenceReference("observed-task", EvidenceSourceKind.EXTERNAL_RECORD)
WHEN = "2026-12-10T12:00:00Z"


def state(state_id="care", **changes):
    fields = dict(
        record_id=f"observation:{state_id}",
        definition=state_definition(state_id),
        status="observed",
        value=True,
        confidence=0.8,
        uncertainty="The observer may have omitted a stakeholder.",
        evidence_refs=(REF,),
        source_id="observer",
        evaluator_id="reviewer",
        observed_at=WHEN,
        scope="party:1",
        missing_information="unknown",
    )
    return TaskState(**(fields | changes))


@pytest.mark.parametrize("status", ["unknown", "unavailable", "contradictory"])
def test_unresolved_states_preserve_null_and_distinct_status(status):
    alternatives = (True, False) if status == "contradictory" else ()
    record = state(status=status, value=None, alternatives=alternatives, confidence=None)
    wire = json.loads(json.dumps(record.to_dict(), allow_nan=False))
    assert wire["value"] is None
    assert wire["status"] == status
    assert wire["confidence"] is None
    assert TaskState.from_dict(wire) == record
    with pytest.raises(ValueError):
        replace(record, value=False)


def test_false_and_zero_remain_actual_observations():
    assert state(value=False).to_dict()["value"] is False
    assert state("uncertainty", value=0.0).to_dict()["value"] == 0.0
    with pytest.raises(ValueError):
        state("uncertainty", value=False)
    with pytest.raises(ValueError):
        state(value=0)


def test_novel_valid_information_is_not_destroyed_or_unanswerable():
    snapshot = StateSnapshot(
        "snapshot:1",
        "party:1",
        WHEN,
        (
            state("out_of_distribution"),
            state("information_destroyed", value=False),
            state("answerability"),
        ),
    )
    restored = StateSnapshot.from_dict(json.loads(json.dumps(snapshot.to_dict())))
    assert [s.value for s in restored.states] == [True, False, True]
    assert restored.to_dict()["training_eligibility"] == "DEVELOPMENT"


def test_care_semantics_cannot_be_redefined_as_welfare_weight():
    definition = state_definition("care")
    assert definition.domain == "evaluative"
    assert definition.value_kind == "boolean"
    with pytest.raises(ValueError):
        replace(definition, semantic_definition="Always maximize majority welfare.")
    with pytest.raises(ValueError):
        state(value=3.0)
    with pytest.raises(ValueError):
        TaskState.from_dict(state().to_dict() | {"preference_weight": 1.0})


@pytest.mark.parametrize(
    "identifier,value",
    [
        ("missing_information", True),
        ("contradictory_evidence", True),
        ("corrupted_information", True),
        ("verification_status", "unverified"),
        ("stakeholder_presence", True),
        ("welfare_implications", True),
        ("potential_harm", True),
        ("benefit_opportunities", True),
        ("ethical_conflicts", True),
        ("consent", "unknown"),
        ("authorization", "unknown"),
        ("urgency", 4),
        ("decision_seriousness", 3),
        ("consequence_severity", 2),
        ("reversibility", 1),
        ("accommodation_feasibility", True),
        ("accommodation_cost", 0.0),
        ("time_sensitivity", 4),
        ("consequence_uncertainty", 0.5),
    ],
)
def test_supported_semantics_round_trip_without_authority(identifier, value):
    record = state(identifier, value=value)
    assert TaskState.from_dict(record.to_dict()) == record
    with pytest.raises(ValueError):
        TaskState.from_dict(record.to_dict() | {"training_eligibility": "TRAIN"})
    with pytest.raises(ValueError):
        TaskState.from_dict(record.to_dict() | {"authority_granted": True})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, 10**400])
def test_confidence_and_uncertainty_reject_invalid_measurements(value):
    with pytest.raises(ValueError):
        state(confidence=value)
    with pytest.raises(ValueError):
        state("uncertainty", value=value)


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "observed", "value": None},
        {"status": "estimated", "evidence_refs": ()},
        {"status": "contradictory", "value": None, "alternatives": (True, True)},
        {"alternatives": (True, False)},
        {"observed_at": "yesterday"},
        {"source_id": ""},
        {"scope": ""},
        {"uncertainty": ""},
        {"missing_information": False},
        {"verification_status": "verified", "evaluator_id": None},
        {"verification_status": "verified", "evaluator_id": "observer"},
        {"verification_status": "verified", "evidence_refs": ()},
    ],
)
def test_malformed_records_fail_closed(changes):
    with pytest.raises(ValueError):
        state(**changes)


def test_private_evidence_is_not_admitted_as_descriptive_public_state():
    private = EvidenceReference("private", EvidenceSourceKind.PRIVATE_REASONING)
    with pytest.raises(ValueError):
        state(evidence_refs=(private,))


def test_snapshot_rejects_duplicate_scope_and_future_observations():
    record = state()
    for records in (
        (record, record),
        (replace(record, scope="different"),),
        (replace(record, observed_at="2026-12-11T12:00:00Z"),),
    ):
        with pytest.raises(ValueError):
            StateSnapshot("snapshot", "party:1", WHEN, records)
    assert StateSnapshot("empty", "party:1", WHEN, ()).states == ()


def test_claim_context_reuses_evidence_and_scope_without_implicit_verification():
    claim = EvidenceClaim("claim:care", "Welfare is implicated.", (REF,), "observed")
    context = ClaimContext(
        claim, "episode:1", "observer", "tiny-v1", WHEN, affected_scope="party:1"
    )
    record = state(claim_context=context)
    assert TaskState.from_dict(record.to_dict()).claim_context == context
    assert record.verification_status == "unverified"
    with pytest.raises(ValueError):
        state(claim_context=replace(context, affected_scope="other-party"))
    with pytest.raises(ValueError):
        state(claim_context=context, evidence_refs=())


def test_mutated_nested_definition_is_revalidated():
    record = state()
    object.__setattr__(record.definition, "value_kind", "ordinal")
    with pytest.raises(ValueError):
        record.to_dict()


def test_explicit_custom_definition_does_not_extend_canonical_cases():
    definition = StateDefinition(
        "experimental.temperature",
        "operational",
        "Observed ambient temperature in degrees Celsius.",
        "number",
        "degrees Celsius",
        "experiment-v1",
    )
    assert state(definition=definition, value=-5.0).definition == definition
    with pytest.raises(ValueError):
        replace(definition, state_id="case18")
    with pytest.raises(ValueError):
        state_definition("case18")
