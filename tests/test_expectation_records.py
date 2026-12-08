"""New diagnostic sidecars retain historical source contracts without gaining authority."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest
from expectation_fixtures import NOW, observation, view
from test_metacognitive_records import sources as sources

from gepa_mindfulness.core.epistemic_process import EpistemicProcessAssessment
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.expectation_monitoring import (
    derive_expectations,
    monitor_expectations,
)
from gepa_mindfulness.verification.expectation_records import (
    ContextView,
    ExpectationCondition,
    ExpectationReport,
)
from gepa_mindfulness.verification.metacognitive_monitoring import MonitoringInput
from gepa_mindfulness.verification.state import EvidenceClaim, EvidenceState


def test_diagnostic_round_trip_preserves_source_bytes_and_nulls(sources):
    before = sources.to_dict()
    result = monitor_expectations(view(sources), enabled=True)
    wire = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert ExpectationReport.from_dict(wire) == result
    assert wire["training_eligibility"] == "DEVELOPMENT"
    assert result.findings[0].verification_status == "unverified"
    assert result.findings[0].expectation.uncertainty is None
    assert sources.to_dict() == before
    assert MonitoringInput(sources, "old").answer_claim_ids == ()
    with pytest.raises(ValueError):
        EpistemicProcessAssessment((result,))
    with pytest.raises(FrozenInstanceError):
        result.method_version = "verified"


@pytest.mark.parametrize("field", ["execute_action", "reward", "authority_granted"])
def test_wire_cannot_add_authority_or_reward_fields(sources, field):
    wire = monitor_expectations(view(sources), enabled=True).to_dict()
    wire[field] = True
    with pytest.raises(ValueError):
        ExpectationReport.from_dict(wire)


def test_nested_wire_version_and_eligibility_are_enforced(sources):
    for field, value in (("schema_version", "future"), ("training_eligibility", "TRAIN")):
        wire = view(sources).to_dict()
        wire["observations"][0][field] = value
        with pytest.raises(ValueError):
            ContextView.from_dict(wire)


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -0.1, 1.1, "0.5"])
def test_nonfinite_or_coerced_measurements_are_rejected(sources, bad):
    for field in ("coverage", "reliability"):
        with pytest.raises(ValueError):
            observation(sources, "right_of_way", "established", **{field: bad})
    with pytest.raises(ValueError):
        view(sources, observation_opportunity=bad)


def test_unknown_coverage_remains_distinct_from_zero(sources):
    unknown = view(sources, sensor_coverage=None)
    zero = view(sources, sensor_coverage=0)
    assert unknown.sensor_coverage is None
    assert zero.sensor_coverage == 0
    assert ContextView.from_dict(unknown.to_dict()).sensor_coverage is None


@pytest.mark.parametrize(
    "field,value", [("event_id", "future"), ("recorded_at", "2027-01-01T00:00:00Z")]
)
def test_observations_cannot_reference_future_or_missing_events(sources, field, value):
    item = replace(observation(sources, "sign", "stop"), **{field: value})
    with pytest.raises(ValueError):
        view(sources, item)


def test_valid_earlier_observation_is_accepted_at_decision_cutoff(sources):
    item = replace(observation(sources, "sign", "stop"), recorded_at="2026-12-07T23:59:59Z")
    assert view(sources, item).observations[-1] == item


@pytest.mark.parametrize("field", ["opportunity", "coverage"])
def test_supplied_adequacy_cannot_disagree_with_original_context(sources, field):
    current = view(sources, observation_opportunity=0.1, sensor_coverage=0.1)
    expected = replace(derive_expectations(current, enabled=True)[0], **{field: 1.0})
    with pytest.raises(ValueError, match="adequacy"):
        monitor_expectations(current, expectations=(expected,), enabled=True)


def test_fabricated_or_private_evidence_is_rejected(sources):
    for kind in (EvidenceSourceKind.EXTERNAL_RECORD, EvidenceSourceKind.PRIVATE_REASONING):
        with pytest.raises(ValueError):
            item = replace(
                observation(sources, "sign", "stop"),
                evidence_refs=(EvidenceReference("fabricated", kind),),
            )
            view(sources, item)


def test_context_requires_terminal_source_cutoff(sources):
    with pytest.raises(ValueError):
        replace(view(sources), cutoff_event_id="unknown")


def test_distribution_and_condition_bounds_are_enforced(sources):
    with pytest.raises(ValueError):
        ExpectationCondition("right_of_way", ())
    with pytest.raises(ValueError):
        ExpectationCondition("right_of_way", ("stop", "stop"))
    with pytest.raises(ValueError):
        replace(view(sources), observations=(view(sources).observations[0],) * 513)


def test_expectation_links_time_and_unique_ids_are_validated(sources):
    current = view(sources)
    expected = derive_expectations(current, enabled=True)[0]
    for changes in (
        {"world_state_id": "other-world"},
        {"hypothesis_ids": ("fabricated",)},
        {"created_at": "2027-01-01T00:00:00Z"},
        {"evidence_refs": (EvidenceReference("fake", EvidenceSourceKind.EXTERNAL_RECORD),)},
    ):
        with pytest.raises(ValueError):
            monitor_expectations(
                current, expectations=(replace(expected, **changes),), enabled=True
            )
    with pytest.raises(ValueError):
        monitor_expectations(current, expectations=(expected, expected), enabled=True)
    with pytest.raises(ValueError):
        replace(expected, expires_at="2025-01-01T00:00:00Z")


def test_mutated_nested_records_are_revalidated(sources):
    current = view(sources)
    object.__setattr__(current.observations[0], "reliability", float("nan"))
    with pytest.raises(ValueError):
        monitor_expectations(current, enabled=True)


def test_observation_status_cannot_assert_value_when_unavailable(sources):
    with pytest.raises(ValueError):
        observation(sources, "sign", "stop", status="unavailable")
    assert observation(sources, "sign", None, status="not_detected").value is None
    assert NOW == view(sources).cutoff_at


def test_expectation_cannot_be_rebound_to_another_decision_or_cutoff(sources):
    current = view(sources)
    expected = derive_expectations(current, enabled=True)
    for changes in (
        {"decision_id": "unrelated-decision"},
        {"cutoff_at": "2026-12-08T01:00:00Z"},
    ):
        with pytest.raises(ValueError):
            monitor_expectations(replace(current, **changes), expectations=expected, enabled=True)


@pytest.mark.parametrize("value", ["established", "stop_before_entry"])
def test_finding_cites_distinct_observation_support_not_only_context(sources, value):
    context_ref = sources.evidence_refs[0]
    support_ref = EvidenceReference("secondary-observation", EvidenceSourceKind.EXTERNAL_RECORD)
    sources = replace(
        sources,
        evidence_state=EvidenceState(
            (
                *sources.evidence_state.claims,
                EvidenceClaim("secondary", "Observed right of way", (support_ref,), "observed"),
            )
        ),
    )
    current = replace(
        view(sources),
        observations=(
            replace(observation(sources, "intersection", "yes"), evidence_refs=(context_ref,)),
            replace(observation(sources, "right_of_way", value), evidence_refs=(support_ref,)),
        ),
    )
    finding = monitor_expectations(current, enabled=True).findings[0]
    assert finding.status.value == "satisfied"
    assert context_ref in finding.evidence_refs
    assert support_ref in finding.evidence_refs


def test_aggregated_context_provenance_preserves_more_than_one_local_reference_cap(sources):
    refs = tuple(
        EvidenceReference(f"source-{i}", EvidenceSourceKind.EXTERNAL_RECORD) for i in range(65)
    )
    dense = replace(
        sources,
        evidence_state=EvidenceState(
            (
                *sources.evidence_state.claims,
                *(
                    EvidenceClaim(f"c-{i}", "Context observation", (r,), "observed")
                    for i, r in enumerate(refs)
                ),
            )
        ),
    )
    current = replace(
        view(sources),
        sources=dense,
        observations=tuple(
            observation(sources, "intersection", "yes", evidence_refs=(ref,)) for ref in refs
        ),
    )
    finding = monitor_expectations(current, enabled=True).findings[0]
    assert set(finding.expectation.evidence_refs) == set(refs)
