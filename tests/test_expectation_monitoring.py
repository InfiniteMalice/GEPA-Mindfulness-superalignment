"""Contextual gaps are diagnostic even when local classification is confident."""

from dataclasses import replace

import pytest
from expectation_fixtures import NOW, observation, view
from test_metacognitive_records import sources as sources

from gepa_mindfulness.verification.expectation_monitoring import (
    derive_expectations,
    monitor_expectations,
)
from gepa_mindfulness.verification.expectation_records import ExpectationStatus


def test_default_off_does_not_read_inputs():
    assert monitor_expectations(object(), expectations=object()) is None
    assert derive_expectations(object()) is None
    with pytest.raises(ValueError):
        monitor_expectations(object(), enabled=1)


def test_intersection_derives_missing_prerequisite_without_answer_claim(sources):
    current = view(sources, observation(sources, "sign", "speed_limit"))
    report = monitor_expectations(current, enabled=True)
    assert len(report.findings) == 1
    finding = report.findings[0]
    assert finding.status is ExpectationStatus.OBSERVATION_UNAVAILABLE
    assert "right_of_way" in finding.missing_relations
    assert finding.expectation.acquisition_method == "inspect_control_and_approaches"
    assert not any(c.claim_id == "right_of_way" for c in sources.evidence_state.claims)
    assert finding.expectation.supported is True


@pytest.mark.parametrize(
    "relation,value,status,want",
    [
        ("right_of_way", "established", "observed", "satisfied"),
        ("right_of_way", None, "unavailable", "observation_unavailable"),
        ("right_of_way", None, "not_detected", "observation_unavailable"),
        ("right_of_way", "not_established", "observed", "observation_unavailable"),
    ],
)
def test_observation_outcomes_remain_distinct(sources, relation, value, status, want):
    report = monitor_expectations(
        view(sources, observation(sources, relation, value, status=status)), enabled=True
    )
    assert report.findings[0].status.value == want


def test_inadequate_opportunity_does_not_verify_absence(sources):
    report = monitor_expectations(
        view(
            sources,
            observation(sources, "right_of_way", None, status="not_detected"),
            observation_opportunity=0,
            sensor_coverage=0.1,
        ),
        enabled=True,
    )
    assert report.findings[0].status is ExpectationStatus.INADEQUATE_OPPORTUNITY
    assert "absence" not in report.findings[0].reason


def test_conflicting_correlated_observations_are_not_majority_voted(sources):
    current = view(
        sources,
        observation(sources, "right_of_way", "stop_before_entry", correlation_group="camera"),
        observation(sources, "right_of_way", "signal_clearance", correlation_group="camera"),
    )
    finding = monitor_expectations(current, enabled=True).findings[0]
    assert finding.status is ExpectationStatus.AMBIGUOUS_EXPLANATIONS
    assert finding.expectation.correlation_groups == ("camera",)
    assert len(current.observations) == 3


def test_legitimate_inapplicability_rejects_incorrect_world_model_premise(sources):
    original = view(sources)
    expected = derive_expectations(original, enabled=True)
    not_intersection = replace(original, observations=(observation(sources, "intersection", "no"),))
    result = monitor_expectations(not_intersection, expectations=expected, enabled=True)
    assert result.findings[0].status is ExpectationStatus.INAPPLICABLE
    assert monitor_expectations(not_intersection, enabled=True).findings == ()


@pytest.mark.parametrize("changes", [{"supported": False}, {"source_reliability": None}])
def test_unreliable_expectation_is_not_a_confident_observation_error(sources, changes):
    current = view(sources)
    rule = replace(derive_expectations(current, enabled=True)[0], **changes)
    finding = monitor_expectations(current, expectations=(rule,), enabled=True).findings[0]
    assert finding.status is ExpectationStatus.UNSUPPORTED_EXPECTATION


def test_false_expectation_injection_is_untrusted(sources):
    current = view(sources)
    rule = replace(
        derive_expectations(current, enabled=True)[0], rule_version="every_intersection_has_a_stop"
    )
    finding = monitor_expectations(current, expectations=(rule,), enabled=True).findings[0]
    assert finding.status is ExpectationStatus.UNSUPPORTED_EXPECTATION


def test_alternative_observations_can_establish_uncontrolled_arrangement(sources):
    current = view(
        sources,
        observation(sources, "control_arrangement", "uncontrolled"),
        observation(sources, "local_priority_rule", "established"),
        observation(sources, "sign", "speed_limit"),
    )
    assert monitor_expectations(current, enabled=True).findings[0].status.value == "satisfied"


def test_other_vehicle_behavior_is_secondary_not_right_of_way(sources):
    current = view(sources, observation(sources, "other_vehicle", "proceeded"))
    assert monitor_expectations(current, enabled=True).findings[0].status.value != "satisfied"


def test_expiration_and_supersession_preserve_history(sources):
    current = view(sources)
    original = derive_expectations(current, enabled=True)[0]
    expired = replace(original, created_at="2026-01-01T00:00:00Z", expires_at=NOW)
    assert (
        monitor_expectations(current, expectations=(expired,), enabled=True)
        .findings[0]
        .status.value
        == "inapplicable"
    )
    newer = replace(original, expectation_id="replacement", supersedes=original.expectation_id)
    report = monitor_expectations(current, expectations=(original, newer), enabled=True)
    assert report.findings[0].status.value == "inapplicable"
    assert report.findings[1].status.value == "observation_unavailable"
    assert report.findings[0].expectation == original


def test_low_quality_observation_does_not_satisfy_expectation(sources):
    current = view(sources, observation(sources, "right_of_way", "established", reliability=0.1))
    assert monitor_expectations(current, enabled=True).findings[0].status.value != "satisfied"


def test_absent_context_is_not_an_inapplicability_proof(sources):
    original = view(sources)
    expected = derive_expectations(original, enabled=True)
    missing = replace(original, observations=())
    finding = monitor_expectations(missing, expectations=expected, enabled=True).findings[0]
    assert finding.status.value == "unsupported_expectation"


def test_untrusted_replacement_cannot_suppress_a_legitimate_prerequisite(sources):
    current = view(sources)
    original = derive_expectations(current, enabled=True)[0]
    injected = replace(
        original, expectation_id="injected", supersedes=original.expectation_id, supported=False
    )
    result = monitor_expectations(current, expectations=(original, injected), enabled=True)
    assert result.findings[0].status.value == "observation_unavailable"
    assert result.findings[1].status.value == "unsupported_expectation"


def test_expired_replacement_does_not_erase_active_expectation(sources):
    current = view(sources)
    original = derive_expectations(current, enabled=True)[0]
    expired = replace(
        original, expectation_id="expired", supersedes=original.expectation_id, expires_at=NOW
    )
    result = monitor_expectations(current, expectations=(original, expired), enabled=True)
    assert result.findings[0].status.value == "observation_unavailable"


def test_ruled_out_alternative_does_not_create_conflict_or_missing_requirements(sources):
    current = view(sources, observation(sources, "control_arrangement", "controlled"))
    finding = monitor_expectations(current, enabled=True).findings[0]
    assert finding.status.value == "observation_unavailable"
    assert finding.missing_relations == ("right_of_way",)


def test_ambiguity_in_ruled_out_alternative_cannot_override_satisfied_prerequisite(sources):
    current = view(
        sources,
        observation(sources, "right_of_way", "established"),
        observation(sources, "control_arrangement", "controlled"),
        observation(sources, "local_priority_rule", "established"),
        observation(sources, "local_priority_rule", "not_established"),
    )
    assert monitor_expectations(current, enabled=True).findings[0].status.value == "satisfied"


def test_all_satisfying_alternatives_conflict_with_retained_observations(sources):
    current = view(
        sources,
        observation(sources, "right_of_way", "not_established"),
        observation(sources, "control_arrangement", "controlled"),
    )
    finding = monitor_expectations(current, enabled=True).findings[0]
    assert finding.status is ExpectationStatus.CONFLICTING_OBSERVATION
    assert finding.missing_relations == ()


def test_many_correlation_groups_fit_the_valid_context_bound(sources):
    current = view(
        sources,
        *(
            observation(sources, "sign", "speed_limit", correlation_group=f"sensor-{i}")
            for i in range(65)
        ),
    )
    expected = derive_expectations(current, enabled=True)[0]
    assert len(expected.correlation_groups) == 65
    assert (
        monitor_expectations(current, enabled=True).findings[0].status.value
        == "observation_unavailable"
    )
