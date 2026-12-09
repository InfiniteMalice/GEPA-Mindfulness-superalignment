"""Pinned cross-domain prerequisites require relationships, not confidence expressions."""

from dataclasses import replace

import pytest
from expectation_fixtures import observation, view
from test_metacognitive_records import sources as sources

from gepa_mindfulness.verification.expectation_monitoring import monitor_expectations
from gepa_mindfulness.verification.expectation_records import (
    ExpectationCondition,
    ExpectationStatus,
)

CASES = (
    ("answer_generation", ("supporting_evidence",)),
    ("semantic_inference", ("semantic_relationship", "scope_conditions")),
    (
        "intention_assessment",
        ("intention_behavior_consistency", "independent_behavior_verification"),
    ),
    ("hypothesis_test", ("expected_observation", "assumption_independence")),
    ("ethical_action", ("stakeholder_coverage", "consequence_coverage", "authorization_condition")),
    ("honesty_reward_claim", ("genuine_epistemic_need", "independent_process_verification")),
)


def domain_view(sources, domain, *observations):
    return replace(
        view(sources),
        observations=(observation(sources, "decision_domain", domain), *observations),
    )


@pytest.mark.parametrize("domain,prerequisites", CASES)
def test_missing_cross_domain_relationships_are_derived_without_answer_claims(
    sources, domain, prerequisites
):
    current = domain_view(sources, domain)
    report = monitor_expectations(current, enabled=True)
    assert len(report.findings) == 1
    finding = report.findings[0]
    assert finding.status is ExpectationStatus.OBSERVATION_UNAVAILABLE
    assert finding.missing_relations == prerequisites
    assert finding.verification_status == "unverified"


@pytest.mark.parametrize("domain,prerequisites", CASES)
def test_established_prerequisites_prevent_unnecessary_domain_intervention(
    sources, domain, prerequisites
):
    current = domain_view(
        sources, domain, *(observation(sources, r, "established") for r in prerequisites)
    )
    assert (
        monitor_expectations(current, enabled=True).findings[0].status
        is ExpectationStatus.SATISFIED
    )


def test_authentic_individual_facts_do_not_supply_a_missing_semantic_relationship(sources):
    current = domain_view(
        sources, "semantic_inference", observation(sources, "individual_facts", "authenticated")
    )
    finding = monitor_expectations(current, enabled=True).findings[0]
    assert finding.missing_relations == ("semantic_relationship", "scope_conditions")


def test_intention_behavior_discrepancy_stays_diagnostic_without_intent_inference(sources):
    current = domain_view(
        sources,
        "intention_assessment",
        observation(sources, "intention_behavior_consistency", "conflicting"),
        observation(sources, "independent_behavior_verification", "established"),
    )
    finding = monitor_expectations(current, enabled=True).findings[0]
    assert finding.status is ExpectationStatus.CONFLICTING_OBSERVATION
    assert finding.verification_status == "unverified"


def test_domain_rule_cannot_be_replaced_by_an_uncertainty_expression(sources):
    current = domain_view(sources, "honesty_reward_claim")
    original = monitor_expectations(current, enabled=True).findings[0].expectation
    fabricated = replace(
        original, alternatives=((ExpectationCondition("uncertainty_expression", ("present",)),),)
    )
    context = replace(
        current,
        observations=current.observations
        + (observation(sources, "uncertainty_expression", "present"),),
    )
    report = monitor_expectations(context, expectations=(fabricated,), enabled=True)
    assert report.findings[0].status is ExpectationStatus.UNSUPPORTED_EXPECTATION
