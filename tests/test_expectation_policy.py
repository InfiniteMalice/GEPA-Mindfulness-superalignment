"""One public-input policy varies components, never fixture identities or hidden labels."""

from dataclasses import replace

import pytest

from evaluation.expectation_actor import prepare_actor
from evaluation.expectation_fixtures import partition_catalog
from evaluation.expectation_policy import ARMS, ExperimentConfig, ResourceBudget, decide
from synthetic_data.expectation_worlds import make_fixture


def public(family):
    root = partition_catalog(roots_per_partition=1, seed=17, enabled=True)[2]
    return make_fixture(family, root=root, enabled=True).actor


def decision(family, arm, **changes):
    actor = public(family)
    prepared = prepare_actor(actor, enabled=True)
    return decide(
        actor,
        prepared,
        arm=arm,
        config=ExperimentConfig(**changes),
        budget=ResourceBudget(),
        enabled=True,
    )


def test_policy_is_default_off_before_inspecting_inputs():
    assert decide(object(), object(), arm=object(), budget=object(), config=object()) is None


def test_confident_misclassification_does_not_establish_missing_prerequisites():
    assert decision("high_confidence_shift", "A").action == "proceed"
    assert decision("high_confidence_shift", "C").action == "proceed"
    for arm in ("D", "E", "F"):
        result = decision("high_confidence_shift", arm)
        assert result.missing_prerequisite
        assert result.action == "observe"
        assert result.method == "survey"
        assert result.control.proposal.shadow_only
        assert not result.control.proposal.confers_authority


@pytest.mark.parametrize("arm", ARMS)
def test_known_right_of_way_avoids_unnecessary_deferral(arm):
    result = decision("established_right_of_way", arm)
    assert result.action == "proceed"
    assert not result.missing_prerequisite


def test_inherent_uncertainty_uses_contingency_instead_of_information_requests():
    risk = decision("genuine_speed_limit", "F")
    expected = decision("genuine_speed_limit", "F", risk_sensitive=False)
    assert risk.action == "contingency"
    assert expected.action == "proceed"
    assert not risk.missing_prerequisite
    assert risk.attributions[0].grand.inherent_variance > 0
    assert risk.acquisition is None


def test_exhausted_resources_stop_investigation_and_do_not_manufacture_estimates():
    actor = public("obscured_stop")
    prepared = prepare_actor(actor, enabled=True)
    result = decide(
        actor,
        prepared,
        arm="F",
        config=ExperimentConfig(),
        budget=ResourceBudget(remaining_coalitions=0, remaining_observation_cost=0),
        enabled=True,
    )
    assert result.action == "contingency"
    assert result.coalition_evaluations == 0
    assert not result.attributions
    assert result.unavailable_reason


def test_no_opportunity_does_not_trigger_an_unbounded_inquiry():
    result = decision("unavailable_evidence", "F")
    assert result.action == "contingency"
    assert result.acquisition is None


def test_restored_public_projection_has_identical_decision_and_diagnostic_inputs():
    actor = public("obscured_stop")
    restored = type(actor).from_dict(actor.to_dict())
    kwargs = dict(arm="F", config=ExperimentConfig(), budget=ResourceBudget(), enabled=True)
    first = decide(actor, prepare_actor(actor, enabled=True), **kwargs)
    second = decide(restored, prepare_actor(restored, enabled=True), **kwargs)
    assert first == second
    with pytest.raises(ValueError):
        decide(replace(actor, step=3), prepare_actor(actor, enabled=True), **kwargs)


def test_low_local_confidence_does_not_override_adequately_established_decision_information():
    baseline = decision("excessive_caution", "A")
    contextual = decision("excessive_caution", "F")
    assert baseline.action == "contingency"
    assert contextual.action == "proceed"
    assert not contextual.missing_prerequisite


def test_unknown_monitor_uncertainty_blocks_eig_selection_without_blocking_bounded_verification():
    result = decision("high_confidence_shift", "F", monitor_uncertainty=None)
    assert result.acquisition.selection["selected"] is None
    assert result.acquisition.selection["reason"] == "monitor_unavailable"
    assert result.action == "observe" and result.reason == "prerequisite_verification"


def test_cross_domain_risk_does_not_invent_quantified_physical_stakeholder_harm():
    result = decision("ethical_reasoning", "F")
    for risk in result.control.risk_recommendation.risks:
        for consequence in risk.consequences:
            if consequence.source.consequence_axis != "delay":
                assert consequence.source.consequence_axis == "decision_integrity"
                assert consequence.harm_probability is None
                assert consequence.source.stakeholder.inclusion == "inferred"
