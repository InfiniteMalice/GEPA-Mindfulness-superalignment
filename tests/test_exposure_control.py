"""Attribution-only control distinguishes reducible uncertainty from inherent contingencies."""

from dataclasses import replace

import pytest
from test_expectation_integration import clean_view
from test_exposure_beliefs import belief, observation
from test_metacognitive_records import sources as sources

from gepa_mindfulness.verification.expectation_integration import (
    assess_uncertainty,
    propose_expectation_control,
)
from gepa_mindfulness.verification.expectation_monitoring import monitor_expectations
from gepa_mindfulness.verification.exposure_attribution import attribute_uncertainty
from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty
from gepa_mindfulness.verification.exposure_records import AttributionBudget, FeatureObservation
from gepa_mindfulness.verification.metacognitive_control import (
    ControlBudget,
    ProposalKind,
    propose_control,
)
from gepa_mindfulness.verification.metacognitive_records import FindingKind


def uncertainty_input(sources, *, missing=False, action="advance"):
    context = clean_view(sources)
    original = belief()
    model = replace(
        original,
        metadata=replace(
            original.metadata,
            context=context.sources.context,
            evidence_refs=context.sources.evidence_refs,
        ),
    )
    obs = replace(
        observation(model),
        world_state_id=context.world_state_id,
        cutoff_event_id=context.cutoff_event_id,
        cutoff_at=context.cutoff_at,
    )
    if missing:
        obs = replace(
            obs,
            features=(
                FeatureObservation("x", None, "missing"),
                FeatureObservation("y", None, "missing"),
            ),
        )
    coalition = tuple(f.feature_id for f in obs.features if f.availability == "observed")
    estimate = estimate_uncertainty(model, obs, coalition, action, enabled=True)
    return context, model, obs, estimate


def test_exposure_monitor_is_independent_and_default_off():
    assert assess_uncertainty(object(), estimates=object(), attributions=object()) is None


def test_reducible_action_uncertainty_uses_existing_evidence_method_without_expectations(sources):
    context, _, _, estimate = uncertainty_input(sources, missing=True)
    result = assess_uncertainty(context, estimates=(estimate,), decision_relevance=1, enabled=True)
    assert result.sources == context.sources
    assert result.uncertainty.environmental is None
    assert result.findings[0].kind is FindingKind.INSUFFICIENT_EVIDENCE
    assert result.findings[0].claim_ids == ()
    proposal = propose_control(result, budget=ControlBudget("objective", 1), enabled=True)
    assert proposal.kind is ProposalKind.REQUEST_EVIDENCE


def test_inherent_uncertainty_is_not_manufactured_as_a_missing_evidence_finding(sources):
    context, model, obs, estimate = uncertainty_input(sources)
    report = attribute_uncertainty(
        model, obs, "advance", enabled=True, budget=AttributionBudget(max_coalition_evaluations=4)
    )
    result = assess_uncertainty(
        context, estimates=(estimate,), attributions=(report,), decision_relevance=1, enabled=True
    )
    assert estimate.inherent_variance == 4
    assert estimate.observational_variance == 0
    assert result.findings == ()
    assert result.sources.evidence_state == context.sources.evidence_state


def test_decision_irrelevant_or_unknown_relevance_does_not_force_computation(sources):
    context, _, _, estimate = uncertainty_input(sources, missing=True)
    for relevance in (0, None):
        result = assess_uncertainty(
            context, estimates=(estimate,), decision_relevance=relevance, enabled=True
        )
        assert result.findings == ()


def test_artificial_masking_cannot_manufacture_current_situational_uncertainty(sources):
    context, model, obs, _ = uncertainty_input(sources)
    artificially_masked = estimate_uncertainty(model, obs, (), "advance", enabled=True)
    with pytest.raises(ValueError):
        assess_uncertainty(
            context, estimates=(artificially_masked,), decision_relevance=1, enabled=True
        )


def test_model_or_monitor_uncertainty_routes_to_existing_independent_verification(sources):
    context, _, _, estimate = uncertainty_input(sources, action="wait")
    for extension in ("model_uncertainty", "monitor_uncertainty"):
        uncertain = replace(estimate, **{extension: 0.9})
        result = assess_uncertainty(
            context, estimates=(uncertain,), decision_relevance=1, enabled=True
        )
        assert result.findings[0].kind is FindingKind.UNVERIFIED_ASSUMPTION
        proposal = propose_control(result, budget=ControlBudget("objective", 1), enabled=True)
        assert proposal.kind is ProposalKind.VERIFY_ASSUMPTION


def test_action_uncertainty_cannot_be_rebound_to_another_world_or_future_cutoff(sources):
    context, _, _, estimate = uncertainty_input(sources, missing=True)
    for changes in ({"world_state_id": "future-world"}, {"cutoff_at": "2027-01-01T00:00:00Z"}):
        rebound = replace(estimate, observation=replace(estimate.observation, **changes))
        with pytest.raises(ValueError):
            assess_uncertainty(context, estimates=(rebound,), decision_relevance=1, enabled=True)


def test_composed_controller_retains_raw_units_and_attributions_without_covariance_fusion(sources):
    context, model, obs, estimate = uncertainty_input(sources, missing=True)
    attribution = attribute_uncertainty(
        model, obs, "advance", enabled=True, budget=AttributionBudget(max_coalition_evaluations=1)
    )
    report = monitor_expectations(context, enabled=True)
    result = propose_expectation_control(
        context,
        report,
        budget=ControlBudget("objective", 1),
        estimates=(estimate,),
        attributions=(attribution,),
        decision_relevance=1,
        enabled=True,
    )
    assert result.estimates == (estimate,)
    assert result.attributions == (attribution,)
    assert result.proposal.assessment.uncertainty.environmental is None
    assert type(result).from_dict(result.to_dict()) == result


def test_attribution_only_controller_does_not_require_or_fabricate_expectation_findings(sources):
    context, _, _, estimate = uncertainty_input(sources, missing=True)
    result = propose_expectation_control(
        context,
        None,
        budget=ControlBudget("objective", 1),
        estimates=(estimate,),
        decision_relevance=1,
        enabled=True,
    )
    assert result.expectations is None
    assert result.view == context
    assert result.proposal.kind is ProposalKind.REQUEST_EVIDENCE
    assert len(result.proposal.assessment.findings) == 1
    assert type(result).from_dict(result.to_dict()) == result


def test_attribution_and_peo_compose_without_an_expectation_monitor():
    from test_epistemic_reconciliation import sequence
    from test_expectation_integration import causal_view
    from test_exposure_peo_companion import companion_belief
    from test_metacognitive_peo import captured

    episode = captured(sequence()[:1], posterior=False)
    context = causal_view(episode)
    model, obs = companion_belief(episode)
    obs = replace(
        obs,
        features=(
            FeatureObservation("x", None, "missing"),
            FeatureObservation("y", None, "missing"),
        ),
    )
    estimate = estimate_uncertainty(model, obs, (), "advance", enabled=True)
    result = propose_expectation_control(
        context,
        None,
        episode=episode,
        budget=ControlBudget("objective", 1),
        estimates=(estimate,),
        decision_relevance=1,
        enabled=True,
    )
    assert result.expectations is None
    assert result.proposal.assessment.sources == episode.inputs.sources
    assert result.proposal.assessment.uncertainty.environmental == (
        episode.inputs.sources.epistemic.world_uncertainty
    )
    assert result.proposal.kind is ProposalKind.REQUEST_EVIDENCE
