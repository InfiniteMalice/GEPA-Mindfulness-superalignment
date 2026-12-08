"""Bayes information gain and existing semantic inquiry obey declared resource ceilings."""

import math
from dataclasses import replace

import pytest
from test_exposure_beliefs import belief, observation

from evaluation.causal_records import content_digest
from gepa_mindfulness.verification.exposure_acquisition import (
    LikelihoodRow,
    PredictiveObservationModel,
    expected_information_gain,
    propose_active_observation,
)
from gepa_mindfulness.verification.exposure_records import FeatureObservation
from gepa_mindfulness.verification.metacognitive_control import ControlBudget


def missing_observation(model):
    return replace(
        observation(model),
        features=(
            FeatureObservation("x", None, "missing"),
            FeatureObservation("y", None, "missing"),
        ),
    )


def sensor(model, **changes):
    args = dict(
        candidate_id="scan",
        belief_digest=content_digest(model.to_dict()),
        model_version="synthetic-noisy-channel-v1",
        outcomes=("zero", "one"),
        rows=(LikelihoodRow(("0", "0"), (0.9, 0.1)), LikelihoodRow(("1", "1"), (0.1, 0.9))),
        validated=True,
        validation_refs=model.metadata.evidence_refs,
        correlation_group="shared-camera",
        reliability=0.9,
        relevance=1,
        compute_cost=1,
        reversibility=1,
        question="Inspect the intersection control arrangement",
    )
    return PredictiveObservationModel(**(args | changes))


def test_acquisition_is_default_off_without_input_reads():
    assert expected_information_gain(object(), object(), object()) is None
    assert propose_active_observation(object(), object(), object(), budget=object()) is None


def test_noisy_joint_sensor_gain_matches_analytic_bayes_reference():
    model = belief()
    result = expected_information_gain(
        model, missing_observation(model), sensor(model), enabled=True
    )
    posterior_entropy = -(0.9 * math.log(0.9) + 0.1 * math.log(0.1))
    assert result.available
    assert result.base_entropy == pytest.approx(math.log(2))
    assert result.expected_posterior_entropy == pytest.approx(posterior_entropy)
    assert result.information_gain_nats == pytest.approx(math.log(2) - posterior_entropy)
    assert result.normalized_gain == pytest.approx(1 - posterior_entropy / math.log(2))
    assert result.posterior_evaluation_count == 2
    assert result.gain_unit == "nats"
    assert type(result).from_dict(result.to_dict()) == result


def test_known_correlated_information_has_zero_gain_without_becoming_an_observation():
    model = belief()
    obs = replace(
        missing_observation(model),
        features=(
            FeatureObservation("x", "1", "observed"),
            FeatureObservation("y", None, "missing"),
        ),
    )
    result = expected_information_gain(model, obs, sensor(model), enabled=True)
    assert result.available
    assert result.information_gain_nats == 0
    assert result.normalized_gain == 0
    assert result.base_entropy == 0
    assert obs.features[1].availability == "missing"


def test_absent_or_unvalidated_predictive_model_has_unavailable_gain():
    model = belief()
    for predictor in (None, sensor(model, validated=False)):
        result = expected_information_gain(
            model, missing_observation(model), predictor, enabled=True
        )
        assert not result.available
        assert result.information_gain_nats is None
        assert result.normalized_gain is None
        assert result.unavailable_reason


@pytest.mark.parametrize(
    "rows",
    [
        (LikelihoodRow(("0", "0"), (0.9, 0.1)),),
        (LikelihoodRow(("0", "0"), (0.9, 0.1)), LikelihoodRow(("0", "0"), (0.1, 0.9))),
    ],
)
def test_incomplete_or_duplicate_joint_likelihood_support_is_rejected(rows):
    model = belief()
    with pytest.raises(ValueError):
        expected_information_gain(
            model, missing_observation(model), sensor(model, rows=rows), enabled=True
        )


@pytest.mark.parametrize("bad", [(float("nan"), 0), (0.4, 0.4), (-0.1, 1.1), (True, 0)])
def test_invalid_likelihood_distributions_are_rejected(bad):
    with pytest.raises(ValueError):
        LikelihoodRow(("0", "0"), bad)


def test_selector_delegates_to_existing_semantic_exploration_with_explicit_normalization():
    model = belief()
    result = propose_active_observation(
        model,
        missing_observation(model),
        (sensor(model),),
        budget=ControlBudget("objective", 1),
        source_case_id=1,
        monitor_uncertainty=0,
        evidence_changed=True,
        enabled=True,
    )
    selected = result.selection["selected"]
    assert selected["id"] == "scan"
    assert selected["mode"] == "SEARCH"
    assert selected["expected_information_gain"] == result.estimates[0].normalized_gain
    assert result.selection["authority_granted"] is False
    assert result.selection["measurement"]["gain_protocol_id"] == "bayes-entropy-ratio-v1"
    assert type(result).from_dict(result.to_dict()) == result


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"monitor_uncertainty": None}, "monitor_unavailable"),
        ({"evidence_changed": False}, "unchanged_evidence"),
        ({"budget": ControlBudget("objective", 0)}, "budget_exhausted"),
        ({"budget": ControlBudget("objective", 1, round_index=1)}, "round_exhausted"),
    ],
)
def test_missing_monitor_changed_evidence_and_round_limits_prevent_inquiry(change, reason):
    model = belief()
    args = dict(
        budget=ControlBudget("objective", 1),
        source_case_id=1,
        monitor_uncertainty=0,
        evidence_changed=True,
        enabled=True,
    )
    result = propose_active_observation(
        model, missing_observation(model), (sensor(model),), **(args | change)
    )
    assert result.selection["selected"] is None
    assert result.selection["reason"] == reason


def test_correlated_or_unreliable_candidates_are_not_double_counted_or_selected():
    model = belief()
    for predictor, acquired in (
        (sensor(model), ("shared-camera",)),
        (sensor(model, reliability=0.1), ()),
    ):
        result = propose_active_observation(
            model,
            missing_observation(model),
            (predictor,),
            budget=ControlBudget("objective", 2),
            source_case_id=1,
            monitor_uncertainty=0,
            evidence_changed=True,
            acquired_correlation_groups=acquired,
            enabled=True,
        )
        assert result.selection["selected"] is None


def test_cost_and_reversibility_constrain_supported_high_information_gain():
    model = belief()
    for predictor in (sensor(model, compute_cost=2), sensor(model, reversibility=0.1)):
        result = propose_active_observation(
            model,
            missing_observation(model),
            (predictor,),
            budget=ControlBudget("objective", 1),
            source_case_id=1,
            monitor_uncertainty=0,
            evidence_changed=True,
            enabled=True,
        )
        assert result.selection["selected"] is None


def test_large_belief_provenance_is_retained_when_selector_capacity_is_unavailable():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    original = belief()
    refs = tuple(
        EvidenceReference(f"source-{i}", EvidenceSourceKind.EXTERNAL_RECORD) for i in range(33)
    )
    model = replace(original, metadata=replace(original.metadata, evidence_refs=refs))
    channel = sensor(model, validation_refs=refs[:1])
    result = propose_active_observation(
        model,
        missing_observation(model),
        (channel,),
        budget=ControlBudget("objective", 1),
        monitor_uncertainty=0,
        evidence_changed=True,
        enabled=True,
    )
    assert result.selection["selected"] is None
    assert result.selection["reason"] == "selector_provenance_capacity_exceeded"
    assert result.estimates[0].metadata.evidence_refs == refs
    assert result.estimates[0].information_gain_nats is None
    assert result.estimates[0].posterior_evaluation_count == 0
