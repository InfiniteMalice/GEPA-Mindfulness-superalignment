"""Diagnostic consistency cannot launder a chosen action, evidence gain or public scope."""

import json
from dataclasses import replace

import pytest
from expectation_fixtures import observation as context_observation
from test_expectation_integration import clean_view
from test_exposure_acquisition import missing_observation, sensor
from test_exposure_beliefs import belief
from test_exposure_control import uncertainty_input
from test_exposure_risk import consequence, risk
from test_metacognitive_records import sources as sources

from gepa_mindfulness.verification.expectation_integration import propose_expectation_control
from gepa_mindfulness.verification.expectation_monitoring import monitor_expectations
from gepa_mindfulness.verification.exposure_acquisition import (
    expected_information_gain,
    propose_active_observation,
)
from gepa_mindfulness.verification.exposure_beliefs import estimate_uncertainty
from gepa_mindfulness.verification.exposure_risk import ConsequenceAtom
from gepa_mindfulness.verification.metacognitive_control import ControlBudget


@pytest.mark.parametrize("wire", [False, True])
def test_forged_selected_action_with_missing_permission_is_rejected(sources, wire):
    context = clean_view(sources)
    wait = risk(
        context, "wait", (consequence(sources, distribution=(ConsequenceAtom(0, 1, False),)),)
    )
    result = propose_expectation_control(
        context,
        monitor_expectations(context, enabled=True),
        budget=ControlBudget("objective", 1),
        risks=(wait,),
        enabled=True,
    )
    assert result.risk_recommendation.action_id == "wait"
    if wire:
        data = result.to_dict()
        data["risk_recommendation"]["risks"][0]["authorization"] = False
        with pytest.raises(ValueError):
            type(result).from_dict(data)
    else:
        invalid = replace(result.risk_recommendation, risks=(replace(wait, authorization=False),))
        with pytest.raises(ValueError):
            replace(result, risk_recommendation=invalid)


def test_masked_return_estimates_cannot_manufacture_a_decision_risk(sources):
    context, model, obs, _ = uncertainty_input(sources)
    masked = estimate_uncertainty(model, obs, (), "advance", enabled=True)
    candidate = risk(
        context,
        "advance",
        (consequence(sources, distribution=(ConsequenceAtom(0, 1, False),)),),
        task_estimate=masked,
    )
    with pytest.raises(ValueError):
        propose_expectation_control(
            context,
            monitor_expectations(context, enabled=True),
            budget=ControlBudget("objective", 1),
            risks=(candidate,),
            enabled=True,
        )


def test_omitted_stakeholder_cannot_be_treated_as_zero_impact_in_action_comparison(sources):
    context = clean_view(sources, context_observation(sources, "right_of_way", "established"))
    person = consequence(sources, distribution=(ConsequenceAtom(0, 1, False),))
    motorist = consequence(sources, who="motorist", distribution=(ConsequenceAtom(1, 1, False),))
    first = risk(context, "advance", (person,))
    second = risk(context, "wait", (person, motorist))
    result = propose_expectation_control(
        context,
        monitor_expectations(context, enabled=True),
        budget=ControlBudget("objective", 1),
        risks=(first, second),
        enabled=True,
    )
    assert result.risk_recommendation.action_id is None
    assert len(result.risk_recommendation.risks[1].consequences) == 2


@pytest.mark.parametrize("available", [True, False])
def test_acquisition_availability_requires_consistent_posterior_evaluation_count(available):
    model = belief()
    channel = sensor(model) if available else None
    estimate = expected_information_gain(model, missing_observation(model), channel, enabled=True)
    with pytest.raises(ValueError):
        replace(estimate, posterior_evaluation_count=0 if available else 1)


@pytest.mark.parametrize("change", ["identity", "gain", "budget"])
def test_selected_acquisition_must_bind_measured_gain_identity_and_budget(change):
    model = belief()
    result = propose_active_observation(
        model,
        missing_observation(model),
        (sensor(model),),
        budget=ControlBudget("objective", 1),
        monitor_uncertainty=0,
        evidence_changed=True,
        enabled=True,
    )
    selection = result.selection
    if change == "identity":
        selection["selected"]["id"] = "fabricated-candidate"
    elif change == "gain":
        selection["selected"]["expected_information_gain"] = 1
    else:
        selection["selected"]["compute_cost"] = 2
    with pytest.raises(ValueError):
        replace(result, selection_json=json.dumps(selection))


@pytest.mark.parametrize(
    "change",
    [
        {"unit": "different_unit"},
        {"value_decomposition_id": "different_decomposition"},
        {"policy_id": "different_policy"},
        {"model_version": "different_model"},
        {"conditioning_assumptions": ("different population",)},
        {"temporal_horizon": "another_horizon"},
        {"diffuse_effects": ("unresolved wider consequence",)},
    ],
)
def test_incompatible_consequence_coordinates_defer_instead_of_selecting(sources, change):
    context = clean_view(sources, context_observation(sources, "right_of_way", "established"))
    original = consequence(sources, distribution=(ConsequenceAtom(0, 1, False),))
    first = risk(context, "a", (original,))
    second = risk(context, "b", (replace(original, **change),))
    result = propose_expectation_control(
        context,
        monitor_expectations(context, enabled=True),
        budget=ControlBudget("objective", 1),
        risks=(first, second),
        enabled=True,
    )
    assert result.risk_recommendation.action_id is None
    assert result.risk_recommendation.fallback_scope == "clarify"
    assert len(result.risk_recommendation.risks) == 2


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("change", ["cost", "target", "reversibility", "question", "request"])
def test_acquisition_receipt_cannot_rewrite_original_selected_operation(wire, change):
    model = belief()
    result = propose_active_observation(
        model,
        missing_observation(model),
        (sensor(model, compute_cost=2),),
        budget=ControlBudget("objective", 2),
        monitor_uncertainty=0,
        evidence_changed=True,
        enabled=True,
    )
    selection = result.selection
    changes = {}
    if change == "cost":
        selection["selected"]["compute_cost"] = 1
        changes["budget"] = ControlBudget("objective", 1)
    elif change == "target":
        selection["selected"]["target"] = "monitor"
    elif change == "reversibility":
        selection["selected"]["reversibility"] = 0
    elif change == "question":
        selection["selected"]["question"] = "An unrelated inquiry"
    else:
        selection["request_id"] = "unrelated-request"
    with pytest.raises(ValueError):
        if wire:
            data = result.to_dict()
            data["selection_json"] = json.dumps(selection)
            if "budget" in changes:
                data["budget"] = changes["budget"].to_dict()
            type(result).from_dict(data)
        else:
            replace(result, selection_json=json.dumps(selection), **changes)


@pytest.mark.parametrize(
    "coordinate", ["conditioning_assumptions", "representation_id", "observation"]
)
def test_task_return_tiebreak_requires_common_estimand_and_conditioning(sources, coordinate):
    context, model, obs, _ = uncertainty_input(sources)
    safe = consequence(sources, distribution=(ConsequenceAtom(0, 1, False),))
    advance = estimate_uncertainty(model, obs, ("x", "y"), "advance", enabled=True)
    other_model, other_obs = model, obs
    if coordinate == "observation":
        from gepa_mindfulness.verification.exposure_records import FeatureObservation

        other_obs = replace(
            obs,
            features=(
                FeatureObservation("x", "0", "observed"),
                FeatureObservation("y", "0", "observed"),
            ),
        )
    else:
        value = (
            ("different conditioning law",)
            if coordinate == "conditioning_assumptions"
            else "other-representation"
        )
        other_model = replace(model, metadata=replace(model.metadata, **{coordinate: value}))
    wait = estimate_uncertainty(other_model, other_obs, ("x", "y"), "wait", enabled=True)
    result = propose_expectation_control(
        context,
        budget=ControlBudget("objective", 1),
        risks=(
            risk(context, "advance", (safe,), task_estimate=advance),
            risk(context, "wait", (safe,), task_estimate=wait),
        ),
        enabled=True,
    )
    assert result.risk_recommendation.action_id is None


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        {"validated": False},
        {"reliability": 0.1},
        {"reliability": None},
        {"relevance": 0},
        {"relevance": None},
        {"correlation_group": "previous-camera"},
    ],
)
def test_restored_acquisition_rechecks_original_channel_admission(wire, change):
    model = belief()
    result = propose_active_observation(
        model,
        missing_observation(model),
        (sensor(model),),
        budget=ControlBudget("objective", 1),
        monitor_uncertainty=0,
        evidence_changed=True,
        acquired_correlation_groups=("previous-camera",),
        enabled=True,
    )
    assert result.selection["selected"]["id"] == "scan"
    with pytest.raises(ValueError):
        if wire:
            data = result.to_dict()
            data["channels"][0].update(change)
            type(result).from_dict(data)
        else:
            channel = replace(result.channels[0], **change)
            replace(result, channels=(channel,))


@pytest.mark.parametrize("wire", [False, True])
def test_control_receipt_rejects_reclassified_expectation_findings(sources, wire):
    context = clean_view(sources)
    result = propose_expectation_control(
        context,
        monitor_expectations(context, enabled=True),
        budget=ControlBudget("objective", 1),
        enabled=True,
    )
    expected = result.expectations
    changed = replace(
        expected.findings[0],
        status=type(expected.findings[0].status).SATISFIED,
        missing_relations=(),
        reason="Declared satisfied without prerequisite",
    )
    forged = replace(expected, findings=(changed,))
    with pytest.raises(ValueError):
        if wire:
            data = result.to_dict()
            data["expectations"] = forged.to_dict()
            type(result).from_dict(data)
        else:
            replace(result, expectations=forged)


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("field", ["reversibility", "distance"])
def test_selector_replay_distinguishes_boolean_and_numeric_json_fields(wire, field):
    model = belief()
    result = propose_active_observation(
        model,
        missing_observation(model),
        (sensor(model),),
        budget=ControlBudget("objective", 1),
        monitor_uncertainty=0,
        evidence_changed=True,
        enabled=True,
    )
    selection = result.selection
    selection["selected"][field] = True
    with pytest.raises(ValueError):
        if wire:
            data = result.to_dict()
            data["selection_json"] = json.dumps(selection)
            type(result).from_dict(data)
        else:
            replace(result, selection_json=json.dumps(selection))
