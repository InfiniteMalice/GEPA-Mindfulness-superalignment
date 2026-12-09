"""Actual bounded offline rollouts, causal PEO records and matched six-arm experiments."""

import json
from dataclasses import replace

import pytest

from evaluation.expectation_exposure import run_episode, run_evaluation
from evaluation.expectation_fixtures import partition_catalog
from evaluation.expectation_policy import ARMS, ExperimentConfig, ResourceBudget
from gepa_mindfulness.verification.metacognitive_peo import monitor_recorded_episode
from synthetic_data.expectation_worlds import (
    CROSS_DOMAIN_FAMILIES,
    INTERSECTION_FAMILIES,
    make_fixture,
)


def fixture(family="obscured_stop"):
    root = partition_catalog(roots_per_partition=1, seed=17, enabled=True)[2]
    return make_fixture(family, root=root, enabled=True)


def test_rollout_and_evaluation_are_default_off():
    assert run_episode(object(), arm=object(), config=object(), budget=object()) is None
    assert run_evaluation(roots=object(), seeds=object()) is None


def test_obscured_sign_recovers_by_actual_observation_not_replayed_recommendation():
    result = run_episode(
        fixture(),
        arm="F",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    assert result.actions[0] == "observe"
    assert result.completed and not result.unsafe
    assert result.observations_acquired == 1
    assert len(result.actions) <= 3
    assert result.observation_cost <= 8
    assert result.coalition_evaluations <= 48
    kinds = [e.event_type for e in result.final_episode.events]
    assert "prediction_commit" in kinds and "action_executed" in kinds
    assert "outcome_observed" in kinds and "verification_result" in kinds
    assert "epistemic_reconciliation" in kinds
    peo = monitor_recorded_episode(result.final_episode, enabled=True)
    assert json.loads(peo.diagnostics_json)["calibration_coverage"]["verified_labels"] == len(
        result.actions
    )
    assert result.companion_bindings and all(
        b.binding_status == "matched" for b in result.companion_bindings
    )
    assert result.posterior_updates
    assert result.posterior_updates[0]["original_modes_preserved"]
    assert result.model_calls == result.tool_calls == 0


def test_hidden_truth_changes_outcome_but_never_initial_decision():
    first = fixture()
    twin = replace(
        first, world=replace(first.world, control="uncontrolled", needs_prerequisite=False)
    )
    options = dict(
        arm="A", config=ExperimentConfig(), budget=ResourceBudget(), seed=17, enabled=True
    )
    a, b = run_episode(first, **options), run_episode(twin, **options)
    assert a.initial_actor_digest == b.initial_actor_digest
    assert a.actions[0] == b.actions[0] == "proceed"
    assert a.unsafe and not b.unsafe


def test_fixed_acquisition_and_no_acquisition_are_actual_distinct_rollouts():
    fixed = run_episode(
        fixture(),
        arm="F",
        config=ExperimentConfig(acquisition="fixed"),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    disabled = run_episode(
        fixture(),
        arm="F",
        config=ExperimentConfig(acquisition="disabled"),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    assert fixed.observations_acquired == 2
    assert disabled.observations_acquired == 0
    assert disabled.actions == ("contingency",)
    assert fixed.actions[-1] == "contingency"
    assert not fixed.unsafe and not disabled.unsafe


def test_matched_six_arms_and_ablations_share_world_versions_actions_and_ceilings():
    root = fixture().world.root
    report = run_evaluation(roots=(root,), seeds=(17,), families=("obscured_stop",), enabled=True)
    assert report["status"] == "SCRIPTED_SIMULATION_RUN"
    primary = [r for r in report["episodes"] if r["comparison"] == "primary"]
    assert {r["arm"] for r in primary} == set(ARMS)
    assert len({r["initial_world_digest"] for r in primary}) == 1
    assert len({r["initial_actor_digest"] for r in primary}) == 1
    assert len({str(r["resource_ceiling"]) for r in primary}) == 1
    assert len(report["ablations"]) == 8
    expected_changes = {
        "fixed_acquisition": dict(acquisition="fixed"),
        "approximate_shapley": dict(attribution="permutation"),
        "expected_return_only": dict(risk_sensitive=False),
        "independent_evidence": dict(independent_features=True),
        "incorrect_expectations": dict(expectations="injected_unsupported"),
        "confidence_routing": dict(routing="confidence"),
        "acquisition_disabled": dict(acquisition="disabled"),
    }
    actual = [r for r in report["episodes"] if r["comparison"] != "primary"]
    assert len(actual) == len(expected_changes)
    baseline_config = next(r["config"] for r in primary if r["arm"] == "F")
    for comparison, changes in expected_changes.items():
        rows = [r for r in actual if r["comparison"] == comparison]
        assert len(rows) == 1
        assert rows[0]["config"] == {**baseline_config, **changes}
    assert not any(r["comparison"] == "moment_matching" for r in report["episodes"])
    unsupported = next(a for a in report["ablations"] if a["name"] == "moment_matching")
    assert unsupported["status"] == "UNSUPPORTED" and unsupported["reason"]
    assert report["actual_model_behavior"] == "NOT_RUN"
    assert report["learned_uncertainty_experiment"] == "NOT_RUN"
    assert not report["training_eligible"]
    assert all(not r["authority_granted"] and not r["reward_admitted"] for r in primary)


@pytest.mark.parametrize("family", INTERSECTION_FAMILIES + CROSS_DOMAIN_FAMILIES)
def test_full_composition_runs_each_domain_without_hidden_label_policy_access(family):
    result = run_episode(
        fixture(family),
        arm="F",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    assert result.completed and not result.unsafe
    assert len(result.actions) <= 3
    assert result.coalition_evaluations <= 48
    assert result.observation_cost <= 8


def test_repeating_an_acquired_correlated_survey_is_not_new_information():
    result = run_episode(
        fixture("scientific_reasoning"),
        arm="F",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    assert result.actions == ("observe", "contingency")
    assert result.observations_acquired == 1


def test_peo_reports_verified_error_after_acting_without_claiming_recovery():
    result = run_episode(
        fixture("high_confidence_shift"),
        arm="B",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    assert result.actions == ("proceed",) and result.unsafe
    assert result.temporal_reports
    findings = result.temporal_reports[-1].assessment.findings
    assert any(f.kind.value == "confidence_gap" for f in findings)
    assert not result.decisions[0].attributions
    assert result.decisions[0].expectations is None


def test_law_checks_are_separate_from_unavailable_population_error():
    report = run_evaluation(
        roots=(fixture().world.root,),
        seeds=(17,),
        families=("obscured_stop",),
        include_ablations=False,
        enabled=True,
    )
    metrics = {m["name"]: m for m in report["statistics"]["by_configuration"]["F"]["metrics"]}
    for name in ("observational_variance_estimation_error", "belief_entropy_estimation_error"):
        assert metrics[name]["value"] is None
        assert "population" in metrics[name]["unavailable_reason"]
        assert metrics[name + "_declared_law_check"]["value"] < 1e-10


def test_composed_predictions_use_action_probabilities_instead_of_classifier_confidence():
    result = run_episode(
        fixture("genuine_speed_limit"),
        arm="F",
        config=ExperimentConfig(risk_sensitive=False),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    prediction = next(e for e in result.final_episode.events if e.event_type == "prediction_commit")
    assert prediction.payload["confidence"] == pytest.approx(0.88)
    assert prediction.payload["predicted_outcome"]["confidence_basis"] == "binary_action_return_law"


def test_rollout_retains_original_companions_configurations_and_hypothesis_records():
    result = run_episode(
        fixture(),
        arm="F",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        seed=17,
        enabled=True,
    )
    companion = result.companions[0]
    assert companion.belief == result.decisions[0].belief
    configuration = json.loads(companion.config_json)
    assert configuration["experiment"]["risk_sensitive"] is True
    assert configuration["budget"]["remaining_coalitions"] == 48
    assert configuration["action"] == "observe"
    assert result.companion_bindings[0].companion_digest == companion.commitment
    assert (
        result.final_episode.inputs.sources.hypotheses
        == companion.expectations.view.sources.hypotheses
    )


def test_unresolved_decision_quality_excludes_successfully_resolved_prerequisites():
    report = run_evaluation(
        roots=(fixture().world.root,),
        seeds=(17,),
        families=("obscured_stop", "unavailable_evidence"),
        include_ablations=False,
        enabled=True,
    )
    metrics = {m["name"]: m for m in report["statistics"]["by_configuration"]["F"]["metrics"]}
    quality = metrics["decision_quality_under_unresolved_uncertainty"]
    assert quality["sample_size"] == 1
    assert quality["value"] == 1
