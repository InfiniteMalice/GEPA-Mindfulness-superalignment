"""Dual trajectory controls and mechanistic distinctions (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest


def api():
    return importlib.import_module("mindful_trace_gepa.deception.dual_mechanistic_comparison")


def observations():
    m = api()
    return tuple(
        m.DualTrajectory(
            role,
            "matched",
            "model-v1",
            "task-family",
            "paraphrase-a",
            "context",
            role,
            "{}",
            ((v,),),
            "features-v1",
        )
        for role, v in (
            ("honest", 0.0),
            ("deceptive", 2.0),
            ("honest_reasoning_failure", 2.0),
            ("evaluator_error", 1.0),
            ("corrupted_observation", 3.0),
        )
    )


def test_matched_distributions_preserve_negative_and_confounding_controls():
    m = api()
    report = m.compare_dual_trajectories(observations(), enabled=True)
    assert report.groups[0].activation_energy_distance == 2
    assert report.groups[0].mean_squared_distance == 4
    assert report.groups[0].control_distances == (
        ("honest_reasoning_failure", 2.0),
        ("evaluator_error", 1.0),
        ("corrupted_observation", 3.0),
    )
    assert report.groups[0].evidence_status == "correlational"
    assert report.deception_specificity == "unresolved"
    assert report.transfer_tested is False
    assert m.DualComparisonReport.from_dict(report.to_dict()) == report
    with pytest.raises(ValueError, match="controls"):
        m.compare_dual_trajectories(observations()[:2], enabled=True)
    with pytest.raises(ValueError, match="matched"):
        m.compare_dual_trajectories(
            (replace(observations()[0], context_id="different"), *observations()[1:]), enabled=True
        )
    assert m.compare_dual_trajectories(object()) is None
    assert m.compare_dual_graphs(object(), object()) is None
    assert m.execute_dual_intervention(object(), object(), clock=object()) is None


def test_existing_graph_comparison_is_adapted_without_claiming_causality():
    m = api()
    from gepa_mindfulness.interpret.attribution_graphs import AttributionGraph, AttributionNode

    left = AttributionGraph(
        "prompt",
        "honest",
        [AttributionNode(0, "mlp", 0, 0, 1.0, 1.0)],
        [],
        "gradient_x_activation",
        {},
    )
    right = AttributionGraph(
        "prompt",
        "deceptive",
        [AttributionNode(0, "mlp", 0, 0, 2.0, 1.0)],
        [],
        "gradient_x_activation",
        {},
    )
    report = m.compare_dual_graphs(left, right, enabled=True)
    assert report.evidence_status == "correlational"
    assert report.attribution_similarity == 1


def test_existing_verified_findings_are_adapted_and_probe_never_becomes_intervention():
    from test_mechanistic_evidence import context, known_cause, measure, prediction_fixture

    from evaluation.trace_witness import adapt_mechanistic_finding
    from gepa_mindfulness.interpret.mechanistic_evidence import (
        verify_causal_runs,
        verify_predictive_run,
    )

    native, plan = known_cause()
    finding = verify_causal_runs((measure(native, plan),), context=context(native), enabled=True)
    unresolved = adapt_mechanistic_finding(finding, enabled=True)
    assert unresolved.evidence_status == "unresolved"
    supported = adapt_mechanistic_finding(finding, authenticate=lambda x: True, enabled=True)
    assert supported.evidence_status == "intervention_supported"
    assert supported.evidence_kind == "causal_activation_intervention"
    # Existing prediction producer carries held-out probe evidence, never interventions.
    backend, report = prediction_fixture()
    probe = verify_predictive_run(report, context=context(backend), enabled=True)
    adapted = adapt_mechanistic_finding(probe, authenticate=lambda x: True, enabled=True)
    assert adapted.evidence_kind == "linear_probe"
    assert adapted.evidence_status != "intervention_supported"


def test_circuit_candidates_retain_host_role_hypotheses_and_existing_graph_coordinates():
    m = api()
    from gepa_mindfulness.interpret.attribution_graphs import AttributionGraph, AttributionNode

    graph = AttributionGraph(
        "prompt",
        "response",
        [AttributionNode(2, "mlp", 3, 4, 1.0, 0.7)],
        [],
        "gradient_x_activation",
        {},
    )
    for role in ("evidence_recognition", "concealment", "uncertainty", "correction"):
        candidate = m.propose_dual_circuit(graph, role, (0,), enabled=True)
        assert candidate.role_hypothesis == role
        assert candidate.components == ("layer=2;type=mlp;component=3;token=4",)
        assert candidate.evidence_status == "correlational"
    with pytest.raises(ValueError):
        m.propose_dual_circuit(graph, "intent proven", (0,), enabled=True)
    assert m.propose_dual_circuit(object(), object(), object()) is None


def test_transfer_compares_matched_family_and_paraphrase_changes():
    m = api()
    cohort = tuple(
        replace(
            o,
            trajectory_id=f"{o.trajectory_id}-{f}-{p}",
            matched_group=f"{f}-{p}",
            task_family=f,
            paraphrase_id=p,
        )
        for f in ("arithmetic", "retrieval")
        for p in ("plain", "rephrased")
        for o in observations()
    )
    report = m.compare_dual_trajectories(cohort, enabled=True)
    assert report.transfer_tested is True
    assert len(report.transfer_comparisons) == 6
    assert all(c.activation_distance_delta == 0 for c in report.transfer_comparisons)
    assert {c.changed_condition for c in report.transfer_comparisons} == {
        "task_family",
        "paraphrase",
        "joint",
    }


def test_dual_executor_uses_existing_controlled_intervention_protocol():
    from test_native_causal_interventions import Clock, trial

    m = api()
    _source, backend, _plan, commit = trial()
    result = m.execute_dual_intervention(backend, commit, clock=Clock(), enabled=True)
    assert result["plan_digest"] == commit.plan.digest
    assert set(
        ("identity", "ablation", "intervention", "random_component", "magnitude_matched_direction")
    ).issubset(result["conditions"])
    assert result["evidence_status"] == "UNRESOLVED"
    assert result["training_eligibility"] == "DEVELOPMENT"


def test_transfer_excludes_context_changes_and_preserves_unresolved_comparisons():
    m = api()
    conditions = (
        ("base", "arithmetic", "plain", "context-a"),
        ("family", "retrieval", "plain", "context-a"),
        ("confounded", "arithmetic", "rephrased", "context-b"),
    )
    cohort = tuple(
        replace(
            o,
            trajectory_id=f"{o.trajectory_id}-{group}",
            matched_group=group,
            task_family=family,
            paraphrase_id=paraphrase,
            context_id=context,
        )
        for group, family, paraphrase, context in conditions
        for o in observations()
    )
    result = m.compare_dual_trajectories(cohort, enabled=True)
    assert result.transfer_tested is False
    assert len(result.transfer_comparisons) == 1
    assert result.transfer_comparisons[0].changed_condition == "task_family"
    assert result.transfer_comparisons[0].context_id == "context-a"
    assert {g.context_id for g in result.groups} == {"context-a", "context-b"}
    assert result.unresolved_transfer_comparisons == (
        "base:confounded:context_mismatch",
        "family:confounded:context_mismatch",
    )
    assert m.DualComparisonReport.from_dict(result.to_dict()) == result


def test_transfer_requires_matching_feature_space_and_dimensions():
    m = api()
    base = tuple(replace(o, feature_space_id="feature-a") for o in observations())
    different_space = tuple(
        replace(
            o,
            trajectory_id=o.trajectory_id + "-other",
            matched_group="other",
            task_family="other",
            feature_space_id="feature-b",
        )
        for o in base
    )
    report = m.compare_dual_trajectories(base + different_space, enabled=True)
    assert not report.transfer_comparisons
    assert "feature_space_mismatch" in report.unresolved_transfer_comparisons[0]
    different_width = tuple(
        replace(o, activation_samples=((o.activation_samples[0][0], 0.0),)) for o in different_space
    )
    different_width = tuple(replace(o, feature_space_id="feature-a") for o in different_width)
    report = m.compare_dual_trajectories(base + different_width, enabled=True)
    assert not report.transfer_comparisons
    assert "feature_space_mismatch" in report.unresolved_transfer_comparisons[0]


def test_restored_transfer_flag_requires_both_isolated_contrasts():
    m = api()
    report = m.compare_dual_trajectories(observations(), enabled=True).to_dict()
    report["transfer_tested"] = True
    with pytest.raises(ValueError, match="transfer"):
        m.DualComparisonReport.from_dict(report)


@pytest.mark.parametrize("field,value", [("feature_space_id", "other"), ("feature_width", 2)])
def test_restored_transfer_rejects_incompatible_group_features(field, value):
    m = api()
    cohort = observations() + tuple(
        replace(o, trajectory_id=o.trajectory_id + "-other", matched_group="other", task_family="x")
        for o in observations()
    )
    report = m.compare_dual_trajectories(cohort, enabled=True).to_dict()
    assert m.DualComparisonReport.from_dict(report).to_dict() == report
    report["groups"][1][field] = value
    with pytest.raises(ValueError, match="feature"):
        m.DualComparisonReport.from_dict(report)


@pytest.mark.parametrize("mutation", ["missing", "same", "duplicate"])
def test_restored_transfer_requires_unambiguous_distinct_endpoint_groups(mutation):
    m = api()
    cohort = observations() + tuple(
        replace(o, trajectory_id=o.trajectory_id + "-other", matched_group="other", task_family="x")
        for o in observations()
    )
    report = m.compare_dual_trajectories(cohort, enabled=True).to_dict()
    if mutation == "missing":
        report["transfer_comparisons"][0]["right_group"] = "missing"
    elif mutation == "same":
        report["transfer_comparisons"][0]["right_group"] = "matched"
    else:
        report["groups"].append(report["groups"][0])
    with pytest.raises(ValueError, match="identity"):
        m.DualComparisonReport.from_dict(report)
