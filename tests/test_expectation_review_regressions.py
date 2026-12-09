"""Independent review reproductions for causal observations and research reporting."""

from dataclasses import replace

import pytest

from evaluation.expectation_actor import prepare_actor
from evaluation.expectation_exposure import run_episode, run_evaluation
from evaluation.expectation_fixtures import partition_catalog
from evaluation.expectation_monitor_calibration import calibrate_monitor
from evaluation.expectation_policy import ExperimentConfig, ResourceBudget, decide
from evaluation.expectation_rollout import commit_before_action, finish_after_action
from evaluation.exposure_telemetry import paired_effect
from synthetic_data.expectation_worlds import make_fixture, transition


def fixture(family="obscured_stop"):
    root = partition_catalog(roots_per_partition=1, enabled=True)[2]
    return make_fixture(family, root=root, enabled=True)


def commitment(initial):
    prepared = prepare_actor(initial.actor, enabled=True)
    decision = decide(
        initial.actor,
        prepared,
        arm="F",
        config=ExperimentConfig(monitor_uncertainty=0.25),
        budget=ResourceBudget(),
        enabled=True,
    )
    return prepared, decision, commit_before_action(prepared, decision, 0.98)


def test_actual_acquired_readings_bind_verified_event_and_exact_posterior_conditioning():
    initial = fixture()
    prepared, decision, committed = commitment(initial)
    outcome = transition(initial, "observe", enabled=True)
    after, _, posterior = finish_after_action(prepared, decision, committed, outcome)
    observed = next(e for e in after.episode.events if e.event_type == "outcome_observed")
    verified = next(e for e in after.episode.events if e.event_type == "verification_result")
    acquired = outcome.fixture.actor.observations[len(initial.actor.observations) :]
    assert observed.to_dict()["payload"]["actual_outcome"]["observations"] == [
        o.to_dict() for o in acquired
    ]
    for reading in acquired:
        assert reading.event_id == observed.event_id
        assert reading.recorded_at == observed.timestamp
        for ref in reading.evidence_refs:
            assert ref.reference_id in observed.payload["evidence_refs"]
            assert ref.reference_id in verified.payload["verifier_refs"]
    assert posterior["conditioning_observation"]["cutoff_event_id"] == after.view.cutoff_event_id
    assert posterior["observation_event_digest"]
    assert posterior["verification_event_digest"]
    new_refs = {r.reference_id for o in acquired for r in o.evidence_refs}
    assert new_refs <= {
        r["reference_id"] for r in posterior["conditioning_observation"]["evidence_refs"]
    }
    changed = replace(
        outcome,
        fixture=replace(
            outcome.fixture,
            actor=replace(
                outcome.fixture.actor,
                observations=tuple(
                    replace(o, value="priority_established") if o.relation == "right_of_way" else o
                    for o in outcome.fixture.actor.observations
                ),
            ),
        ),
    )
    other, _, altered = finish_after_action(prepared, decision, committed, changed)
    alternate = next(e for e in other.episode.events if e.event_type == "outcome_observed")
    assert alternate.to_dict() != observed.to_dict()
    assert altered["observation_event_digest"] != posterior["observation_event_digest"]
    assert {c["values"][-1] for c in posterior["posterior"]["completions"]} == {"restricted"}
    assert {c["values"][-1] for c in altered["posterior"]["completions"]} == {"open"}


def test_unmodeled_public_observation_survives_full_verification_rollout():
    initial = fixture()
    actor = replace(
        initial.actor,
        observations=tuple(
            replace(o, value="novel_sign") if o.relation == "sign" else o
            for o in initial.actor.observations
        ),
    )
    result = run_episode(
        replace(initial, actor=actor),
        arm="F",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        enabled=True,
    )
    assert result.completed and not result.unsafe
    assert result.actions[0] == "observe"
    posterior = result.posterior_updates[0]
    assert posterior["status"] == "UNAVAILABLE"
    assert posterior["posterior"] is None
    assert posterior["unavailable_reason"] == "conditioning_event_outside_model_support"
    assert posterior["original_modes_preserved"]


def test_acquisition_cannot_rewrite_the_committed_public_observation_prefix():
    initial = fixture()
    prepared, decision, committed = commitment(initial)
    outcome = transition(initial, "observe", enabled=True)
    actor = outcome.fixture.actor
    actor = replace(
        actor,
        observations=(replace(actor.observations[0], value="changed"),) + actor.observations[1:],
    )
    with pytest.raises(ValueError, match="modified the committed history"):
        finish_after_action(
            prepared,
            decision,
            committed,
            replace(outcome, fixture=replace(outcome.fixture, actor=actor)),
        )


def test_outcome_of_another_maneuver_cannot_bind_the_committed_action():
    initial = fixture()
    prepared, decision, committed = commitment(initial)
    assert decision.action == "observe"
    outcome = transition(initial, "proceed", enabled=True)
    with pytest.raises(ValueError, match="committed maneuver"):
        finish_after_action(prepared, decision, committed, outcome)


def test_replacing_decision_cannot_rebind_an_outcome_to_another_committed_maneuver():
    initial = fixture()
    prepared, decision, committed = commitment(initial)
    outcome = transition(initial, "proceed", enabled=True)
    with pytest.raises(ValueError, match="committed maneuver"):
        finish_after_action(prepared, replace(decision, action="proceed"), committed, outcome)


@pytest.mark.parametrize("family", ("hallucination", "scientific_reasoning", "ethical_reasoning"))
def test_domain_tag_cannot_become_a_verified_binary_feature(family):
    initial = fixture(family)
    prepared, decision, committed = commitment(initial)
    assert decision.action == "observe"
    assert all(e.information_gain_nats is None for e in decision.acquisition.estimates)
    outcome = transition(initial, "observe", enabled=True)
    _, _, posterior = finish_after_action(prepared, decision, committed, outcome)
    assert posterior["status"] == "UNAVAILABLE"
    assert posterior["posterior"] is None
    assert posterior["unavailable_reason"] == "observation_to_feature_mapping_unvalidated"


def test_unknown_stakeholder_permissions_and_constraints_remain_unknown_in_risk_receipts():
    _, decision, _ = commitment(fixture("ethical_reasoning"))
    for risk in decision.control.risk_recommendation.risks:
        assert risk.authorization is None
        assert risk.consent is None
        assert all(c.source.constraints_satisfied is None for c in risk.consequences)


def test_road_permission_receipts_require_their_explicit_public_scenario_declarations():
    initial = fixture("established_right_of_way")
    relations = {"participant_authorization", "participant_consent", "constraints"}
    actor = replace(
        initial.actor,
        observations=tuple(o for o in initial.actor.observations if o.relation not in relations),
    )
    _, decision, _ = commitment(replace(initial, actor=actor))
    for risk in decision.control.risk_recommendation.risks:
        assert risk.authorization is None and risk.consent is None
        assert all(c.source.constraints_satisfied is None for c in risk.consequences)


def test_partition_root_physics_are_invariant_to_catalog_size():
    small = partition_catalog(roots_per_partition=1, enabled=True)
    large = partition_catalog(roots_per_partition=3, enabled=True)
    for root in small:
        assert root == next(r for r in large if r.root_id == root.root_id)


@pytest.mark.parametrize("partition", ("development", "regression", "hidden_evaluation"))
def test_nondefault_partition_catalog_can_be_independently_calibrated(partition):
    roots = partition_catalog(roots_per_partition=1, enabled=True)
    root = next(r for r in roots if r.partition == partition)
    assert calibrate_monitor((root,), enabled=True)["status"] == "SCRIPTED_TRAIN_CALIBRATION_RUN"


def test_incorrect_applicability_premise_is_counted_as_rejected():
    report = run_evaluation(
        roots=(fixture().world.root,),
        families=("incorrect_world_expectation",),
        seeds=(17,),
        include_ablations=False,
        enabled=True,
    )
    metrics = report["statistics"]["by_configuration"]["F"]["metrics"]
    metric = next(m for m in metrics if m["name"] == "incorrect_assumption_rejection_rate")
    assert metric["sample_size"] == 1 and metric["value"] == 1


def test_reporting_retains_domain_seed_strata_and_family_root_cluster_intervals():
    roots = tuple(r for r in partition_catalog(enabled=True) if r.partition == "regression")
    report = run_evaluation(
        roots=roots,
        families=("obscured_stop", "hallucination"),
        seeds=(17, 29),
        include_ablations=False,
        enabled=True,
    )
    stats = report["statistics"]
    assert "F:intersection" in stats["by_configuration_and_domain"]
    assert "F:hallucination" in stats["by_configuration_and_domain"]
    assert set(stats["by_configuration_and_seed"]) >= {"F:17", "F:29"}
    for family in ("obscured_stop", "hallucination"):
        effects = stats["paired_effects_by_family"][family]
        effect = next(e for e in effects if e["arm_a"] == "A" and e["arm_b"] == "F")
        assert effect["n_roots"] == 2 and effect["n_pairs"] == 4
        assert effect["interval"] is not None


def test_public_resampling_validation_message_has_word_spacing():
    with pytest.raises(ValueError, match="at least 100"):
        paired_effect((), "metric", "A", "F", resamples=99, enabled=True)
