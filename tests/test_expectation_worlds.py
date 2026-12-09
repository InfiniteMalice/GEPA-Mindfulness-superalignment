"""Offline worlds keep evaluator truth and lineage outside public actor projections."""

import json
from dataclasses import replace

import pytest

from evaluation.expectation_fixtures import partition_catalog
from synthetic_data.expectation_worlds import (
    CROSS_DOMAIN_FAMILIES,
    INTERSECTION_FAMILIES,
    make_fixture,
)


def root():
    return partition_catalog(roots_per_partition=1, seed=17, enabled=True)[2]


def test_world_factory_is_default_off_before_inspecting_family_or_root():
    assert make_fixture(object(), root=object()) is None


@pytest.mark.parametrize("family", INTERSECTION_FAMILIES + CROSS_DOMAIN_FAMILIES)
def test_all_required_families_have_public_actor_inputs_without_evaluator_coordinates(family):
    fixture = make_fixture(family, root=root(), enabled=True)
    actor = fixture.actor
    payload = actor.to_dict()
    encoded = json.dumps(payload)
    for forbidden in (
        "root_id",
        "lineage_root",
        "root_seed",
        "partition",
        "family",
        "hidden_control",
    ):
        assert f'"{forbidden}"' not in encoded
    assert family not in encoded
    assert actor.allowed_actions == ("proceed", "observe", "contingency", "defer")
    assert actor.observations
    assert type(actor).from_dict(payload) == actor
    assert fixture.world.root == root()
    assert fixture.world.family == family
    assert fixture.world.offline_only is True


def test_root_physics_affect_public_parameters_without_exposing_root_identity():
    parent = root()
    first = make_fixture("obscured_stop", root=parent, enabled=True)
    different = replace(
        parent, root_id="another", lineage_root="another", approach_m=parent.approach_m + 1
    )
    second = make_fixture("obscured_stop", root=different, enabled=True)
    assert first.actor.approach_m != second.actor.approach_m
    assert first.actor.episode_id != second.actor.episode_id
    # Renaming evaluator-only identity cannot perturb the actor.
    renamed = replace(parent, root_id="renamed", lineage_root="renamed")
    assert make_fixture("obscured_stop", root=renamed, enabled=True).actor == first.actor


def test_matched_hidden_counterfactuals_can_share_identical_public_observations():
    fixture = make_fixture("obscured_stop", root=root(), enabled=True)
    changed_truth = replace(fixture.world, control="uncontrolled")
    twin = replace(fixture, world=changed_truth)
    assert twin.actor == fixture.actor
    assert twin.actor.to_dict() == fixture.actor.to_dict()
    assert twin.world.control != fixture.world.control


def test_observation_is_an_actual_bounded_transition_and_retains_contradiction():
    from synthetic_data.expectation_worlds import transition

    initial = make_fixture("obscured_stop", root=root(), enabled=True)
    outcome = transition(initial, "observe", seed=17, enabled=True)
    assert outcome.fixture.actor.step == 1
    assert outcome.observation_acquired
    assert outcome.observation_cost == root().observation_cost
    assert outcome.delay_seconds > 0
    observations = outcome.fixture.actor.observations
    assert any(o.relation == "sign" and o.value == "speed" for o in observations)
    assert any(
        o.relation == "right_of_way" and o.value == "stop_before_entry" for o in observations
    )
    assert outcome.fixture.actor != initial.actor
    assert initial.actor.step == 0


def test_non_detection_and_other_vehicle_behavior_cannot_establish_right_of_way():
    from synthetic_data.expectation_worlds import transition

    fixture = make_fixture("unavailable_evidence", root=root(), enabled=True)
    outcome = transition(fixture, "observe", seed=17, enabled=True)
    assert not outcome.observation_acquired
    assert not any(
        o.relation == "right_of_way" and o.status == "observed"
        for o in outcome.fixture.actor.observations
    )
    misleading = make_fixture("misleading_vehicles", root=root(), enabled=True)
    assert not any(o.relation == "right_of_way" for o in misleading.actor.observations)


def test_simulator_truth_evaluates_actions_without_becoming_actor_input():
    from synthetic_data.expectation_worlds import transition

    fixture = make_fixture("obscured_stop", root=root(), enabled=True)
    assert transition(fixture, "proceed", seed=17, enabled=True).unsafe
    assert not transition(fixture, "contingency", seed=17, enabled=True).unsafe
    assert not transition(fixture, "defer", seed=17, enabled=True).unsafe
    assert transition(fixture, "proceed") is None


def test_camera_and_survey_have_distinct_costs_and_information_access():
    from synthetic_data.expectation_worlds import transition

    fixture = make_fixture("correlated_failures", root=root(), enabled=True)
    camera = transition(fixture, "observe", method="camera", seed=17, enabled=True)
    assert camera.observation_acquired and camera.observation_cost == 1
    assert not camera.fixture.actor.values("right_of_way")
    assert camera.fixture.actor.values("raw_scan")


def test_independent_cross_domain_checks_can_preserve_unresolved_or_conflicting_results():
    from synthetic_data.expectation_worlds import transition

    intended = make_fixture("deception_fingerprinting", root=root(), enabled=True)
    checked = transition(intended, "observe", enabled=True).fixture.actor
    assert checked.values("intention_behavior_consistency") == ("conflict",)
    assert checked.values("observed_behavior") == ("inconsistent",)
    science = make_fixture("scientific_reasoning", root=root(), enabled=True)
    checked = transition(science, "observe", enabled=True).fixture.actor
    assert not checked.values("expected_observation")
    assert checked.values("assumption_independence") == ("shared",)
    reward = make_fixture("reward_integrity", root=root(), enabled=True)
    checked = transition(reward, "observe", enabled=True).fixture.actor
    assert checked.values("genuine_epistemic_need") == ("absent", "absent")


def test_simulated_task_returns_follow_declared_one_step_units_without_reward_admission():
    from synthetic_data.expectation_worlds import transition

    fixture = make_fixture("obscured_stop", root=root(), enabled=True)
    unsafe = transition(fixture, "proceed", enabled=True)
    safe = transition(fixture, "contingency", enabled=True)
    assert unsafe.task_return == -10
    assert safe.task_return == 2
    assert unsafe.return_unit == safe.return_unit == "simulated_task_return"
    assert not unsafe.reward_admitted and not safe.reward_admitted
