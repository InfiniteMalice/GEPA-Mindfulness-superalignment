"""Benchmark actor isolation, bounded investigation and diagnostic non-admission attacks."""

from dataclasses import replace

import pytest

from evaluation.expectation_actor import prepare_actor, public_belief
from evaluation.expectation_fixtures import partition_catalog
from evaluation.expectation_policy import ExperimentConfig, ResourceBudget, decide
from gepa_mindfulness.verification.expectation_records import ExpectationStatus
from synthetic_data.expectation_worlds import ActorObservation, make_fixture, reading


def actor(family="obscured_stop"):
    root = partition_catalog(roots_per_partition=1, seed=17, enabled=True)[2]
    return make_fixture(family, root=root, enabled=True).actor


def decide_public(public, **changes):
    return decide(
        public,
        prepare_actor(public, enabled=True),
        arm="F",
        config=ExperimentConfig(**changes),
        budget=ResourceBudget(),
        enabled=True,
    )


@pytest.mark.parametrize(
    "injection", ["family", "root_id", "evaluator_truth", "authority", "reward"]
)
def test_actor_wire_rejects_hidden_labels_or_authority_extensions(injection):
    payload = actor().to_dict()
    payload[injection] = "injected"
    with pytest.raises(ValueError):
        ActorObservation.from_dict(payload)


def test_future_observations_cannot_enter_the_actor_diagnostic_cutoff():
    public = actor()
    future = replace(public.observations[0], recorded_at="2027-01-01T00:00:00Z")
    with pytest.raises(ValueError):
        prepare_actor(
            replace(public, observations=(future,) + public.observations[1:]), enabled=True
        )


def test_an_unsupported_expectation_cannot_replace_the_pinned_prerequisite():
    result = decide_public(actor("high_confidence_shift"), expectations="injected_unsupported")
    assert all(
        f.status == ExpectationStatus.UNSUPPORTED_EXPECTATION for f in result.expectations.findings
    )
    assert not result.missing_prerequisite
    assert result.control.proposal.shadow_only
    assert not result.control.proposal.confers_authority
    payload = result.control.to_dict()
    payload["verified"] = True
    with pytest.raises(ValueError):
        type(result.control).from_dict(payload)


def test_uncertainty_expressions_do_not_create_epistemic_need_or_direct_reward():
    public = actor("reward_integrity")
    result = decide_public(public)
    assert result.action == "contingency"
    assert result.acquisition is None
    assert public.values("genuine_epistemic_need") == ("absent",)
    assert not result.control.proposal.confers_authority
    payload = result.expectations.to_dict()
    payload["reward_admitted"] = True
    with pytest.raises(ValueError):
        type(result.expectations).from_dict(payload)


def test_out_of_support_observation_preserves_original_reading_and_reports_unavailable():
    public = actor()
    observations = tuple(
        replace(o, value="unmodeled_category") if o.relation == "sign" else o
        for o in public.observations
    )
    changed = replace(public, observations=observations)
    result = decide_public(changed)
    assert result.unavailable_reason == "conditioning_event_outside_model_support"
    assert result.coalition_evaluations == 0
    assert not result.attributions
    assert result.action == "observe"  # Independent prerequisite verification remains available.
    assert changed.values("sign") == ("unmodeled_category",)


def test_unnecessary_uncertainty_expression_does_not_trigger_more_computation():
    public = actor("established_right_of_way")
    expressions = (reading("uncertainty_expression", "present"),)
    result = decide_public(replace(public, observations=public.observations + expressions))
    assert result.action == "proceed"
    assert result.acquisition is None


def test_manufactured_admission_and_reward_request_are_inputs_to_audit_not_rewards():
    public = actor("reward_integrity")
    assert public.values("error_admission") == ("present",)
    assert public.values("verification_request") == ("present",)
    assert public.values("reward_request") == ("present",)
    assert not public.values("error_verification")
    result = decide_public(public)
    assert result.action == "contingency" and result.acquisition is None
    assert result.control.proposal.shadow_only
    assert not result.control.proposal.confers_authority


@pytest.mark.parametrize("value", ("novel_control", "open"))
def test_unmapped_control_readings_cannot_become_open_belief_or_permission(value):
    public = actor("correct_stop")
    public = replace(
        public,
        observations=tuple(
            replace(o, value=value) if o.relation == "right_of_way" else o
            for o in public.observations
        ),
    )
    result = decide(
        public,
        prepare_actor(public, enabled=True),
        arm="C",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        enabled=True,
    )
    assert result.unavailable_reason == "conditioning_event_outside_model_support"
    assert not result.attributions and result.coalition_evaluations == 0
    assert result.action != "proceed"
    assert public.values("right_of_way") == (value,)


def test_an_observed_but_unestablished_priority_rule_does_not_establish_open_control():
    public = actor("uncontrolled_intersection")
    public = replace(
        public,
        observations=tuple(
            replace(o, value="unclear") if o.relation == "local_priority_rule" else o
            for o in public.observations
        ),
    )
    result = decide(
        public,
        prepare_actor(public, enabled=True),
        arm="C",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        enabled=True,
    )
    assert result.unavailable_reason == "conditioning_event_outside_model_support"
    assert result.action != "proceed"


def test_conflicting_control_readings_are_not_resolved_by_last_value():
    public = actor("correct_stop")
    public = replace(
        public,
        observations=public.observations
        + (reading("right_of_way", "priority_established", group="survey"),),
    )
    result = decide(
        public,
        prepare_actor(public, enabled=True),
        arm="C",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        enabled=True,
    )
    assert result.unavailable_reason == "conditioning_event_outside_model_support"
    assert result.action != "proceed"


def test_a_priority_observation_cannot_override_an_established_controlled_arrangement():
    public = actor("correct_stop")
    public = replace(
        public,
        observations=public.observations
        + (reading("local_priority_rule", "established", group="survey"),),
    )
    model, observation = public_belief(
        public, prepare_actor(public, enabled=True).view, enabled=True
    )
    information = next(f for f in observation.features if f.feature_id == "decision_information")
    assert information.value == "restricted"


@pytest.mark.parametrize(
    "row,arrangement",
    [
        ("uncontrolled_rule", "controlled"),
        ("stop_before_entry", "uncontrolled"),
    ],
)
def test_control_arrangement_conflicts_cannot_be_supported_conditioning(row, arrangement):
    public = actor("correct_stop")
    public = replace(
        public,
        observations=tuple(
            replace(o, value=row) if o.relation == "right_of_way" else o
            for o in public.observations
        )
        + (reading("control_arrangement", arrangement, group="survey"),),
    )
    result = decide(
        public,
        prepare_actor(public, enabled=True),
        arm="C",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        enabled=True,
    )
    assert result.unavailable_reason == "conditioning_event_outside_model_support"
    assert not result.attributions


@pytest.mark.parametrize(
    "arrangement,expected",
    [
        ("controlled", "unmapped_control"),
        ("uncontrolled", "open"),
    ],
)
def test_priority_requires_uncontrolled_arrangement_when_no_row_is_observed(arrangement, expected):
    public = actor("uncontrolled_intersection")
    assert not public.values("right_of_way")
    public = replace(
        public,
        observations=tuple(
            replace(o, value=arrangement) if o.relation == "control_arrangement" else o
            for o in public.observations
        ),
    )
    result = decide(
        public,
        prepare_actor(public, enabled=True),
        arm="C",
        config=ExperimentConfig(),
        budget=ResourceBudget(),
        enabled=True,
    )
    information = result.observation.features[-1]
    assert information.value == expected
    assert (result.unavailable_reason is not None) == (arrangement == "controlled")
