"""Public-only adapters compose existing owners; no evaluator world accepted here."""

from dataclasses import replace

import pytest

from evaluation.expectation_actor import prepare_actor, public_belief
from evaluation.expectation_fixtures import partition_catalog
from gepa_mindfulness.verification.expectation_monitoring import monitor_expectations
from gepa_mindfulness.verification.metacognitive_peo import monitor_recorded_episode
from synthetic_data.expectation_worlds import make_fixture


def actor(family="obscured_stop"):
    root = partition_catalog(roots_per_partition=1, seed=17, enabled=True)[2]
    return make_fixture(family, root=root, enabled=True).actor


def test_preparation_and_belief_are_default_off():
    assert prepare_actor(object()) is None
    assert public_belief(object(), object()) is None


def test_cold_start_is_a_real_context_checkpoint_with_protected_capture():
    original = actor()
    prepared = prepare_actor(original, enabled=True)
    assert prepared.episode.events[0].event_type == "reasoning_checkpoint"
    assert prepared.episode.events[0].payload["public_context"] == original.to_dict()
    assert prepared.view.sources == prepared.episode.inputs.sources
    monitor_recorded_episode(prepared.episode, enabled=True)
    report = monitor_expectations(prepared.view, enabled=True)
    assert report.findings[0].status.value == "observation_unavailable"
    assert not prepared.episode.inputs.answer_claim_ids
    bad_event = replace(prepared.episode.events[0], payload={"rewritten": True})
    with pytest.raises(ValueError):
        replace(prepared.episode, events=(bad_event,) + prepared.episode.events[1:])


def test_joint_population_is_public_only_and_preserves_hidden_modes():
    original = actor()
    prepared = prepare_actor(original, enabled=True)
    belief, observed = public_belief(original, prepared.view, enabled=True)
    assert belief.conditioning_method == "joint"
    assert len(belief.completions) > 2
    assert observed.features[-1].availability == "missing"
    assert all(c.values[-1] in {"open", "restricted"} for c in belief.completions)
    assert public_belief(
        type(original).from_dict(original.to_dict()), prepared.view, enabled=True
    ) == (belief, observed)


def test_revealing_a_feature_does_not_recondition_the_population_before_coalition_masking():
    from synthetic_data.expectation_worlds import reading

    initial = actor()
    revealed = replace(
        initial,
        observations=initial.observations
        + (reading("right_of_way", "priority_established", group="survey"),),
    )
    first, before = public_belief(initial, prepare_actor(initial, enabled=True).view, enabled=True)
    second, after = public_belief(
        revealed, prepare_actor(revealed, enabled=True).view, enabled=True
    )
    assert first.completions == second.completions
    assert before.features[-1].availability == "missing"
    assert after.features[-1].availability == "observed"
