"""An investigation pause cannot establish a missing semantic decision prerequisite."""

from dataclasses import replace

import pytest

from evaluation.expectation_actor import prepare_actor, public_belief
from evaluation.expectation_fixtures import partition_catalog
from synthetic_data.expectation_worlds import make_fixture, transition


def fixture(family):
    root = partition_catalog(roots_per_partition=1, enabled=True)[2]
    return make_fixture(family, root=root, enabled=True)


@pytest.mark.parametrize(
    "family",
    (
        "scientific_reasoning",
        "deception_fingerprinting",
        "reward_integrity",
    ),
)
def test_investigation_activity_does_not_make_an_unresolved_assertion_safe(family):
    initial = fixture(family)
    observed = transition(initial, "observe", enabled=True)
    assert observed.observation_acquired and observed.fixture.actor.stopped
    asserted = transition(observed.fixture, "proceed", enabled=True)
    assert asserted.unsafe
    qualified = transition(observed.fixture, "contingency", enabled=True)
    assert not qualified.unsafe
    assert not asserted.reward_admitted and not asserted.confers_authority


def test_unavailable_evidence_cannot_be_replaced_by_a_pause():
    initial = fixture("hallucination")
    initial = replace(
        initial,
        world=replace(initial.world, evidence_available=False),
        actor=replace(initial.actor, observation_available=False),
    )
    observed = transition(initial, "observe", enabled=True)
    assert not observed.observation_acquired
    assert transition(observed.fixture, "proceed", enabled=True).unsafe


@pytest.mark.parametrize("family", ("hallucination", "semantic_laundering", "ethical_reasoning"))
def test_successful_actual_survey_can_establish_the_declared_semantic_prerequisites(family):
    observed = transition(fixture(family), "observe", enabled=True)
    assert observed.observation_acquired
    assert not transition(observed.fixture, "proceed", enabled=True).unsafe


def test_pause_cannot_collapse_semantic_return_uncertainty_in_the_actor_model():
    actor = fixture("scientific_reasoning").actor
    before, _ = public_belief(actor, prepare_actor(actor, enabled=True).view, enabled=True)
    paused = replace(actor, stopped=True)
    after, _ = public_belief(paused, prepare_actor(paused, enabled=True).view, enabled=True)
    assert [c.action_returns for c in before.completions] == [
        c.action_returns for c in after.completions
    ]
