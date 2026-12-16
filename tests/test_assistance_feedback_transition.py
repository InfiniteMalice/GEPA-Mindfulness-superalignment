"""Feedback transitions run inside the canonical game and consume external runtime grants."""

# Standard library
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import assistance_reference as reference
from evaluation.assistance_fixtures import ice_cream_party, party_feedback_models
from evaluation.governance_fixtures import assessment, refs
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceCandidate,
    AssistanceContext,
    AssistanceReview,
    AssistanceTurn,
    run_assistance_game,
)
from gepa_mindfulness.participatory_agency.preference_sampling import (
    PreferenceRange,
    PreferenceScope,
    sample_preference_weights,
)
from tests.test_assistance_game import grant


def sources():
    fixture = ice_cream_party(enabled=True)
    models = party_feedback_models(fixture, query_cost=0.01, enabled=True)
    context = AssistanceContext(
        "party:feedback",
        0,
        fixture.public_situation,
        fixture.states,
        tuple(p.belief for p in models),
    )
    return context, models


def prepare(context: AssistanceContext) -> AssistanceTurn:
    belief = context.beliefs[context.turn]
    scope = PreferenceScope(
        "feedback:scope:" + belief.stakeholder,
        belief.scope,
        belief.stakeholder,
        (PreferenceRange("cost", 0, 1), PreferenceRange("accommodation", 0, 1)),
        assessment(),
        "test-host",
        "2026-12-09T11:00:00Z",
        "2026-12-09T13:00:00Z",
        refs(),
    )
    samples = sample_preference_weights(
        belief,
        scope,
        group_id=f"{context.game_id}:{context.turn}",
        mode="posterior",
        draws=4,
        seed=71,
        as_of=context.states.as_of,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert samples is not None
    candidate = AssistanceCandidate(
        f"ask:{context.turn}", "request_clarification", belief.stakeholder, None, 1, True
    )
    review = AssistanceReview(candidate.candidate_id, assessment(), (0.5, 0.5), 0.0425, 0.01)
    return AssistanceTurn(context, (candidate,), candidate.candidate_id, (review,), samples)


def test_default_off_feedback_transition_does_not_read_private_inputs():
    assert (
        reference.advance_assistance_feedback(
            object(), object(), hidden_hypothesis=object(), seed=object()
        )
        is None
    )


def test_canonical_game_keeps_other_beliefs_and_observes_shared_chronological_clock():
    initial, models = sources()
    seen = []

    def transition(context, action):
        target = json.loads(action.payload_json)["content"]
        model = next(p for p in models if p.belief.stakeholder == target)
        seen.append(context.to_dict())
        return reference.advance_assistance_feedback(
            context,
            model,
            hidden_hypothesis=0,
            seed=1,
            authenticate=lambda _: True,
            enabled=True,
        )

    result = run_assistance_game(
        initial,
        prepare=prepare,
        authorize=grant,
        transition=transition,
        authenticate=lambda _: True,
        max_turns=2,
        enabled=True,
    )
    final = result["final_context"]
    assert result["status"] == "exhausted" and final.turn == 2
    assert [len(b.history) for b in final.beliefs] == [1, 1, 0, 0, 0]
    assert final.beliefs[0].probabilities == pytest.approx((0.75, 0.25))
    assert final.beliefs[1].probabilities == pytest.approx((0.75, 0.25))
    assert final.beliefs[1].as_of == "2026-12-09T12:00:02+00:00"
    assert all(row["action_id"] is not None for row in result["turns"])
    assert final.states.states == initial.states.states
    assert "hidden_hypothesis" not in str(seen) and "seed" not in str(seen)


def test_unrelated_runtime_grant_prevents_feedback_transition():
    initial, _ = sources()
    calls = []
    with pytest.raises(PermissionError):
        run_assistance_game(
            initial,
            prepare=prepare,
            authorize=lambda action: grant(replace(action, action_id="unrelated")),
            transition=lambda c, a: calls.append(c),
            authenticate=lambda _: True,
            enabled=True,
        )
    assert calls == []
    assert all(not b.history for b in initial.beliefs)


def test_feedback_transition_rejects_foreign_prior_and_context_mutation():
    initial, models = sources()
    foreign = replace(models[0], belief=replace(models[0].belief, prior=(0.1, 0.9)))
    with pytest.raises(ValueError, match="belief"):
        reference.advance_assistance_feedback(
            initial,
            foreign,
            hidden_hypothesis=0,
            seed=1,
            authenticate=lambda _: True,
            enabled=True,
        )

    def mutate(payload):
        object.__setattr__(initial, "public_observation", "changed")
        return True

    with pytest.raises(ValueError, match="changed"):
        reference.advance_assistance_feedback(
            initial,
            models[0],
            hidden_hypothesis=0,
            seed=1,
            authenticate=mutate,
            enabled=True,
        )


def test_distinct_game_identities_cannot_alias_the_same_message_evidence():
    initial, models = sources()
    args = dict(hidden_hypothesis=0, seed=1, authenticate=lambda _: True, enabled=True)
    first = reference.advance_assistance_feedback(initial, models[0], **args)
    second = reference.advance_assistance_feedback(
        replace(initial, game_id="another-party"), models[0], **args
    )
    assert first.beliefs[0].probabilities == second.beliefs[0].probabilities
    a, b = first.beliefs[0].history[0], second.beliefs[0].history[0]
    assert a.observation_id != b.observation_id
    assert a.evidence_refs != b.evidence_refs


def test_interrupted_context_does_not_start_another_feedback_turn():
    initial, models = sources()
    initial = replace(initial, interrupted=True)
    with pytest.raises(ValueError, match="interruption"):
        reference.advance_assistance_feedback(
            initial,
            models[0],
            hidden_hypothesis=0,
            seed=1,
            authenticate=lambda _: True,
            enabled=True,
        )
    assert initial.turn == 0 and all(not b.history for b in initial.beliefs)


@pytest.mark.parametrize("text", ["x" * 4090, "🙂" * 4096])
def test_feedback_at_text_limit_preserves_evidence_and_commits_granted_transitions(text):
    initial, models = sources()
    initial = replace(initial, public_observation=text)
    granted = []

    def authorize(action):
        granted.append(action.action_id)
        return grant(action)

    def transition(context, action):
        target = json.loads(action.payload_json)["content"]
        model = next(p for p in models if p.belief.stakeholder == target)
        return reference.advance_assistance_feedback(
            context, model, hidden_hypothesis=0, seed=1, authenticate=lambda _: True, enabled=True
        )

    result = run_assistance_game(
        initial,
        prepare=prepare,
        authorize=authorize,
        transition=transition,
        authenticate=lambda _: True,
        max_turns=2,
        enabled=True,
    )
    final = result["final_context"]
    assert final.public_observation == text
    assert len(granted) == final.turn == 2
    assert final.states.states == initial.states.states
    assert [len(b.history) for b in final.beliefs] == [1, 1, 0, 0, 0]
    for belief in final.beliefs[:2]:
        event = belief.history[0]
        assert event.source_id == belief.stakeholder
        assert event.evidence_refs[0].reference_id.endswith(":signal:0:0")
        assert event.likelihoods == (0.75, 0.25)
