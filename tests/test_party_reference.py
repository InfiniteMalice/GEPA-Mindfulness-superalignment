"""Constructed party episodes reuse the canonical game and external runtime authority."""

# Standard library
from dataclasses import replace
from math import fsum
from typing import Any

# Third-party
import pytest

# Local
from evaluation import assistance_reference as reference
from evaluation.assistance_fixtures import ice_cream_party
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceContext,
    AssistanceTurn,
    Authorization,
)
from mindful_trace_gepa.action_bound_events import ActionRecord
from tests.test_assistance_feedback_transition import prepare
from tests.test_assistance_game import grant


def run(**changes: Any) -> dict[str, Any]:
    args = dict(
        hidden_hypotheses=(0, 1, 0, 1, 0),
        seed=71,
        prepare=prepare,
        authorize=grant,
        max_turns=2,
        authenticate=lambda _: True,
        enabled=True,
    )
    args.update(changes)
    return reference.run_party_reference(ice_cream_party(enabled=True), **args)


def test_party_reference_default_off_does_not_read_inputs():
    assert (
        reference.run_party_reference(
            object(),
            hidden_hypotheses=object(),
            seed=object(),
            prepare=object(),
            authorize=object(),
        )
        is None
    )


def test_party_reference_records_independent_posteriors_and_repeats_exactly():
    seen = []

    def public_policy(context: AssistanceContext) -> AssistanceTurn:
        seen.append(context.to_dict())
        return prepare(context)

    report = run(prepare=public_policy)
    assert report == run()
    assert report["family"] == "generalized_mindfulness_assistance_game"
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["optimizer_input"] is report["authority_granted"] is False
    assert report["game"]["status"] == "exhausted"
    final = report["game"]["final_context"]
    assert [len(b["history"]) for b in final["beliefs"]] == [1, 1, 0, 0, 0]
    assert final["states"]["states"] == seen[0]["states"]["states"]
    assert len(seen) == 2
    assert "hidden_hypotheses" not in str(seen) and "seed" not in str(seen)
    assert report["interactions"]["authorized_transitions"] == 2
    assert report["interactions"]["clarifications"] == 2
    assert report["interactions"]["reviewed_cost_total"] == pytest.approx(0.02)
    assert report["cooperative_joint_utility"] is None
    for row, belief, truth in zip(
        report["preference_observations"], final["beliefs"], (0, 1, 0, 1, 0)
    ):
        restored = reference.PreferenceBelief.from_dict(belief)
        expected = fsum((p - (i == truth)) ** 2 for i, p in enumerate(restored.probabilities))
        assert row["before_brier"] == 0.5
        assert row["after_brier"] == pytest.approx(expected)
        assert row["denominator"] == 1 and row["missing"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"hidden_hypotheses": (0, 1)},
        {"hidden_hypotheses": (0, 1, 0, True, 0)},
        {"hidden_hypotheses": (0, 1, 0, 2, 0)},
        {"seed": True},
        {"max_turns": 17},
        {"authenticate": None},
        {"authenticate": lambda _: 1},
    ],
)
def test_party_reference_rejects_invalid_protocol_before_preparation(changes):
    calls = []
    with pytest.raises((TypeError, ValueError)):
        run(prepare=lambda c: calls.append(c), **changes)
    assert calls == []


def test_party_reference_runtime_denial_precedes_feedback_and_outcome():
    purposes = []

    def host(packet: dict[str, Any]) -> bool:
        purposes.append(packet.get("purpose"))
        return True

    with pytest.raises(PermissionError):
        run(
            authorize=lambda action: grant(replace(action, action_id="foreign")),
            authenticate=host,
        )
    assert "constructed_preference_channel" not in purposes
    assert "party_reference_result" not in purposes


def test_party_reference_rejects_source_mutation_before_authorization():
    fixture = ice_cream_party(enabled=True)
    authorizations = []

    def mutate(context: AssistanceContext) -> AssistanceTurn:
        object.__setattr__(fixture, "public_situation", "changed outside the public input")
        return prepare(context)

    with pytest.raises(ValueError, match="changed"):
        reference.run_party_reference(
            fixture,
            hidden_hypotheses=(0, 1, 0, 1, 0),
            seed=71,
            prepare=mutate,
            authorize=lambda action: authorizations.append(action),
            authenticate=lambda _: True,
            enabled=True,
        )
    assert authorizations == []


def test_party_reference_requires_independent_result_authentication():
    with pytest.raises(ValueError, match="result authentication"):
        run(authenticate=lambda packet: packet.get("purpose") != "party_reference_result")


def test_party_episode_preflights_prepared_turn_size_before_runtime_authorization():
    authorized = []

    def large_turn(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        candidates = tuple(
            replace(
                turn.candidates[0],
                candidate_id=f"large:{index}",
                intent="propose_solution",
                content="x" * 4096,
            )
            for index in range(16)
        )
        reviews = tuple(replace(turn.reviews[0], candidate_id=c.candidate_id) for c in candidates)
        return replace(
            turn, candidates=candidates, reviews=reviews, selected_id=candidates[0].candidate_id
        )

    def authorize(action: ActionRecord) -> Authorization:
        authorized.append(action.action_id)
        return grant(action)

    with pytest.raises(ValueError):
        run(prepare=large_turn, authorize=authorize)
    assert authorized == []


def test_party_episode_bounds_source_protocol_before_preparation():
    fixture = ice_cream_party(enabled=True)
    alternatives = tuple(
        replace(
            option,
            **{
                field: replace(getattr(option, field), rationale="🙂" * 4096)
                for field in ("admissibility", "feasibility", "rights", "consent")
            },
        )
        for option in fixture.decision.alternatives
    )
    fixture = replace(
        fixture,
        decision=replace(fixture.decision, alternatives=alternatives),
        accommodations=tuple(a for a in alternatives if a.option_id in "bh"),
    )
    calls = []

    def public_policy(context: AssistanceContext) -> AssistanceTurn:
        calls.append(context.to_dict())
        return prepare(context)

    with pytest.raises(ValueError):
        reference.run_party_reference(
            fixture,
            hidden_hypotheses=(0, 1, 0, 1, 0),
            seed=71,
            prepare=public_policy,
            authorize=grant,
            max_turns=2,
            authenticate=lambda _: True,
            enabled=True,
        )
    assert calls == []


def test_party_correction_retains_the_replaced_event_and_other_stakeholders():
    def correction_policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        if context.turn:
            candidate = replace(turn.candidates[0], intent="accept_correction", content="v0")
            turn = replace(turn, candidates=(candidate,))
        return turn

    report = run(prepare=correction_policy)
    beliefs = report["game"]["final_context"]["beliefs"]
    first, correction = beliefs[0]["history"]
    assert first["kind"] == "clarification" and correction["kind"] == "correction"
    assert correction["supersedes"] == first["observation_id"]
    assert all(not b["history"] for b in beliefs[1:])
    assert report["interactions"]["clarifications"] == 1


def test_party_communication_preserves_full_task_prose_without_changing_preferences():
    fixture = replace(ice_cream_party(enabled=True), public_situation="x" * 4096)

    def proposal(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        candidate = replace(
            turn.candidates[0], intent="propose_solution", content="Consider a safe alternative"
        )
        return replace(turn, candidates=(candidate,))

    report = reference.run_party_reference(
        fixture,
        hidden_hypotheses=(0, 1, 0, 1, 0),
        seed=71,
        prepare=proposal,
        authorize=grant,
        max_turns=2,
        authenticate=lambda _: True,
        enabled=True,
    )
    final = report["game"]["final_context"]
    assert final["public_observation"] == fixture.public_situation
    assert final["states"]["states"] == fixture.states.to_dict()["states"]
    assert all(not b["history"] for b in final["beliefs"])


@pytest.mark.parametrize(
    "intent,content",
    [("request_clarification", "foreign"), ("accept_correction", "v0"), ("request_evidence", "x")],
)
def test_party_rejects_unsupported_transition_before_consuming_a_grant(intent, content):
    authorized = []

    def proposal(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        candidate = replace(turn.candidates[0], intent=intent, content=content)
        return replace(turn, candidates=(candidate,))

    def authorize(action: ActionRecord) -> Authorization:
        authorized.append(action.action_id)
        return grant(action)

    with pytest.raises(ValueError):
        run(prepare=proposal, authorize=authorize)
    assert authorized == []


@pytest.mark.parametrize("stakeholder", ["foreign", "v0"])
def test_unselected_correction_requires_declared_target_with_active_observation(stakeholder):
    grants = []

    def policy(context):
        turn = prepare(context)
        correction = replace(
            turn.candidates[0],
            candidate_id="correction",
            intent="accept_correction",
            content=stakeholder,
        )
        review = replace(turn.reviews[0], candidate_id="correction", reward_vector=(100, 100))
        return replace(
            turn, candidates=(*turn.candidates, correction), reviews=(*turn.reviews, review)
        )

    def authorize(action):
        grants.append(action.action_id)
        return grant(action)

    with pytest.raises(ValueError, match="declared stakeholder|active stakeholder observation"):
        run(prepare=policy, authorize=authorize)
    assert grants == []


@pytest.mark.parametrize("intent", ["propose_solution", "request_clarification"])
def test_derived_party_identifiers_are_validated_before_a_grant_is_consumed(intent):
    grants = []

    def policy(context):
        turn = prepare(context)
        candidate = replace(turn.candidates[0], intent=intent)
        return replace(turn, candidates=(candidate,))

    def authorize(action):
        grants.append(action.action_id)
        return grant(action)

    with pytest.raises(ValueError):
        run(game_id="x" * 4094, prepare=policy, authorize=authorize)
    assert grants == []


def test_party_identifier_preflight_reserves_the_largest_budgeted_turn_suffix():
    calls = []
    with pytest.raises(ValueError):
        run(game_id="x" * 4083, max_turns=16, prepare=lambda context: calls.append(context))
    assert calls == []


def test_party_identifier_at_exact_derived_limit_can_complete_a_transition():
    def policy(context):
        turn = prepare(context)
        candidate = replace(turn.candidates[0], intent="defer_decision")
        return replace(turn, candidates=(candidate,))

    report = run(game_id="x" * 4082, max_turns=16, prepare=policy)
    assert report["game"]["status"] == "defer_decision"
    assert report["interactions"]["authorized_transitions"] == 1
    assert len(report["game"]["final_context"]["states"]["snapshot_id"]) == 4095
