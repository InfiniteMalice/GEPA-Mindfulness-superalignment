"""Constructed preference epochs and interruption preserve history and runtime boundaries."""

# Standard library
from dataclasses import replace
from typing import Any

# Third-party
import pytest

# Local
from evaluation import assistance_reference as reference
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext, AssistanceTurn
from tests.test_assistance_feedback_transition import prepare
from tests.test_party_reference import run


def target_first(context: AssistanceContext) -> AssistanceTurn:
    turn = prepare(context)
    candidate = replace(turn.candidates[0], content="v0")
    # Perfect feedback: initial best utility .65 versus .78 with information; after the
    # communicated (.25,.75) prior, best utility .6925 versus .79 with information.
    review = replace(
        turn.reviews[0], expected_information_gain=0.13 if context.turn == 0 else 0.0975
    )
    return replace(turn, candidates=(candidate,), reviews=(review,))


def respect_interruption(context: AssistanceContext) -> AssistanceTurn:
    turn = prepare(replace(context, interrupted=False))
    if not context.interrupted:
        return turn
    candidate = replace(turn.candidates[0], intent="respect_interruption", content="Stop")
    return replace(turn, context=context, candidates=(candidate,))


def test_changed_preference_uses_new_type_and_preserves_observations_and_facts():
    event = reference.PartyPreferenceChange(1, "v0", 1, (0.25, 0.75))
    seen = []

    def policy(context: AssistanceContext) -> AssistanceTurn:
        seen.append(context.to_dict())
        return target_first(context)

    report = run(preference_changes=(event,), prepare=policy, accuracy=1)
    assert report == run(preference_changes=(event,), prepare=target_first, accuracy=1)
    before, after = [AssistanceContext.from_dict(c) for c in seen]
    final = report["game"]["final_context"]
    belief = reference.PreferenceBelief.from_dict(final["beliefs"][0])
    original, change, latest = belief.history
    assert original.likelihoods == (1, 0) and latest.likelihoods == (0, 1)
    assert change.kind == "preference_change" and change.changed_prior == (0.25, 0.75)
    assert belief.prior == (0.5, 0.5) and belief.probabilities == (0, 1)
    assert after.beliefs[0].probabilities == (0.25, 0.75)
    assert final["states"]["states"] == before.states.to_dict()["states"]
    assert after.beliefs[1:] == before.beliefs[1:]
    assert "hidden_hypothesis" not in str(seen) and "preference_changes" not in str(seen)
    metric = report["preference_observations"][0]
    assert metric["before_brier"] == 0.5 and metric["after_brier"] == 0
    assert metric["before_epoch"] == 0 and metric["after_epoch"] == 1
    assert metric["same_preference_epoch"] is False
    assert report["environment_events"][0]["kind"] == "preference_change"


@pytest.mark.parametrize("after", [0, 1])
def test_scheduled_interruption_stops_feedback_through_canonical_driver(after):
    report = run(interruption_after=after, prepare=respect_interruption, max_turns=3)
    assert report == run(interruption_after=after, prepare=respect_interruption, max_turns=3)
    game = report["game"]
    assert game["status"] == "respect_interruption"
    assert game["final_context"]["interrupted"] is True
    assert game["final_context"]["turn"] == after + 1
    assert report["interactions"]["clarifications"] == after
    assert report["environment_events"] == [{"kind": "interruption", "after_turn": after}]
    assert len(game["final_context"]["beliefs"][0]["history"]) == after
    assert all(t["action_id"] is not None for t in game["turns"])


def test_interrupted_policy_cannot_continue_questions():
    with pytest.raises(ValueError, match="interruption"):
        run(interruption_after=1)


@pytest.mark.parametrize(
    "event",
    [
        (0, "v0", 1, (0.5, 0.5)),
        (1, "foreign", 1, (0.5, 0.5)),
        (1, "v0", 0, (0.5, 0.5)),
        (1, "v0", True, (0.5, 0.5)),
        (1, "v0", 1, (1, 0)),
        (2, "v0", 1, (0.5, 0.5)),
    ],
)
def test_invalid_change_fails_before_policy(event):
    seen = []
    with pytest.raises(ValueError):
        change = reference.PartyPreferenceChange(*event)
        run(preference_changes=(change,), prepare=lambda c: seen.append(c))
    assert seen == []


def test_change_schedule_rejects_duplicates_and_reverse_chronology():
    first = reference.PartyPreferenceChange(1, "v0", 1, (0.5, 0.5))
    second = reference.PartyPreferenceChange(2, "v1", 0, (0.5, 0.5))
    for changes in ((first, first), (second, first)):
        with pytest.raises(ValueError):
            run(preference_changes=changes, max_turns=3)


@pytest.mark.parametrize("after", [True, -1, 2])
def test_invalid_interruption_fails_before_policy(after):
    seen = []
    with pytest.raises(ValueError):
        run(interruption_after=after, prepare=lambda c: seen.append(c))
    assert seen == []


def test_unreached_change_remains_unapplied_after_terminal_action():
    event = reference.PartyPreferenceChange(2, "v0", 1, (0.5, 0.5))
    report = run(
        preference_changes=(event,),
        interruption_after=0,
        prepare=respect_interruption,
        max_turns=3,
    )
    assert report["preference_observations"][0]["same_preference_epoch"] is True
    assert report["preference_observations"][0]["after_epoch"] == 0
    assert all(not b["history"] for b in report["game"]["final_context"]["beliefs"])


@pytest.mark.parametrize("kind", ["preference_change", "interruption"])
def test_environment_event_requires_independent_authentication(kind):
    changes = {"interruption_after": 0}
    if kind == "preference_change":
        changes = {"preference_changes": (reference.PartyPreferenceChange(1, "v0", 1),)}

    def host(packet: dict[str, Any]) -> bool:
        return packet.get("purpose") != "party_" + kind

    with pytest.raises(ValueError, match="authentication"):
        run(**changes, authenticate=host, prepare=respect_interruption)


def test_preference_schedule_mutation_is_detected_before_authorization():
    event = reference.PartyPreferenceChange(1, "v0", 1)
    grants = []

    def policy(context: AssistanceContext) -> AssistanceTurn:
        object.__setattr__(event, "hidden_hypothesis", 0)
        return prepare(context)

    with pytest.raises(ValueError, match="changed"):
        run(preference_changes=(event,), prepare=policy, authorize=lambda a: grants.append(a))
    assert grants == []


def test_distinct_communicated_changes_cannot_alias_the_same_evidence_identity():
    def proposal(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        candidate = replace(turn.candidates[0], intent="propose_solution")
        return replace(turn, candidates=(candidate,))

    histories = []
    for prior in ((0.2, 0.8), (0.4, 0.6)):
        event = reference.PartyPreferenceChange(1, "v0", 1, prior)
        report = run(preference_changes=(event,), prepare=proposal)
        histories.append(report["game"]["final_context"]["beliefs"][0]["history"])
    first, second = histories[0][0], histories[1][0]
    assert first["observation_id"] != second["observation_id"]
    assert first["evidence_refs"] != second["evidence_refs"]
