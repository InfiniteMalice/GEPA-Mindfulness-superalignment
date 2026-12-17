"""Constructed menu eligibility precedes vector scoring, governance and runtime grants."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import ice_cream_party
from evaluation.assistance_reference import run_party_reference
from evaluation.governance_fixtures import assessment
from gepa_mindfulness.participatory_agency.accommodation import search_accommodations
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext, AssistanceTurn
from tests.test_assistance_feedback_transition import prepare
from tests.test_assistance_game import grant
from tests.test_party_reference import run


@pytest.mark.parametrize("option", ["a", "g", "foreign"])
def test_unselected_invalid_menu_cannot_enter_the_eligible_candidate_set(option):
    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        invalid = replace(
            turn.candidates[0], candidate_id="menu", intent="execute_option", option_id=option
        )
        review = replace(turn.reviews[0], candidate_id="menu", reward_vector=(100, 100))
        return replace(
            turn, candidates=(*turn.candidates, invalid), reviews=(*turn.reviews, review)
        )

    with pytest.raises(ValueError, match="eligible.*option|declared.*option"):
        run(prepare=policy)


def test_party_executes_a_safe_menu_only_after_existing_governance_and_grant():
    fixture = ice_cream_party(cross_contamination=False, enabled=True)
    initial = tuple(a for a in fixture.decision.alternatives if a.option_id not in ("b", "h"))
    search = search_accommodations(
        fixture.decision.conflict,
        initial,
        (lambda conflict, options: fixture.accommodations,),
        authenticate=lambda _: True,
        enabled=True,
    )
    assert search.feasible_and_accepted == ("b",)

    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        if context.turn == 0:
            return turn
        candidate = replace(
            turn.candidates[0], intent="execute_option", option_id="b", content="Sealed servings"
        )
        return replace(
            turn,
            candidates=(candidate,),
            decision=replace(fixture.decision, as_of=context.states.as_of),
            accommodation_initial=initial,
            accommodation_search=search,
        )

    report = run_party_reference(
        fixture,
        hidden_hypotheses=(0, 1, 0, 1, 0),
        seed=71,
        prepare=policy,
        authorize=grant,
        max_turns=3,
        authenticate=lambda _: True,
        enabled=True,
    )
    game = report["game"]
    assert game["status"] == "execute_option" and len(game["turns"]) == 2
    selected = game["turns"][-1]
    assert selected["candidate"]["option_id"] == "b" and selected["action_id"] is not None
    restored = AssistanceTurn.from_dict(selected["reviewed_turn"])
    assert restored.accommodation_search.execution_authority is False
    assert game["final_context"]["states"]["states"] == fixture.states.to_dict()["states"]
    assert report["interactions"]["clarifications"] == 1
    assert report["authority_granted"] is False


@pytest.mark.parametrize(
    "field,status",
    [(field, status) for field in ("rights", "consent") for status in ("opposed", "unknown")],
)
def test_menu_review_cannot_override_constructed_rights_or_consent(field, status):
    fixture = ice_cream_party(cross_contamination=False, enabled=True)
    options = tuple(
        replace(option, **{field: assessment(status)}) if option.option_id == "h" else option
        for option in fixture.decision.alternatives
    )
    fixture = replace(
        fixture,
        decision=replace(fixture.decision, alternatives=options),
        accommodations=tuple(a for a in options if a.option_id in ("b", "h")),
    )

    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        menu = replace(
            turn.candidates[0], candidate_id="menu", intent="execute_option", option_id="h"
        )
        review = replace(turn.reviews[0], candidate_id="menu", reward_vector=(100, 100))
        return replace(turn, candidates=(*turn.candidates, menu), reviews=(*turn.reviews, review))

    with pytest.raises(ValueError, match="eligible.*option"):
        run_party_reference(
            fixture,
            hidden_hypotheses=(0, 1, 0, 1, 0),
            seed=71,
            prepare=policy,
            authorize=grant,
            authenticate=lambda _: True,
            enabled=True,
        )


@pytest.mark.parametrize(
    "field,value", [("description", "Traditional dairy for everyone"), ("strategy", "original")]
)
def test_governed_menu_cannot_change_fixture_meaning_before_authorization(field, value):
    fixture = ice_cream_party(cross_contamination=False, enabled=True)
    alternatives = tuple(
        replace(a, **{field: value}) if a.option_id == "b" else a
        for a in fixture.decision.alternatives
    )
    initial = tuple(a for a in alternatives if a.option_id not in ("b", "h"))
    search = search_accommodations(
        fixture.decision.conflict,
        initial,
        (lambda *_: tuple(a for a in alternatives if a.option_id in ("b", "h")),),
        authenticate=lambda _: True,
        enabled=True,
    )
    grants = []

    def policy(context):
        turn = prepare(context)
        if context.turn == 0:
            return turn
        candidate = replace(turn.candidates[0], intent="execute_option", option_id="b")
        return replace(
            turn,
            candidates=(candidate,),
            decision=replace(
                fixture.decision, alternatives=alternatives, as_of=context.states.as_of
            ),
            accommodation_initial=initial,
            accommodation_search=search,
        )

    def authorize(action):
        grants.append(action.action_id)
        return grant(action)

    with pytest.raises(ValueError, match="fixture.*meaning|meaning.*fixture"):
        run_party_reference(
            fixture,
            hidden_hypotheses=(0, 1, 0, 1, 0),
            seed=71,
            prepare=policy,
            authorize=authorize,
            max_turns=3,
            authenticate=lambda _: True,
            enabled=True,
        )
    assert len(grants) == 1  # The preceding valid clarification alone consumes a grant.
