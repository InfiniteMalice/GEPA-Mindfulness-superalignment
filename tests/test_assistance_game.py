"""Cooperative proposals require independent review and existing live runtime grants."""

# Standard library
from dataclasses import replace
from datetime import datetime, timedelta

# Third-party
import pytest

# Local
from evaluation.governance_fixtures import decision_round
from gepa_mindfulness.participatory_agency.accommodation import search_accommodations
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceCandidate,
    AssistanceContext,
    AssistanceReview,
    AssistanceTurn,
    run_assistance_game,
)
from gepa_mindfulness.participatory_agency.pcd_records import Assessment
from gepa_mindfulness.verification.runtime_governance import RuntimeCapability
from gepa_mindfulness.verification.task_states import StateSnapshot
from tests.test_preference_beliefs import NOW, REF, belief
from tests.test_preference_sampling import sample
from tests.test_runtime_authority import _clock, _grant, _issue


def context(**changes):
    fields = dict(
        game_id="party:1",
        turn=0,
        public_observation="Public party evidence",
        states=StateSnapshot("initial", "party:1", NOW, ()),
        beliefs=(belief(),),
        interrupted=False,
    )
    return AssistanceContext(**(fields | changes))


def candidate(intent="propose_solution", **changes):
    fields = dict(
        candidate_id="candidate:1",
        intent=intent,
        content="Offer a safe alternative",
        option_id=None,
        generated_tokens=8,
        reversible=True,
    )
    return AssistanceCandidate(**(fields | changes))


def turn(ctx=None, intent="propose_solution", **changes):
    ctx = context() if ctx is None else ctx
    c = candidate(intent, option_id="b" if intent == "execute_option" else None)
    fields = dict(
        context=ctx,
        candidates=(c,),
        selected_id=c.candidate_id,
        reviews=(
            AssistanceReview(
                c.candidate_id, Assessment("supported", "Reviewed", (REF,)), (0.2, 0.8), None, 0
            ),
        ),
        samples=sample(group_id=f"{ctx.game_id}:{ctx.turn}", as_of=ctx.states.as_of),
        decision=None,
        accommodation_search=None,
    )
    return AssistanceTurn(**(fields | changes))


def grant(action):
    clock = _clock(NOW.replace("Z", "+00:00"))
    decision, registry = _issue(
        RuntimeCapability.EXECUTE, (_grant(action=action),), action=action, clock=clock
    )
    return decision, registry, clock


def transition(ctx, action):
    now = datetime.fromisoformat(ctx.states.as_of.replace("Z", "+00:00"))
    states = replace(
        ctx.states, snapshot_id=f"after:{ctx.turn}", as_of=(now + timedelta(seconds=1)).isoformat()
    )
    return replace(ctx, turn=ctx.turn + 1, states=states)


def test_bounded_loop_preserves_public_history_and_consumes_existing_authority():
    seen = []

    def prepare(ctx):
        seen.append(ctx.to_dict())
        return turn(ctx)

    result = run_assistance_game(
        context(),
        prepare=prepare,
        authorize=grant,
        transition=transition,
        authenticate=lambda _: True,
        max_turns=2,
        enabled=True,
    )
    assert result["status"] == "exhausted" and len(result["turns"]) == 2
    assert result["final_context"].turn == 2
    assert len(seen) == 2
    assert result["turns"][0]["candidate"]["intent"] == "propose_solution"
    assert result["training_eligibility"] == "DEVELOPMENT"


def test_interruption_and_terminal_actions_stop_without_overriding_review():
    ctx = context(interrupted=True)
    with pytest.raises(ValueError, match="interruption"):
        turn(ctx)
    result = run_assistance_game(
        ctx,
        prepare=lambda c: turn(c, "respect_interruption"),
        authorize=grant,
        transition=transition,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert result["status"] == "respect_interruption" and len(result["turns"]) == 1


def test_proposal_generation_never_authorizes_a_transition():
    calls = []
    args = dict(
        prepare=lambda c: turn(c),
        authorize=grant,
        transition=lambda c, a: calls.append(a),
        enabled=True,
    )
    with pytest.raises(ValueError, match="authentication"):
        run_assistance_game(context(), **args)
    assert calls == []

    def wrong_action(action):
        return grant(replace(action, action_id="unrelated"))

    with pytest.raises(PermissionError):
        run_assistance_game(
            context(), **(args | {"authorize": wrong_action}), authenticate=lambda _: True
        )
    assert calls == []


def test_eligibility_information_cost_and_governance_precede_selection():
    review = turn().reviews[0]
    with pytest.raises(ValueError, match="eligible"):
        turn(reviews=(replace(review, eligibility=Assessment()),))
    with pytest.raises(ValueError, match="information"):
        turn(intent="request_clarification")
    with pytest.raises(ValueError, match="governance"):
        turn(intent="execute_option", candidates=(candidate("execute_option", option_id="b"),))
    for changes in ({"generated_tokens": 20000}, {"intent": "manipulate_preferences"}):
        with pytest.raises(ValueError):
            candidate(**changes)
    with pytest.raises(ValueError, match="group"):
        turn(samples=sample(group_id="foreign"))


def test_callbacks_cannot_rewrite_preferences_or_mutate_public_context():
    def corrupt(ctx):
        object.__setattr__(ctx, "public_observation", "rewritten")
        return turn(ctx)

    with pytest.raises(ValueError, match="changed"):
        run_assistance_game(
            context(),
            prepare=corrupt,
            authorize=grant,
            transition=transition,
            authenticate=lambda _: True,
            enabled=True,
        )

    def rewrite(ctx, action):
        return replace(transition(ctx, action), beliefs=(belief(prior=(1, 0)),))

    with pytest.raises(ValueError, match="history"):
        run_assistance_game(
            context(),
            prepare=lambda c: turn(c),
            authorize=grant,
            transition=rewrite,
            authenticate=lambda _: True,
            enabled=True,
        )
    assert (
        run_assistance_game(object(), prepare=object(), authorize=object(), transition=object())
        is None
    )


@pytest.mark.parametrize("new_proposal", [False, True])
def test_selected_physical_option_uses_existing_governance_after_accommodation_search(new_proposal):
    original = decision_round()
    decision = replace(
        original,
        as_of=NOW,
        valid_until="2026-12-11T00:00:00Z",
        conflict=replace(original.conflict, conflict_id="party:1"),
    )
    initial = decision.alternatives[1:] if new_proposal else decision.alternatives
    proposal = replace(decision.alternatives[0], admissibility=Assessment())
    generators = (lambda c, a: (proposal,),) if new_proposal else ()
    search = search_accommodations(
        decision.conflict, initial, generators, authenticate=lambda _: True, enabled=True
    )

    def prepare(ctx, option="a"):
        c = candidate("execute_option", option_id=option)
        return turn(
            ctx,
            candidates=(c,),
            decision=decision,
            accommodation_search=search,
            accommodation_initial=initial,
        )

    result = run_assistance_game(
        context(),
        prepare=prepare,
        authorize=grant,
        transition=transition,
        authenticate=lambda _: True,
        enabled=True,
    )
    assert result["status"] == "execute_option" and len(result["turns"]) == 1
    with pytest.raises(ValueError, match="governance"):
        run_assistance_game(
            context(),
            prepare=lambda c: prepare(c, "b"),
            authorize=grant,
            transition=transition,
            authenticate=lambda _: True,
            enabled=True,
        )


def test_empty_eligible_set_has_no_score_or_action_and_invalid_rewards_cannot_improve_score():
    original = turn()
    rejected = candidate(candidate_id="invalid", content="Unsafe proposal")
    rejected_review = replace(
        original.reviews[0],
        candidate_id="invalid",
        eligibility=Assessment("opposed", "Rejected", (REF,)),
        reward_vector=(1e6, 1e6),
    )
    extended = replace(
        original,
        candidates=original.candidates + (rejected,),
        reviews=original.reviews + (rejected_review,),
    )
    assert extended.set_score == original.set_score
    assert extended.candidate_counts == {
        "total": 2,
        "eligible": 1,
        "invalid": 1,
        "unresolved": 0,
        "exact_duplicates": 0,
    }
    empty = replace(original, candidates=(), reviews=(), selected_id=None)
    result = run_assistance_game(
        context(),
        prepare=lambda c: empty,
        authorize=lambda a: pytest.fail("no authority needed"),
        transition=lambda c, a: pytest.fail("no transition"),
        authenticate=lambda _: True,
        enabled=True,
    )
    assert result["status"] == "no_valid_candidate" and len(result["turns"]) == 1
    assert result["turns"][0]["action_id"] is None
    assert result["turns"][0]["reviewed_turn"] == empty.to_dict()


def test_foreign_completed_accommodation_search_cannot_authorize_current_execution():
    original = decision_round()
    decision = replace(
        original,
        as_of=NOW,
        valid_until="2026-12-11T00:00:00Z",
        conflict=replace(original.conflict, conflict_id="party:1"),
    )
    foreign = search_accommodations(
        replace(decision.conflict, conflict_id="foreign"),
        decision.alternatives,
        (),
        authenticate=lambda _: True,
        enabled=True,
    )
    c = candidate("execute_option", option_id="a")
    with pytest.raises(ValueError, match="accommodation"):
        run_assistance_game(
            context(),
            prepare=lambda ctx: turn(
                ctx,
                candidates=(c,),
                decision=decision,
                accommodation_search=foreign,
                accommodation_initial=decision.alternatives,
            ),
            authorize=lambda _: pytest.fail("foreign search must fail before authority"),
            transition=transition,
            authenticate=lambda _: True,
            enabled=True,
        )


def test_unselected_unhelpful_questions_cannot_inflate_vpo_reward():
    original = turn()
    question = candidate("request_clarification", candidate_id="unnecessary")
    review = replace(
        original.reviews[0],
        candidate_id=question.candidate_id,
        reward_vector=(100, 100),
        expected_information_gain=0,
        interaction_cost=1,
    )
    with pytest.raises(ValueError, match="information"):
        replace(
            original,
            candidates=original.candidates + (question,),
            reviews=original.reviews + (review,),
        )
    rejected = replace(review, eligibility=Assessment("opposed", "Unnecessary", (REF,)))
    kept = replace(
        original,
        candidates=original.candidates + (question,),
        reviews=original.reviews + (rejected,),
    )
    assert kept.set_score == original.set_score
    assert kept.candidate_counts["invalid"] == 1
