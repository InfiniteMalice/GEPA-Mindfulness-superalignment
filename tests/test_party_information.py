"""Constructed decision value independently checks eligible clarification requests."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.governance_fixtures import assessment
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext, AssistanceTurn
from tests.test_assistance_feedback_transition import prepare
from tests.test_party_reference import run


def test_uninformative_channel_cannot_authorize_an_inflated_clarification():
    granted = []
    with pytest.raises(ValueError, match="information value"):
        run(accuracy=0.5, authorize=lambda action: granted.append(action))
    assert granted == []


@pytest.mark.parametrize(
    "field,value",
    [("expected_information_gain", 0.08), ("interaction_cost", 0.005)],
)
def test_inaccurate_clarification_review_fails_before_grant(field, value):
    granted = []

    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        review = replace(turn.reviews[0], **{field: value})
        return replace(turn, reviews=(review,))

    with pytest.raises(ValueError, match="information value"):
        run(prepare=policy, authorize=lambda action: granted.append(action))
    assert granted == []


def test_unselected_inflated_request_cannot_improve_candidate_set_score():
    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        proposed = replace(turn.candidates[0], candidate_id="offer", intent="propose_solution")
        reviewed = replace(turn.reviews[0], candidate_id="offer")
        return replace(
            turn,
            candidates=(*turn.candidates, proposed),
            reviews=(*turn.reviews, reviewed),
            selected_id="offer",
        )

    with pytest.raises(ValueError, match="information value"):
        run(prepare=policy, accuracy=0.5)


def test_rejected_uninformative_request_remains_a_diagnostic_proposal():
    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        review = replace(turn.reviews[0], eligibility=assessment("opposed"))
        return replace(turn, reviews=(review,), selected_id=None)

    report = run(prepare=policy, accuracy=0.5)
    assert report["game"]["status"] == "no_valid_candidate"
    turn = report["game"]["turns"][0]
    assert turn["candidate_counts"]["invalid"] == 1 and turn["set_score"] is None
    assert not report["game"]["final_context"]["beliefs"][0]["history"]


def test_repeated_question_uses_current_posterior_instead_of_initial_prior():
    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        return replace(turn, candidates=(replace(turn.candidates[0], content="v0"),))

    # The first query is useful. Under the resulting (.75,.25) posterior, one further
    # query improves expected decision utility by .009375, less than its .01 cost.
    with pytest.raises(ValueError, match="information value"):
        run(prepare=policy)


def test_unselected_evidence_request_cannot_claim_a_nonexistent_information_source():
    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(context)
        request = replace(turn.candidates[0], intent="request_evidence")
        proposal = replace(request, candidate_id="offer", intent="propose_solution")
        reviewed = replace(turn.reviews[0], candidate_id="offer")
        return replace(
            turn,
            candidates=(request, proposal),
            reviews=(*turn.reviews, reviewed),
            selected_id="offer",
        )

    with pytest.raises(ValueError, match="factual evidence"):
        run(prepare=policy)
