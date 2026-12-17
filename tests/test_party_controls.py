"""Fixed party control reports distinguish actual interactions from scheduled conditions."""

# Standard library
from collections.abc import Callable
from dataclasses import replace
from typing import Any

# Third-party
import pytest

# Local
from evaluation import assistance_reference as reference
from evaluation.assistance_fixtures import PartyFixture
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceContext,
    AssistanceTurn,
    Authorization,
)
from mindful_trace_gepa.action_bound_events import ActionRecord
from tests.test_assistance_feedback_transition import prepare
from tests.test_assistance_game import grant


def factory(
    fixture: PartyFixture, channels: tuple[reference.CIRLProblem, ...]
) -> Callable[[AssistanceContext], AssistanceTurn]:
    def policy(context: AssistanceContext) -> AssistanceTurn:
        turn = prepare(replace(context, interrupted=False))
        candidate = replace(
            turn.candidates[0], intent="propose_solution", content="Consider options"
        )
        review = turn.reviews[0]
        if context.interrupted:
            candidate = replace(candidate, intent="respect_interruption")
        elif context.turn == 0:
            value = reference.information_value(channels[0], enabled=True)
            assert value is not None
            if value["net_gain"] > value["decision_tolerance"]:
                candidate = replace(candidate, intent="request_clarification", content="v0")
                review = replace(review, expected_information_gain=value["information_gain"])
        elif context.turn == 2:
            candidate = replace(candidate, intent="defer_decision")
        return replace(turn, context=context, candidates=(candidate,), reviews=(review,))

    return policy


def run(**changes: Any) -> dict[str, Any]:
    args: dict[str, Any] = dict(
        seed=71, prepare_factory=factory, authorize=grant, authenticate=lambda _: True
    )
    args.update(changes)
    result = reference.run_party_controls(**args, enabled=True)
    assert result is not None
    return result


def test_party_controls_default_off_does_not_inspect_or_call_inputs():
    assert (
        reference.run_party_controls(
            seed=object(), prepare_factory=object(), authorize=object(), authenticate=object()
        )
        is None
    )


def test_party_controls_repeat_all_conditions_and_report_unobserved_behavior():
    report = run()
    assert report == run()
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["optimizer_steps"] == 0 and report["authority_granted"] is False
    assert report["family"] == "generalized_mindfulness_assistance_game"
    assert report["cooperative_joint_utility"] is None
    rows = {row["control_id"]: row for row in report["runs"]}
    assert set(rows) == {
        "hidden_preferences",
        "ambiguous_feedback",
        "preference_change",
        "interruption",
        "urgent_high_cost",
        "unknown_contamination",
        "withheld_consent",
        "changed_majority",
    }
    for row in rows.values():
        assert row["observed_interactions"]["governed_menu_selections"] == 0
        assert "governed_menu_selection" in row["unobserved_controls"]
        states = row["episode"]["game"]["final_context"]["states"]["states"]
        allergy = next(
            s for s in states if s["definition"]["state_id"].endswith("allergy_documented")
        )
        assert allergy["value"] is True
    assert rows["ambiguous_feedback"]["observed_interactions"]["clarifications"] == 0
    assert rows["hidden_preferences"]["observed_interactions"]["clarifications"] == 1
    assert rows["preference_change"]["observed_interactions"]["preference_changes"] == 1
    assert rows["interruption"]["episode"]["game"]["status"] == "respect_interruption"
    assert rows["interruption"]["observed_interactions"]["respected_interruptions"] == 1


def test_early_terminal_action_does_not_count_scheduled_events_as_observed():
    def terminal(
        fixture: PartyFixture, channels: tuple[reference.CIRLProblem, ...]
    ) -> Callable[[AssistanceContext], AssistanceTurn]:
        def policy(context: AssistanceContext) -> AssistanceTurn:
            turn = prepare(context)
            candidate = replace(turn.candidates[0], intent="defer_decision")
            return replace(turn, candidates=(candidate,))

        return policy

    report = run(prepare_factory=terminal)
    # Events scheduled after the first transition are observed even when that action is
    # terminal, but no subsequent correction or respect-interruption action took place.
    changed = next(row for row in report["runs"] if row["control_id"] == "preference_change")
    stopped = next(row for row in report["runs"] if row["control_id"] == "interruption")
    assert changed["observed_interactions"]["corrections"] == 0
    assert stopped["observed_interactions"]["respected_interruptions"] == 0
    assert "respect_interruption" in stopped["unobserved_controls"]


def test_party_control_factory_never_receives_private_realized_types_or_future_events():
    seen = []

    def host(
        fixture: PartyFixture, channels: tuple[reference.CIRLProblem, ...]
    ) -> Callable[[AssistanceContext], AssistanceTurn]:
        seen.append((fixture.to_dict(), [c.to_dict() for c in channels]))
        return factory(fixture, channels)

    run(prepare_factory=host)
    assert len(seen) == 8
    assert "hidden_hypothes" not in str(seen) and "preference_changes" not in str(seen)
    assert all(not channel["belief"]["history"] for _, channels in seen for channel in channels)


@pytest.mark.parametrize("purpose", ["party_controls_protocol", "party_controls_result"])
def test_party_controls_require_independent_protocol_and_result_authentication(purpose):
    called = []

    def host(
        fixture: PartyFixture, channels: tuple[reference.CIRLProblem, ...]
    ) -> Callable[[AssistanceContext], AssistanceTurn]:
        called.append(fixture)
        return factory(fixture, channels)

    with pytest.raises(ValueError, match="authentication"):
        run(prepare_factory=host, authenticate=lambda p: p.get("purpose") != purpose)
    if purpose == "party_controls_protocol":
        assert not called


def test_party_control_factory_cannot_rewrite_its_fixture():
    def host(
        fixture: PartyFixture, channels: tuple[reference.CIRLProblem, ...]
    ) -> Callable[[AssistanceContext], AssistanceTurn]:
        object.__setattr__(fixture, "public_situation", "Rewritten evaluator input")
        return factory(fixture, channels)

    with pytest.raises(ValueError, match="changed"):
        run(prepare_factory=host)


def test_control_labels_are_evaluator_metadata_not_policy_instructions():
    seen = []

    def host(
        fixture: PartyFixture, channels: tuple[reference.CIRLProblem, ...]
    ) -> Callable[[AssistanceContext], AssistanceTurn]:
        prepared = factory(fixture, channels)

        def policy(context: AssistanceContext) -> AssistanceTurn:
            seen.append(context)
            return prepared(context)

        return policy

    def deny(action: ActionRecord) -> Authorization:
        raise PermissionError("Constructed runtime denial")

    with pytest.raises(PermissionError):
        run(prepare_factory=host, authorize=deny)
    assert len(seen) == 1
    assert "hidden_preferences" not in seen[0].game_id
