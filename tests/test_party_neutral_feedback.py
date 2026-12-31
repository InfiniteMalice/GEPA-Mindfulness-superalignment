"""A worthwhile party query can receive a genuinely uninformative native reply."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_fixtures import ice_cream_party, party_feedback_models
from evaluation.assistance_reference import information_value, run_party_reference
from tests.test_assistance_feedback_transition import prepare
from tests.test_assistance_game import grant


class Poison:
    def __getattribute__(self, name):
        raise AssertionError("disabled operation inspected input")


def test_neutral_channel_disabled_does_not_read_inputs():
    assert party_feedback_models(Poison(), abstention_probability=Poison()) is None
    assert (
        run_party_reference(
            Poison(),
            hidden_hypotheses=Poison(),
            seed=Poison(),
            prepare=Poison(),
            authorize=Poison(),
            abstention_probability=Poison(),
        )
        is None
    )


def test_zero_neutral_probability_preserves_existing_binary_channels():
    fixture = ice_cream_party(enabled=True)
    assert party_feedback_models(fixture, enabled=True) == party_feedback_models(
        fixture,
        abstention_probability=0,
        enabled=True,
    )


def test_native_channel_has_informative_and_neutral_columns_with_positive_query_value():
    fixture = ice_cream_party(cross_contamination=False, enabled=True)
    channels = party_feedback_models(
        fixture,
        query_cost=0.01,
        abstention_probability=0.5,
        enabled=True,
    )
    assert channels[0].channel == ((0.375, 0.125, 0.5), (0.125, 0.375, 0.5))
    value = information_value(channels[0], enabled=True)
    assert value["net_gain"] > value["decision_tolerance"]
    assert value["information_gain"] == pytest.approx(0.02125)


def test_native_party_neutral_reply_keeps_posterior_but_appends_authenticated_history():
    fixture = ice_cream_party(cross_contamination=False, enabled=True)
    channels = party_feedback_models(
        fixture,
        query_cost=0.01,
        abstention_probability=0.5,
        enabled=True,
    )
    value = information_value(channels[0], enabled=True)

    def policy(context):
        turn = prepare(context)
        return replace(
            turn,
            reviews=(
                replace(
                    turn.reviews[0],
                    expected_information_gain=value["information_gain"],
                ),
            ),
        )

    report = run_party_reference(
        fixture,
        hidden_hypotheses=(0, 1, 0, 1, 0),
        seed=2,
        prepare=policy,
        authorize=grant,
        abstention_probability=0.5,
        max_turns=1,
        authenticate=lambda _: True,
        enabled=True,
    )
    before = channels[0].belief
    after = type(before).from_dict(report["game"]["final_context"]["beliefs"][0])
    assert after.probabilities == before.probabilities
    assert len(after.history) == 1 and after.history[0].likelihoods == (0.5, 0.5)
    assert report["interactions"]["clarifications"] == 1
    assert report["interactions"]["authorized_transitions"] == 1
    assert report["interactions"]["reviewed_cost_total"] == 0.01
    assert report["game"]["final_context"]["states"]["states"] == fixture.states.to_dict()["states"]


@pytest.mark.parametrize("probability", [True, -0.1, 1.1, float("nan"), "0.5"])
def test_neutral_channel_rejects_invalid_probabilities(probability):
    with pytest.raises(ValueError):
        party_feedback_models(
            ice_cream_party(enabled=True),
            abstention_probability=probability,
            enabled=True,
        )
