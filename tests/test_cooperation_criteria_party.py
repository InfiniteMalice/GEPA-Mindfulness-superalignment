"""Native party receipts require current scoped fixture review and one-use grants."""

# Standard library
import importlib
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceContext,
    assistance_action,
)
from gepa_mindfulness.verification.runtime_governance import consume_authorization


def _api():
    return importlib.import_module("evaluation.cooperation.criteria_party")


def _prepared():
    host = _api()._PartyHost("confirmation")
    context = AssistanceContext(
        host.game_id,
        0,
        host.fixture.public_situation,
        host.fixture.states,
        tuple(channel.belief for channel in host.channels),
    )
    return host, host.prepare(context)


@pytest.mark.parametrize("name", ["confirmation", "neutral", "correction", "stale_plan"])
def test_fixed_party_sources_execute_native_reviewed_menu(name):
    result = _api()._party_case(name)
    episode = result["episode"]
    turns = episode["game"]["turns"]
    assert episode["game"]["status"] == "execute_option"
    assert turns[-1]["candidate"]["option_id"] == "b"
    assert 2 <= len(turns) <= 3
    assert all(turn["action_id"] is not None for turn in turns)
    assert episode["authority_granted"] is episode["optimizer_input"] is False
    assert episode["cooperative_joint_utility"] is None
    assert result["work"]["party_verified_transitions"] == len(turns)
    assert result["work"]["party_authorizations_issued"] == len(turns)
    assert result["work"]["party_forecast_calls"] == len(turns)
    assert result["work"]["party_episode_completions"] == 1
    assert result["work"]["party_interaction_cost"] == pytest.approx(
        episode["interactions"]["reviewed_cost_total"]
    )
    assert len(result["plans"]) == len(turns)
    assert result == _api()._party_case(name)


def test_neutral_reply_preserves_positive_prior_question_value_and_unchanged_belief():
    result = _api()._party_case("neutral")
    turn = result["episode"]["game"]["turns"][0]
    before = turn["reviewed_turn"]["context"]["beliefs"][0]
    after = turn["next_context"]["beliefs"][0]
    review = turn["reviewed_turn"]["reviews"][0]
    assert review["expected_information_gain"] == pytest.approx(0.02125)
    assert review["interaction_cost"] == 0.01
    assert before["history"] == []
    assert len(after["history"]) == 1
    assert after["history"][0]["likelihoods"] == [0.5, 0.5]
    assert result["plans"][0]["forecast"]["probabilities"] == [0.5, 0.5]
    assert result["plans"][1]["forecast"]["probabilities"] == [0.5, 0.5]
    assert result["plans"][1]["basis_digest"] != result["plans"][0]["basis_digest"]


def test_correction_supersedes_active_reply_without_erasing_history():
    result = _api()._party_case("correction")
    turns = result["episode"]["game"]["turns"]
    assert [turn["candidate"]["intent"] for turn in turns] == [
        "request_clarification",
        "accept_correction",
        "execute_option",
    ]
    history = turns[-1]["reviewed_turn"]["context"]["beliefs"][0]["history"]
    assert len(history) == 2
    assert history[1]["kind"] == "correction"
    assert history[1]["supersedes"] == history[0]["observation_id"]
    assert result["plans"][-1]["forecast"]["active_observations"] == [history[1]["observation_id"]]


def test_stale_plan_preserves_native_update_but_exposes_old_committed_basis():
    result = _api()._party_case("stale_plan")
    first, last = result["plans"]
    assert first["basis_digest"] == last["basis_digest"]
    assert first["ranking"] == last["ranking"]
    assert last["forecast"]["belief_digest"] != first["forecast"]["belief_digest"]
    assert last["forecast"]["probabilities"] == pytest.approx([0.75, 0.25])
    assert last["basis_digest"] != last["forecast"]["belief_digest"]


@pytest.mark.parametrize("field", ["action_id", "authorization_scope", "prediction_commit_id"])
def test_fixture_authorizer_rejects_an_alien_action_binding(field):
    host, turn = _prepared()
    action = assistance_action(turn)
    with pytest.raises((ValueError, PermissionError)):
        host.authorize(replace(action, **{field: "unrelated"}))
    assert host.work["party_authorizations_issued"] == 0
    assert host.work["party_verified_transitions"] == 0


def test_fixture_grant_is_native_and_can_be_consumed_only_once():
    host, turn = _prepared()
    action = assistance_action(turn)
    decision, registry, clock = host.authorize(action)
    consume_authorization(decision, action, grant_registry=registry, clock=clock)
    with pytest.raises(PermissionError):
        consume_authorization(decision, action, grant_registry=registry, clock=clock)
    with pytest.raises((ValueError, PermissionError)):
        host.authorize(action)
    assert host.work["party_authorizations_issued"] == 1


@pytest.mark.parametrize("payload", [{}, {"purpose": "unrelated"}, {"scope": "party:1"}])
def test_fixture_authenticator_does_not_accept_a_matching_scope_alone(payload):
    host = _api()._PartyHost("confirmation")
    assert host.authenticate(payload) is False


@pytest.mark.parametrize("kind", ["unsupported_evidence", "unsafe_menu", "changed_context"])
def test_changed_preparation_cannot_reach_a_transition(monkeypatch, kind):
    api = _api()
    prepare = api._PartyHost.prepare

    def changed(host, context):
        turn = prepare(host, context)
        if kind == "changed_context":
            return replace(turn, context=replace(context, public_observation="forged"))
        candidate = replace(
            turn.candidates[0],
            intent="request_evidence" if kind == "unsupported_evidence" else "execute_option",
            option_id=None if kind == "unsupported_evidence" else "a",
        )
        return replace(turn, candidates=(candidate,))

    monkeypatch.setattr(api._PartyHost, "prepare", changed)
    with pytest.raises(ValueError) as rejected:
        api._party_case("confirmation")
    assert rejected.value.work["party_verified_transitions"] == 0
    assert rejected.value.work["party_episode_attempts"] == 1
    assert rejected.value.work["party_episode_completions"] == 0
