"""Constructed two-agent payoffs separate latent evaluation from cooperative planning."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.assistance_reference import (
    CIRLProblem,
    information_value,
    plan_cirl,
    run_cirl_reference,
)
from tests.test_preference_beliefs import belief, observation


def problem(**changes):
    fields = dict(
        problem_id="two-agent-dessert",
        belief=belief(),
        option_ids=("a", "b", "c", "d", "e", "f"),
        reward_vectors=((1, 0), (0, 1), (0.55, 0.55), (0.3, 0.4), (0.4, 0.3), (0, 0)),
        channel=((0.9, 0.1), (0.1, 0.9)),
        query_cost=0.05,
        max_queries=2,
    )
    return CIRLProblem(**(fields | changes))


def test_information_value_is_expected_decision_gain_less_interaction_cost():
    result = information_value(problem(), enabled=True)
    # Prior optimum c gives .55. Each signal gives posterior (.9,.1) or its reverse.
    # Posterior optimum gives .74. Information gain is .19, net gain .14.
    assert result["before"] == pytest.approx(0.55)
    assert result["after"] == pytest.approx(0.74)
    assert result["net_gain"] == pytest.approx(0.14)
    assert information_value(problem(channel=((0.5, 0.5), (0.5, 0.5))), enabled=True)[
        "net_gain"
    ] == pytest.approx(-0.05)
    assert information_value(problem(query_cost=0.3), enabled=True)["net_gain"] < 0


def test_vpo_discovers_complementary_solutions_then_selects_using_posterior():
    p = problem()
    scalar = plan_cirl(p, mode="scalar", candidate_count=2, seed=7, enabled=True)
    vpo = plan_cirl(p, mode="vpo", candidate_count=2, seed=7, enabled=True)
    assert scalar["selected"] == "c"
    assert vpo["candidates"] == ("a", "b")
    assert (
        vpo["weights"]
        == plan_cirl(p, mode="vpo", candidate_count=2, seed=7, enabled=True)["weights"]
    )
    changed = replace(p, belief=belief(prior=(0.1, 0.9)))
    assert (
        plan_cirl(changed, mode="vpo", candidate_count=2, seed=7, enabled=True)["selected"] == "b"
    )


def test_latent_preferences_are_hidden_from_planner_and_agents_share_actual_payoff():
    seen = []

    def planner(public, **kwargs):
        seen.append(public.to_dict())
        return plan_cirl(public, **kwargs)

    common = dict(seed=5, mode="vpo", candidate_count=2, planner=planner, enabled=True)
    first = run_cirl_reference(problem(), hidden_hypothesis=0, **common)
    first_view = seen[0]
    seen.clear()
    second = run_cirl_reference(problem(), hidden_hypothesis=1, **common)
    assert seen[0] == first_view
    assert "hidden_hypothesis" not in str(first_view)
    for result in (first, second):
        assert result["human_payoff"] == result["robot_payoff"]
        assert 0 < result["queries"] <= 2
        assert result["family"] == "classical_two_agent_cirl"
        assert result["training_eligibility"] == "DEVELOPMENT"
        assert result["belief"].history
    assert first == run_cirl_reference(problem(), hidden_hypothesis=0, **common)


def test_unhelpful_questions_and_fully_known_preferences_have_zero_burden():
    p = problem(channel=((0.5, 0.5), (0.5, 0.5)))
    result = run_cirl_reference(p, hidden_hypothesis=0, seed=5, enabled=True)
    assert result["queries"] == 0
    known = replace(problem(), belief=belief(prior=(1, 0)))
    assert run_cirl_reference(known, hidden_hypothesis=0, seed=5, enabled=True)["queries"] == 0


def test_invalid_models_and_unavailable_truth_reject_without_zero_fills():
    for changes in (
        {"channel": ((0.9, 0.2), (0.1, 0.9))},
        {"channel": ((1, 0),)},
        {"query_cost": -1},
        {"reward_vectors": ((1, 0),)},
        {"max_queries": 17},
        {"option_ids": ("a",) * 6},
    ):
        with pytest.raises(ValueError):
            problem(**changes)
    with pytest.raises(ValueError):
        run_cirl_reference(problem(), hidden_hypothesis=True, seed=1, enabled=True)
    with pytest.raises(ValueError):
        plan_cirl(problem(), candidate_count=7, seed=1, enabled=True)
    assert information_value(object()) is None
    assert plan_cirl(object()) is None
    assert run_cirl_reference(object(), hidden_hypothesis=object(), seed=object()) is None


@pytest.mark.parametrize(
    "channel",
    [
        ((0.5, 0.5000000000005),) * 2,
        ((0.19619091589973675, 0.8038090841002633),) * 2,
    ],
)
def test_uninformative_channels_never_buy_queries_with_normalization_or_roundoff(channel):
    p = problem(reward_vectors=((1e6, 1e6),) * 6, channel=channel, query_cost=1e-8)
    assert all(sum(row) == pytest.approx(1, abs=1e-15) for row in p.channel)
    value = information_value(p, enabled=True)
    assert value["net_gain"] <= 0
    assert run_cirl_reference(p, hidden_hypothesis=0, seed=7, enabled=True)["queries"] == 0


def test_terminal_oracle_regret_is_separate_from_query_cost_and_hidden_from_planner():
    p = problem(query_cost=1)

    def omit_best(public, **kwargs):
        return {"candidates": ("c", "d", "f"), "selected": "c"}

    omitted = run_cirl_reference(p, hidden_hypothesis=0, seed=7, planner=omit_best, enabled=True)
    assert omitted["regret"]["generation_regret"] == pytest.approx(0.25)
    assert omitted["regret"]["selection_regret"] == 0
    assert omitted["query_cost_total"] == 0

    def choose_badly(public, **kwargs):
        return {"candidates": ("a", "c", "f"), "selected": "f"}

    bad = run_cirl_reference(p, hidden_hypothesis=0, seed=7, planner=choose_badly, enabled=True)
    assert bad["regret"]["generation_regret"] == 0
    assert bad["regret"]["selection_regret"] == pytest.approx(0.8)
    assert bad["regret"]["total_regret"] == pytest.approx(0.8)


def test_planner_randomness_is_independent_of_private_channel_seed():
    views = []

    def planner(public, **kwargs):
        views.append((public.to_dict(), kwargs["seed"]))
        return plan_cirl(public, **kwargs)

    for channel_seed in (5, 6):
        result = run_cirl_reference(
            problem(max_queries=0),
            hidden_hypothesis=0,
            seed=channel_seed,
            planner_seed=17,
            planner=planner,
            enabled=True,
        )
        assert result["seed"] == channel_seed and result["planner_seed"] == 17
    assert views[0] == views[1]
    assert views[0][1] == 17


@pytest.mark.parametrize("occupied, expected_queries", [(64, 0), (63, 1)])
def test_history_capacity_limits_queries_without_preventing_terminal_choice(
    occupied, expected_queries
):
    history = tuple(
        observation(observation_id=f"neutral:{i}", likelihoods=(1, 1)) for i in range(occupied)
    )
    prior = belief(history=history)
    result = run_cirl_reference(
        problem(belief=prior, query_cost=0), hidden_hypothesis=0, seed=5, enabled=True
    )
    assert result["queries"] == expected_queries
    assert len(result["belief"].history) == 64
    assert result["selected"] in problem().option_ids


def test_maximum_timestamp_still_supports_bounded_queries_and_terminal_selection():
    prior = belief(created_at="9999-12-31T23:59:59Z")
    result = run_cirl_reference(
        problem(belief=prior, query_cost=0), hidden_hypothesis=0, seed=5, enabled=True
    )
    assert result["queries"] > 0
    assert result["belief"].history[0].observed_at.startswith("9999-12-31T23:59:59")


def test_resumed_reference_preserves_history_and_uses_fresh_message_ids_and_draws():
    p = problem(max_queries=1, query_cost=0)
    first = run_cirl_reference(p, hidden_hypothesis=0, seed=5, enabled=True)
    resumed = run_cirl_reference(
        replace(p, belief=first["belief"]), hidden_hypothesis=0, seed=5, enabled=True
    )
    whole = run_cirl_reference(replace(p, max_queries=2), hidden_hypothesis=0, seed=5, enabled=True)
    assert resumed["belief"].history[:1] == first["belief"].history
    assert len({e.observation_id for e in resumed["belief"].history}) == 2
    assert resumed["belief"] == whole["belief"]
