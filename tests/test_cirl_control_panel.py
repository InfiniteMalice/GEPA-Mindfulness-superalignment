"""Finite cooperative control panels do not claim learned-policy evidence."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation import assistance_reference as reference
from evaluation.assistance_fixtures import cirl_fixture
from gepa_mindfulness.training.eligibility import require_training_eligible


def run(**changes):
    fields = dict(seeds=(3, 5), candidate_count=3, authenticate=lambda _: True, enabled=True)
    return reference.run_cirl_controls((cirl_fixture(enabled=True),), **(fields | changes))


def test_panel_runs_all_reference_arms_with_actual_burden_and_hidden_outcomes():
    report = run()
    assert report["evaluation_scope"] == "scripted_simulation"
    assert report["training_algorithm"] is None and report["optimizer_steps"] == 0
    assert len(report["runs"]) == 20
    assert len({row["arm"] for row in report["runs"]}) == 5
    assert report == run()
    for row in report["runs"]:
        assert row["planner_calls"] == row["queries"] + 1
        assert row["human_payoff"] == row["robot_payoff"]
        assert row["candidate_metrics"]["candidate_count"] <= 3
        assert row["preference_brier"] >= 0
        assert row["regret"]["total_regret"] == pytest.approx(
            row["regret"]["generation_regret"] + row["regret"]["selection_regret"]
        )
        if row["arm"] == "known_reward_reference":
            assert row["queries"] == 0 and row["preference_brier"] == 0
    assert report["generation_tokens"] is None
    with pytest.raises(ValueError):
        require_training_eligible(report)


def test_protocol_rejects_incomparable_or_unbounded_inputs_before_planning(monkeypatch):
    calls = []
    monkeypatch.setattr(reference, "run_cirl_reference", lambda *a, **k: calls.append(k))
    problem = cirl_fixture(enabled=True)
    for kwargs in (
        {"seeds": (3, 3)},
        {"seeds": ()},
        {"seeds": (True,)},
        {"candidate_count": 4},
        {"authenticate": None},
        {"authenticate": lambda _: False},
    ):
        with pytest.raises(ValueError):
            run(**kwargs)
    for problems in (
        (problem, problem),
        (replace(problem, option_ids=("a",), reward_vectors=((1, 0),)),),
    ):
        with pytest.raises(ValueError):
            reference.run_cirl_controls(
                problems,
                seeds=(1,),
                authenticate=lambda _: True,
                enabled=True,
            )
    assert not calls


def test_disabled_and_mutating_authentication_cannot_invoke_reference_planner(monkeypatch):
    assert reference.run_cirl_controls(object(), seeds=object()) is None
    calls = []
    monkeypatch.setattr(reference, "run_cirl_reference", lambda *a, **k: calls.append(k))

    def mutate(packet):
        packet["seeds"] = []
        return True

    with pytest.raises(ValueError):
        run(authenticate=mutate)
    assert not calls


def test_admitted_three_problem_eight_seed_panel_retains_all_results():
    fixture = cirl_fixture(enabled=True)
    problems = tuple(replace(fixture, problem_id=f"problem:{i}", max_queries=0) for i in range(3))
    result = reference.run_cirl_controls(
        problems, seeds=tuple(range(8)), authenticate=lambda _: True, enabled=True
    )
    assert len(result["runs"]) == result["protocol"]["planned_runs"] == 240
    assert {row["problem_id"] for row in result["runs"]} == {p.problem_id for p in problems}
    assert all(row["planner_calls"] == 1 for row in result["runs"])
