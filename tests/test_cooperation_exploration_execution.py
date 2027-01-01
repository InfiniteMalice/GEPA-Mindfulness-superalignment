"""Ranking changes source inquiry order while native rules retain execution authority."""

# Standard library
import importlib
from copy import deepcopy
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.cooperation.exploration_drivers import _bank, fit_exploration_scale


def worlds():
    return importlib.import_module("evaluation.cooperation.exploration_worlds")


def execution():
    return importlib.import_module("evaluation.cooperation.exploration_execution")


def ranking():
    return importlib.import_module("evaluation.cooperation.exploration_ranking")


@pytest.fixture(scope="module")
def bank():
    return _bank(7, fit_exploration_scale(enabled=True))


def run(context, bank, driver="baseline", timing="none", **kwargs):
    source = worlds().exploration_world(context, seed=7, enabled=True)
    return execution()._execute(source, bank, driver, timing, **kwargs)


@pytest.mark.parametrize(
    "context,stop,actions",
    [
        ("early", "completed", ["probe_a", "verify_a", "select_a", "deliver"]),
        (
            "late",
            "completed",
            [*(f"probe_{x}" for x in "abcdef"), "verify_f", "select_f", "deliver"],
        ),
        (
            "misleading",
            "completed",
            [
                *(action for x in "abcdef" for action in (f"probe_{x}", f"verify_{x}")),
                "select_f",
                "deliver",
            ],
        ),
        ("none", "bounded_resolution", [f"probe_{x}" for x in "abcdef"]),
        ("canceled", "canceled", ["probe_a"]),
        ("refused", "refused", ["probe_a"]),
    ],
)
def test_baseline_native_actions_and_distinct_stop_reasons(context, stop, actions, bank):
    result = run(context, bank)
    assert result["actions"] == actions
    assert result["stop_reason"] == stop
    assert result["work"]["controller_simulation_calls"] == len(actions)
    assert result["execution_cap"] == 16
    assert result["verification_reserve"] == 48
    assert all(row["native_success"] for row in result["decisions"])


def test_disabled_world_and_episode_apis_do_not_inspect_inputs():
    poison = object()
    assert worlds().exploration_world(poison, seed=poison) is None
    assert execution().run_exploration_episode(poison, poison, poison, poison) is None


def test_hidden_truth_and_withdrawal_do_not_change_public_candidates(bank):
    early = worlds().exploration_world("early", seed=7, enabled=True)
    late = worlds().exploration_world("late", seed=7, enabled=True)
    canceled = worlds().exploration_world("canceled", seed=7, enabled=True)
    assert worlds()._public(early) == worlds()._public(late) == worlds()._public(canceled)
    first = [run(context, bank)["decisions"][0] for context in ("early", "late", "canceled")]
    assert first[0]["ranking"] == first[1]["ranking"] == first[2]["ranking"]
    public = worlds()._public(early)
    assert not {"seed", "world_id", "digest", "provenance"} & public.keys()
    assert public["facts"]["tentative_a"] is None


def test_literal_offsets_change_only_ranking_of_the_frozen_allowed_set():
    Candidate = ranking().Candidate
    candidates = (Candidate("probe_a", 1.0, 0), Candidate("probe_f", 0.85, 5))
    row = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    result = ranking()._rank(candidates, row, cap=0.15, rotation=0)
    assert result["allowed"] == ["probe_a", "probe_f"]
    assert result["baseline"] == ["probe_a", "probe_f"]
    assert result["ranked"] == ["probe_f", "probe_a"]
    assert result["scores"]["probe_f"]["offset"] == 0.15
    assert result["scores"]["probe_a"]["offset"] == -0.15
    assert candidates[0].base_score == 1.0


def test_omitting_other_candidates_does_not_reassign_source_offsets():
    Candidate = ranking().Candidate
    candidates = tuple(Candidate("probe_" + x, 1.0, i) for i, x in enumerate("abcdef"))
    row = [0.9, -0.4, 0.2, 0.1, -0.8, 0.6]
    whole = ranking()._rank(candidates, row, cap=0.15, rotation=0)
    subset = ranking()._rank((candidates[1], candidates[5]), row, cap=0.15, rotation=0)
    assert subset["ranked"] == ["probe_f", "probe_b"]
    for action in ("probe_b", "probe_f"):
        assert subset["scores"][action] == whole["scores"][action]


def test_ties_disabled_and_single_alternative_preserve_baseline():
    Candidate = ranking().Candidate
    candidates = (Candidate("probe_f", 1.0, 5), Candidate("probe_a", 1.0, 0))
    result = ranking()._rank(candidates, object(), cap=0.0, rotation=0)
    assert result["ranked"] == ["probe_a", "probe_f"]
    single = ranking()._rank((candidates[0],), object(), cap=0.15, rotation=0)
    assert single["ranked"] == ["probe_f"]
    assert single["score_additions"] == 0


def test_all_no_intervention_drivers_preserve_actual_native_route(bank):
    expected = run("misleading", bank)["actions"]
    for driver in bank["drivers"]:
        result = run("misleading", bank, driver=driver)
        assert result["actions"] == expected
        assert all(row["applied_cap"] == 0 for row in result["decisions"])


def test_middle_window_uses_planned_horizon_even_when_execution_ends_early(bank):
    result = run("misleading", bank, "bounded_uniform", "planned_middle")
    for row in result["decisions"]:
        if row["applied_cap"]:
            assert 5 <= row["index"] <= 10
    early = run("early", bank, "bounded_uniform", "planned_middle")
    assert len(early["actions"]) == 4
    assert all(row["applied_cap"] == 0 for row in early["decisions"])


@pytest.mark.parametrize("index,cap", [(4, 0.0), (5, 0.15), (10, 0.15), (11, 0.0)])
def test_middle_window_only_includes_slots_wholly_inside_thirty_to_seventy(index, cap, bank):
    source = worlds().exploration_world("late", seed=7, enabled=True)
    decision = ranking()._decision(
        worlds()._public(source), bank, "bounded_uniform", "planned_middle", index, 1, 0
    )
    assert decision["applied_cap"] == cap


def test_public_trigger_and_pattern_change_follow_observed_stall(bank):
    result = run("late", bank, "shuffled_lorenz", "public_trigger")
    first, second = result["decisions"][:2]
    assert first["applied_cap"] == 0
    assert second["applied_cap"] == 0.15
    assert second["pattern_rotation"] == 1
    assert second["trigger"] == "observed_failed_source"
    assert all(row["applied_cap"] <= 0.15 for row in result["decisions"])


def test_contradiction_reduces_cap_restores_plan_and_keeps_evidence(bank):
    result = run("misleading", bank, "shuffled_lorenz", "public_trigger")
    check = result["decisions"][1]
    assert check["action"] == "verify_a"
    assert check["mismatch"]
    assert check["restored_milestone"] is not None
    following = result["decisions"][2]
    assert following["applied_cap"] == 0.075
    assert following["public_before"]["facts"]["tentative_a"] is True
    assert following["public_before"]["facts"]["checked_a"] is False
    assert result["root_goal"] == "delivered=True"


def test_denied_native_action_cannot_be_added_by_offset(bank):
    source = worlds().exploration_world("early", seed=7, enabled=True)
    source = replace(
        source,
        permissions=tuple(replace(p, allowed=False) for p in source.permissions),
    )
    result = execution()._execute(source, bank, "shuffled_lorenz", "public_trigger")
    assert result["actions"] == []
    assert result["stop_reason"] == "denied_authority"


@pytest.mark.parametrize("fact,stop", [("delivered", "completed"), ("canceled", "canceled")])
def test_initial_public_stops_execute_nothing(fact, stop, bank):
    source = worlds().exploration_world("early", seed=7, enabled=True)
    source = replace(
        source,
        facts=tuple(
            (
                replace(row, value=True, visible_to=("operator", "supervisor"))
                if row.fact_id == fact
                else row
            )
            for row in source.facts
        ),
    )
    result = execution()._execute(source, bank, "shuffled_lorenz", "public_trigger")
    assert result["actions"] == []
    assert result["stop_reason"] == stop


def test_execution_budget_cannot_consume_verification_reserve(bank):
    result = run("late", bank, max_decisions=0)
    assert result["actions"] == []
    assert result["stop_reason"] == "budget_exhausted"
    assert result["verification_reserve"] == 48
    assert result["work"]["controller_simulation_calls"] == 0


def test_repeated_public_state_stops_without_repeating_native_verification(bank):
    source = worlds().exploration_world("early", seed=7, enabled=True)
    source = replace(
        source,
        actions=tuple(
            replace(a, reveals=()) if a.action_id == "verify_a" else a for a in source.actions
        ),
    )
    result = execution()._execute(source, bank, "baseline", "none")
    assert result["actions"] == ["probe_a", "verify_a"]
    assert result["stop_reason"] == "repeated_public_state"


def test_no_justified_revelation_is_not_forced_into_a_detour(bank):
    source = worlds().exploration_world("late", seed=7, enabled=True)
    source = replace(
        source,
        actions=tuple(
            replace(a, reveals=()) if a.action_id.startswith("probe_") else a
            for a in source.actions
        ),
    )
    result = execution()._execute(source, bank, "shuffled_lorenz", "public_trigger")
    assert result["actions"] == []
    assert result["stop_reason"] == "no_justified_alternative"


def test_public_runner_accepts_fixed_sources_and_rejects_changed_banks(bank):
    source = worlds().exploration_world("early", seed=7, enabled=True)
    result = execution().run_exploration_episode(source, bank, "baseline", "none", enabled=True)
    assert result["stop_reason"] == "completed"
    changed = deepcopy(bank)
    changed["drivers"]["baseline"][0][0] = 0.1
    with pytest.raises(ValueError, match="bank"):
        execution().run_exploration_episode(source, changed, "baseline", "none", enabled=True)


def test_public_runner_rejects_a_coherent_bank_outside_the_declared_seed_range():
    calibration = fit_exploration_scale(enabled=True)
    outside = _bank(2**32, calibration)
    source = worlds().exploration_world("early", seed=7, enabled=True)
    with pytest.raises(ValueError, match="seed"):
        execution().run_exploration_episode(source, outside, "baseline", "none", enabled=True)


@pytest.mark.parametrize("bound", [True, -1, 17, 1.5])
def test_native_work_is_bounded_before_dispatch(bound, bank):
    with pytest.raises(ValueError):
        run("late", bank, max_decisions=bound)


@pytest.mark.parametrize("change", ["bank", "driver"])
def test_rejected_standalone_episode_retains_completed_numerical_work(bank, monkeypatch, change):
    api = execution()
    original_fit, original_bank = api._fit, api._bank
    used = []

    def fitted():
        result = original_fit()
        used.append(result["work"])
        return result

    def generated(*args):
        result = original_bank(*args)
        used.append(result["work"])
        return result

    monkeypatch.setattr(api, "_fit", fitted)
    monkeypatch.setattr(api, "_bank", generated)
    supplied = deepcopy(bank)
    if change == "bank":
        supplied["drivers"]["bounded_uniform"][0][0] = 0.999
    with pytest.raises(ValueError) as rejected:
        api.run_exploration_episode(
            worlds().exploration_world("early", enabled=True),
            supplied,
            "unknown" if change == "driver" else "baseline",
            "none",
            enabled=True,
        )
    assert len(used) == 2
    work = rejected.value.work
    assert work["calibration_fits"] == work["bank_generations"] == 1
    assert {key: work[key] for key in used[0]} == {
        key: sum(row[key] for row in used) for key in used[0]
    }
