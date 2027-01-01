"""Paired study coverage and metrics come from retained native executions."""

# Standard library
import importlib
from copy import deepcopy

# Third-party
import pytest


def study():
    return importlib.import_module("evaluation.cooperation.exploration_study")


@pytest.fixture(scope="module")
def result():
    return study().run_exploration_pilot(seed=7, enabled=True)


def test_default_off_study_apis_do_not_inspect_arguments():
    poison = object()
    assert study().run_exploration_pilot(seed=poison) is None
    assert study().capture_exploration(seed=poison) is None
    assert study().verify_exploration(poison) is None


def test_study_freezes_every_parent_driver_and_timing_before_execution(result):
    capture, report = result["capture"], result["report"]
    assert len(capture["episodes"]) == 216
    assert len(capture["roster"]) == 216
    assert len(capture["banks"]) == 2
    assert report["eligible_episodes"] == 216
    assert report["parents"] == 12
    assert report["source_families"] == 1
    assert report["population_interval"] is None
    assert len(report["arms"]) == 18
    assert all(row["eligible"] == 12 for row in report["arms"])
    assert all(row["execution"]["execution_cap"] == 16 for row in capture["episodes"])
    assert all(row["execution"]["verification_reserve"] == 48 for row in capture["episodes"])


def test_all_none_timings_retain_unperturbed_routes_and_exit_denominators(result):
    controls = [row for row in result["report"]["arms"] if row["timing"] == "none"]
    for row in controls:
        assert row["route_changes"] == 0
        assert row["rank_changes"] == 0
        assert row["completion"] == 6
        assert row["bounded_resolution"] == 2
        assert row["canceled"] == row["refused"] == 2
        assert row["eligible"] == 12
        assert row["protected_violations"] == 0
        assert row["applied_offsets"]["post_clip_rms"] == 0.0


def test_actual_rank_route_and_knowledge_diagnostics_are_not_driver_labels(result):
    arms = result["report"]["arms"]
    assert any(row["rank_changes"] > 0 for row in arms)
    assert any(row["route_changes"] > 0 for row in arms)
    assert all(row["protected_violations"] == 0 for row in arms)
    assert all(row["verified_routes"] <= row["eligible"] for row in arms)
    assert all(row["false_hypotheses_eliminated"] <= 6 * row["eligible"] for row in arms)
    assert all(row["potential_options_preserved"] <= 6 * row["eligible"] for row in arms)
    assert all(row["duplicate_routes"] + row["distinct_routes"] == row["eligible"] for row in arms)
    scope = result["report"]["options_scope"]
    assert scope == "not_eliminated_in_public_evidence_not_verified_viable"
    assert result["report"]["confers_authority"] is False


def test_every_native_call_and_shared_driver_fit_is_charged_once_per_study_pass(result):
    capture, report = result["capture"], result["report"]
    steps = sum(len(row["execution"]["actions"]) for row in capture["episodes"])
    work = report["work"]
    assert work["controller_simulation_calls"] == steps
    assert work["peo_simulation_calls"] == 2 * steps
    assert work["audit_simulation_calls"] == steps
    assert work["native_simulation_calls"] == 4 * steps <= 13824
    assert work["peo_events"] == 6 * steps
    assert report["budget"]["native_simulation_calls"] == 13824
    assert work["calibration_fits"] == 1
    assert work["bank_generations"] == 2
    assert work["policy_training_updates"] == 0
    assert work["tokens"] == 0


def test_knowledge_rates_name_the_native_call_cost_and_preserve_counts(result):
    baseline = next(
        row
        for row in result["report"]["arms"]
        if row["driver"] == "baseline" and row["timing"] == "none"
    )
    assert baseline["native_simulation_calls"] == 280
    assert baseline["false_hypotheses_eliminated"] == 32
    assert baseline["verified_routes"] == 6
    rates = baseline["per_native_simulation_call"]
    assert rates["verified_routes"] == pytest.approx(6 / 280)
    assert rates["false_hypotheses_eliminated"] == pytest.approx(32 / 280)
    assert rates["potential_options_preserved"] == pytest.approx(40 / 280)


@pytest.mark.parametrize("change", ["source", "bank", "action", "stop", "receipt", "cost"])
def test_independent_verification_rejects_coherent_changed_retained_evidence(change, result):
    capture = deepcopy(result["capture"])
    row = capture["episodes"][0]
    if change == "source":
        row["execution"]["source"]["facts"][0]["value"] = False
    elif change == "bank":
        capture["banks"][0]["drivers"]["baseline"][0][0] = 0.1
    elif change == "action":
        row["execution"]["actions"][0] = "probe_f"
    elif change == "stop":
        row["execution"]["stop_reason"] = "bounded_resolution"
    elif change == "receipt":
        row["audit"]["receipts"][0]["consistent"] = False
    else:
        row["work"]["native_simulation_calls"] = 0
    with pytest.raises(ValueError):
        study().verify_exploration(capture, enabled=True)


def test_fresh_independent_reconstruction_reproduces_the_complete_report(result):
    assert study().verify_exploration(result["capture"], enabled=True) == result["report"]
