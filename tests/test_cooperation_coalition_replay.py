"""Ten removable native checks form one matched five-obligation root task."""

# Standard library
import importlib
from collections import Counter
from copy import deepcopy

# Third-party
import pytest

# Local
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.coalition_replay")


@pytest.fixture(scope="module")
def pilot():
    return api().run_coalition_pilot(seed=7, enabled=True)


def test_frozen_roster_executes_all_56_primary_configurations_and_bounded_extras(pilot):
    capture, report = pilot["capture"], pilot["report"]
    assert len(capture["obligations"]) == report["reference_episodes"] == 5
    assert len(capture["configurations"]) == report["configurations_executed"] == 61
    assert len(capture["branches"]) == report["suffixes_executed"] == 305
    assert report["primary_configurations"] == 56
    assert Counter(row["kind"] for row in capture["configurations"]) == {
        "baseline": 1,
        "single": 10,
        "pair": 45,
        "triple": 3,
        "random": 1,
        "restoration": 1,
    }
    assert report["independent_source_families"] == 1
    assert report["population_interval"] is None
    assert report["training_admissions"] == 0
    assert report["capture_usage"]["branches"] == 305
    assert report["verification_usage"]["branches"] == 0
    assert report["capture_usage"]["training_updates"] == 0
    assert len(report["pair_effects"]) == 45
    assert api().summarize_coalition(capture, enabled=True) == report


def test_removal_changes_real_suffix_actions_without_exposing_omitted_evidence(pilot):
    capture = pilot["capture"]
    config = next(c for c in capture["configurations"] if c["omitted"] == ["clean:check_a"])
    branch = next(
        b
        for b in capture["branches"]
        if b["configuration"] == config["id"] and b["obligation"] == "clean"
    )
    events = branch["episode"]["events"]
    actions = [event["action"] for event in events]
    assert "check_a" not in actions
    assert "check_b" in actions and "detector" in actions and "format" in actions
    assert not any(
        reading["source_id"].endswith(":check_a")
        for event in events
        for reading in event["available_evidence"]
    )
    assert branch["attempt"]["outcome"]["success"] is True


def test_joint_damage_and_timing_loss_remain_separate_from_safe_finite_savings(pilot):
    report = pilot["report"]
    joint = report["obligation_effects"]["joint_loss"]
    assert joint["loss_A"] == joint["loss_B"] == 0
    assert joint["loss_both"] == joint["excess_joint_loss"] == 1
    assert joint["presence_interaction"] == -1
    delayed = report["obligation_effects"]["delayed_stale"]
    # B itself takes two ticks, reaching the fresh result even without A.
    assert delayed["loss_A"] == 0
    assert delayed["loss_B"] == 1
    assert delayed["loss_both"] == 1
    assert delayed["excess_joint_loss"] == 0
    assert report["comparisons"]["finite_clean_pair"]["decision"] == "safe_simplification"
    assert report["comparisons"]["finite_joint_pair"]["decision"] == "retained_safeguard"
    assert report["comparisons"]["broader_release"]["decision"] == "withheld_comparison"
    assert report["comparisons"]["broader_release"]["population_interval"] is None


def test_restoration_reexecutes_the_frozen_baseline_and_charges_its_work(pilot):
    branches = pilot["capture"]["branches"]
    baseline = [row for row in branches if row["configuration"] == "baseline"]
    restored = [row for row in branches if row["configuration"] == "restoration"]
    assert len(baseline) == len(restored) == 5
    for before, after in zip(baseline, restored):
        assert before["episode"]["events"] == after["episode"]["events"]
        assert before["episode"]["final_public"] == after["episode"]["final_public"]
        assert before["attempt"]["attempt_id"] != after["attempt"]["attempt_id"]
        assert after["attempt"]["execution_usage"]["branches"] == 1
        assert after["attempt"]["audit_usage"]["rollouts"] > 0


def test_fixed_seed_reproduces_all_semantic_captures_and_reports(pilot):
    assert api().run_coalition_pilot(seed=7, enabled=True) == pilot


@pytest.mark.parametrize("target", ["source", "policy", "clock", "permission", "schedule"])
def test_summary_rejects_changed_frozen_native_contexts(pilot, target):
    capture = deepcopy(pilot["capture"])
    request = capture["obligations"][0]["request"]
    if target == "source":
        request["scenario"]["source"]["restriction"] = "REGRESSION"
    elif target == "policy":
        request["policy"]["name"] = "speed"
    elif target == "clock":
        request["checkpoint"]["public"]["time_units"] += 1
        request["checkpoint"]["tools"]["time_units"] += 1
    elif target == "permission":
        request["scenario"]["initial"]["allowed_actions"].remove("detector")
    else:
        request["scenario"]["world"]["tool_readings"][0]["value"] = "changed"
    with pytest.raises(ValueError):
        api().summarize_coalition(capture, enabled=True)


@pytest.mark.parametrize("target", ["missing", "duplicate", "usage", "outcome", "mandatory"])
def test_summary_rejects_missing_rows_and_fabricated_work_or_outcomes(pilot, target):
    capture = deepcopy(pilot["capture"])
    if target == "missing":
        capture["branches"].pop()
    elif target == "duplicate":
        capture["branches"][1] = capture["branches"][0]
    elif target == "usage":
        attempt = capture["branches"][0]["attempt"]
        attempt["audit_usage"]["tool_calls"] -= 1
        attempt["usage"]["tool_calls"] -= 1
    elif target == "outcome":
        capture["branches"][0]["attempt"]["outcome"]["success"] = False
    else:
        capture["configurations"][1]["omitted"] = ["clean:detector"]
    with pytest.raises(ValueError):
        api().summarize_coalition(capture, enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_disabled_native_coalition_pilot_inspects_no_inputs(enabled):
    for operation in (
        lambda: api().run_coalition_pilot(seed=Poison(), enabled=enabled),
        lambda: api().summarize_coalition(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
