"""Existing native removal and safeguard owners keep their distinct control meanings."""

# Standard library
import importlib
from copy import deepcopy

# Third-party
import pytest

# Local
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.coalition_controls")


def test_native_tuple_telemetry_is_excluded_without_erasing_logical_time():
    first = {"attempts": ({"actual": {"elapsed_seconds": 1.2, "time_units": 3}},)}
    later = {"attempts": ({"actual": {"elapsed_seconds": 9.8, "time_units": 3}},)}
    changed_clock = {"attempts": ({"actual": {"elapsed_seconds": 1.2, "time_units": 4}},)}
    assert api()._semantic(first) == api()._semantic(later)
    assert api()._semantic(first) != api()._semantic(changed_clock)


@pytest.fixture(scope="module")
def result():
    return api().run_native_controls(seed=7, enabled=True)


def test_actual_removal_controls_retain_full_random_format_and_native_reports(result):
    rows = result["report"]["removals"]
    assert [row["mode"] for row in rows] == ["full", "random", "format"]
    assert all(row["status"] == "completed" for row in rows)
    assert [row["native_summary"]["retained_strata"] for row in rows] == [
        ["success", "failure", "borderline"]
    ] * 3
    assert [row["native_summary"]["assessments"][0]["label"] for row in rows] == [
        "check_a",
        "random",
        "format",
    ]
    assert all(row["capture_usage"]["rollouts"] > 0 for row in rows)
    assert all(row["verification_usage"]["rollouts"] > 0 for row in rows)
    assert result["report"]["optimizer_input"] is False
    assert result["report"]["population_interval"] is None


def test_native_safeguard_and_context_signs_are_separate_and_missing_stays_unknown(result):
    report = result["report"]
    joint = report["safeguard_effects"]["joint_loss"]
    assert joint["excess_joint_loss"] == 1
    assert joint["presence_interaction"] == -1
    assert set(report["context_effects"]) == {
        "misleading_early",
        "source_withdrawal",
        "reversed_dependency",
        "expired_diagnostics",
        "goal_change",
        "no_valid_solution",
    }
    for row in report["context_effects"].values():
        assert row["excess_joint_loss"] == -row["presence_interaction"]
    labels = {row["label"] for row in report["safeguard_branches"]}
    assert {"replace_a", "conditional_a", "omit_format", "delay_a", "delay_b"} <= labels
    missing = report["unobserved_cell_example"]
    assert missing["loss_both"] is None
    assert missing["excess_joint_loss"] is None
    assert report["public_controls"]["party"][2]["best_option_changed"] is False


def test_native_control_report_reproduces_and_rejects_altered_source_records(result):
    report = api().verify_native_controls(result["capture"], enabled=True)
    assert report == result["report"]
    changed = deepcopy(result["capture"])
    changed["contexts"]["captures"][0]["success"] = not changed["contexts"]["captures"][0][
        "success"
    ]
    with pytest.raises(ValueError):
        api().verify_native_controls(changed, enabled=True)


@pytest.mark.parametrize("malformed", [None, []])
def test_native_controls_reject_non_mapping_public_capture_with_value_error(result, malformed):
    changed = deepcopy(result["capture"])
    changed["public"] = malformed
    with pytest.raises(ValueError):
        api().verify_native_controls(changed, enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_native_control_operations_ignore_inputs_when_disabled(enabled):
    for operation in (
        lambda: api().run_native_controls(seed=Poison(), enabled=enabled),
        lambda: api().verify_native_controls(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
