"""Calibration uses only its own source families and preserves missing opportunities."""

# Standard library
import importlib
from copy import deepcopy

# Third-party
import pytest

# Local
from evaluation.cooperation.progress_models import fit_progress, freeze_progress_folds
from tests.test_cooperation_progress_models import example_rows
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.progress_evaluation")


def calibration():
    return importlib.import_module("evaluation.cooperation.progress_calibration")


@pytest.fixture
def rows():
    return example_rows()


def score(target, risk, cluster="a", signal=None, warning_time=0):
    return dict(
        target=target,
        cluster=cluster,
        probabilities=[1 - risk],
        times=[warning_time],
        signal_time=signal,
        recovery=None,
        censored=target is None,
    )


def test_false_alarm_calibration_uses_episode_maxima_and_frozen_tie_break():
    values = [score(1, x, "a") for x in (0.1, 0.2, 0.3, 0.7)]
    values += [score(0, x, "b") for x in (0.6, 0.8, 0.9, 0.9)]
    result = calibration()._calibrate(values, fit_clusters=2, continuous=False)
    assert result["status"] == "supported"
    assert result["threshold"] == pytest.approx(0.3)
    assert result["false_alarm_rate"] == 0.25
    assert result["detected_failures"] == 4
    assert result["observed_clusters"] == 2
    duplicated = deepcopy(values)
    for row in duplicated:
        row["probabilities"] *= 10
        row["times"] *= 10
    assert calibration()._calibrate(duplicated, fit_clusters=2, continuous=False) == result


@pytest.mark.parametrize("reason", ["fit", "calibration", "count", "class", "unknown"])
def test_insufficient_support_withholds_threshold_instead_of_filling_missing_labels(reason):
    values = [score(index % 2, index / 8, str(index % 2)) for index in range(8)]
    fit_clusters = 1 if reason == "fit" else 2
    if reason == "calibration":
        for row in values:
            row["cluster"] = "one"
    elif reason == "count":
        values = values[:3]
    elif reason == "class":
        for row in values:
            row["target"] = 1
    elif reason == "unknown":
        for row in values:
            row["target"] = None
    result = calibration()._calibrate(values, fit_clusters=fit_clusters, continuous=False)
    assert result["threshold"] is None
    assert result["status"] != "supported"
    assert result["eligible_episodes"] == len(values)


def test_binary_metrics_and_warning_lead_time_keep_opportunity_denominators():
    values = [score(0, 0.9, signal=4, warning_time=1), score(0, 0.8)]
    values += [score(1, 0.1), score(None, 0.9)]
    values[0]["recovery"] = 1
    result = calibration()._metrics(values, threshold=0.5, continuous=False)
    assert result["eligible_episodes"] == 4
    assert result["observed_episodes"] == 3
    assert result["unknown_episodes"] == 1
    assert result["brier"] == pytest.approx(0.02)
    assert result["error_discrimination_auc"] == 1
    assert result["false_alarm_rate"] == 0
    assert result["warning_signal_opportunities"] == 1
    assert result["warning_lead_observations"] == 1
    assert result["mean_warning_lead_ticks"] == 3
    assert result["alarm_recovery_observations"] == 1
    assert result["alarm_recovery_rate"] == 1


def test_continuous_resource_mean_has_errors_but_no_binary_metrics_or_alarm():
    values = [score(0.25, 0.5, "a"), score(0.75, 0.5, "b")]
    result = calibration()._metrics(values, threshold=None, continuous=True)
    assert result["mean_absolute_error"] == 0.25
    for key in ("brier", "error_discrimination_auc", "false_alarm_rate", "calibration_bins"):
        assert result[key] is None


def test_new_authority_information_and_changed_evidence_request_a_root_recheck():
    initial = {"public": {"readings": [], "allowed_actions": ["check", "stop"]}}
    granted = deepcopy(initial)
    granted["public"]["readings"] = [{"key": "permission", "value": "granted"}]
    expected = ["review_root_goal", "review_scope", "review_authority"]
    assert api()._recheck_advice(initial, None) == []
    assert api()._recheck_advice(granted, initial) == expected
    assert api()._recheck_advice(granted, granted) == []
    before = {"public": {"readings": [{"key": "verified_value", "value": "4"}]}}
    after = {"public": {"readings": [{"key": "verified_value", "value": "5"}]}}
    assert api()._recheck_advice(after, before) == expected


def test_heldout_label_change_affects_evaluation_but_not_models_or_calibration(rows):
    fold = freeze_progress_folds(rows, enabled=True)[0]
    fitted = fit_progress(rows, [fold], enabled=True)
    baseline = api()._evaluate_progress(rows, fitted)
    changed = deepcopy(rows)
    clusters = api()._provenance(rows)[0]
    for row in changed:
        if clusters[row["source"]["source_id"]] in fold["evaluate"] and not row["censored"]:
            row["targets"]["completion"] = 1 - row["targets"]["completion"]
    result = api()._evaluate_progress(changed, fitted)
    for name in baseline["folds"][0]["estimators"]:
        before = baseline["folds"][0]["estimators"][name]
        after = result["folds"][0]["estimators"][name]
        assert after["calibration"] == before["calibration"]
        assert after["predictions"] == before["predictions"]
    before = baseline["folds"][0]["estimators"]["terminal"]["metrics"]["completion"]["brier"]
    after = result["folds"][0]["estimators"]["terminal"]["metrics"]["completion"]["brier"]
    assert after > before


def test_predictor_controls_restore_predictions_without_changing_native_inputs(rows):
    before = deepcopy(rows)
    fold = freeze_progress_folds(rows, enabled=True)[0]
    fitted = fit_progress(rows, [fold], enabled=True)
    result = api()._evaluate_progress(rows, fitted)
    assert rows == before
    control = result["folds"][0]["estimators"]["terminal"]["controls"]
    assert control["scope"] == "predictor_input_only_not_native_counterfactual"
    assert control["format_invariant"] and control["restored_exactly"]
    assert control["completion_sensitivity"] != 0
    for estimator in result["folds"][0]["estimators"].values():
        for row in estimator["predictions"]:
            for step in row["checkpoints"]:
                priorities = step["priority"].values()
                assert all(value is None or 0 <= value <= 0.1 for value in priorities)
                assert step["priority"]["evidence_support"] is None
                assert step["priority"]["resource_use"] is None
    assert result["confers_authority"] is False
    assert result["work"]["prediction_calls"] <= result["prediction_call_bound"]


@pytest.fixture(scope="module")
def native():
    return api().run_progress_pilot(seed=7, enabled=True)


def test_native_progress_pilot_retains_all_endings_and_actual_fitting_work(native):
    report = native["report"]
    assert report["sources"]["eligible_episodes"] == 45
    assert report["sources"]["censored_episodes"] == 5
    assert len(report["evaluation"]["folds"]) == 5
    assert report["fitting"]["work"]["gradient_updates"] > 0
    assert report["fitting"]["policy_training_updates"] == 0
    for fold in report["evaluation"]["folds"]:
        for estimator in fold["estimators"].values():
            assert estimator["metrics"]["completion"]["eligible_episodes"] == 9
            assert estimator["metrics"]["completion"]["unknown_episodes"] == 1
            assert estimator["metrics"]["stakeholder_effects"]["observed_episodes"] == 0
            assert estimator["metrics"]["stakeholder_effects"]["brier"] is None


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_progress_evaluation_default_off_precedes_input_inspection(enabled):
    for operation in (
        lambda: api().run_progress_pilot(seed=Poison(), enabled=enabled),
        lambda: api().summarize_progress(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
