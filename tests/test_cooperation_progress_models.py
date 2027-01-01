"""Family separation, frozen targets and bounded public-only progress fitting."""

# Standard library
import importlib
import json
from copy import deepcopy

# Third-party
import pytest

# Local
from evaluation.cooperation.progress_records import FEATURE_NAMES, TARGETS
from evaluation.rmro.experiments import _panel_protocol
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.progress_models")


def checkpoint(signal, step=0.25):
    features = [0.5] * len(FEATURE_NAMES)
    features[0], features[6] = step, signal
    return {"features": features, "feature_schema": "native-public-progress-features-v1"}


def example_rows():
    result = []
    for source in _panel_protocol(7, "progress-model-test").sources:
        for index in range(5):
            value = None if index == 4 else float(index % 2)
            targets = dict.fromkeys(TARGETS)
            targets.update(completion=value, resource_use=value)
            result.append(
                {
                    "id": source.source_id + ":" + str(index),
                    "family": source.cohorts[-1],
                    "source": source.to_dict(),
                    "censored": value is None,
                    "targets": targets,
                    "checkpoints": [checkpoint(index % 2), checkpoint(index % 2, 0.5)],
                }
            )
    return result


@pytest.fixture
def rows():
    return example_rows()


def test_folds_freeze_five_disjoint_source_clusters_without_reading_labels(rows):
    folds = api().freeze_progress_folds(rows, seed=7, enabled=True)
    assert len(folds) == 5
    for fold in folds:
        assert fold["status"] == "ready"
        groups = [fold[k] for k in ("fit", "calibrate", "evaluate")]
        assert list(map(len, groups)) == [2, 2, 1]
        assert len(set(sum(groups, []))) == 5
    for row in rows:
        row["targets"] = row["checkpoints"] = Poison()
    assert api().freeze_progress_folds(rows, seed=7, enabled=True) == folds


def test_related_sources_coalesce_and_withhold_instead_of_crossing_folds(rows):
    first, second = rows[0]["source"]["source_id"], rows[5]["source"]["source_id"]
    for row in rows:
        if row["source"]["source_id"] == second:
            row["source"]["parent_ids"] = [first]
    folds = api().freeze_progress_folds(rows, enabled=True)
    assert len(folds) == 4
    assert all(f["status"] == "insufficient_disjoint_clusters" for f in folds)
    result = api().fit_progress(rows, folds, enabled=True)
    assert all(f["models"] is None for f in result["folds"])
    assert result["work"]["gradient_updates"] == 0


def test_all_four_estimators_fit_bounded_predictions_and_count_each_optimizer(rows):
    folds = api().freeze_progress_folds(rows, enabled=True)
    result = api().fit_progress(rows, [folds[0]], enabled=True)
    models = result["folds"][0]["models"]
    assert set(models) == {"continuation", "terminal", "adjacent", "ensemble"}
    assert result["work"]["fitted_models"] == 10
    assert result["work"]["gradient_updates"] == 10 * 64
    assert result["policy_training_updates"] == 0
    for name, model in models.items():
        low = api().predict_progress(model, checkpoint(0), enabled=True)
        high = api().predict_progress(model, checkpoint(1), enabled=True)
        assert set(low) == set(TARGETS)
        assert low["evidence_support"]["value"] is None
        assert low["evidence_support"]["support"]["observed_episodes"] == 0
        assert 0 <= low["completion"]["value"] <= high["completion"]["value"] <= 1
        if name == "continuation":
            assert low["completion"]["value"] == high["completion"]["value"] == 0.5
        else:
            assert low["completion"]["value"] < 0.5 < high["completion"]["value"]
            if name == "terminal":
                coefficient = model["outputs"]["completion"]["coefficients"][0][7]
                # The symmetric one-signal optimum satisfies w + sigmoid(w) - 1 = 0.
                assert abs(coefficient + high["completion"]["value"] - 1) < 0.0002
        assert low["completion"]["support"]["eligible_episodes"] == 10
        assert low["completion"]["support"]["censored_episodes"] == 2
        assert low["completion"]["support"]["observed_episodes"] == 8
        restored = json.loads(json.dumps(model))
        assert api().predict_progress(restored, checkpoint(0), enabled=True) == low


def test_heldout_labels_and_features_never_enter_fitting_or_adjacent_targets(rows):
    folds = api().freeze_progress_folds(rows, enabled=True)
    fold = folds[0]
    expected = api().fit_progress(rows, [fold], enabled=True)
    for row in rows:
        if api()._source_cluster(row, rows) not in fold["fit"]:
            row["targets"] = row["checkpoints"] = row["censored"] = Poison()
    assert api().fit_progress(rows, [fold], enabled=True) == expected


def test_adjacent_targets_are_frozen_terminal_predictions_not_live_iterates(rows):
    fold = api().freeze_progress_folds(rows, enabled=True)[0]
    fitted = api().fit_progress(rows, [fold], enabled=True)["folds"][0]
    terminal = fitted["models"]["terminal"]
    for retained in fitted["adjacent_targets"]["completion"]:
        row = next(r for r in rows if r["id"] == retained["id"])
        target = row["targets"]["completion"]
        next_value = api().predict_progress(terminal, row["checkpoints"][1], enabled=True)
        expected = 0.5 * target + 0.5 * next_value["completion"]["value"]
        assert retained["values"] == [expected, target]


def test_fitting_result_is_detached_from_mutable_input_fold(rows):
    folds = api().freeze_progress_folds(rows, enabled=True)
    result = api().fit_progress(rows, [folds[0]], enabled=True)
    retained = deepcopy(result)
    folds[0]["fit"].clear()
    assert result == retained


def test_repeated_checkpoints_do_not_give_an_episode_more_training_weight(rows):
    fold = api().freeze_progress_folds(rows, enabled=True)[0]
    first = api().fit_progress(rows, [fold], enabled=True)["folds"][0]
    for row in rows:
        row["checkpoints"] *= 2
    second = api().fit_progress(rows, [fold], enabled=True)["folds"][0]
    for name in ("continuation", "terminal", "ensemble"):
        a = api().predict_progress(first["models"][name], checkpoint(1), enabled=True)
        b = api().predict_progress(second["models"][name], checkpoint(1), enabled=True)
        assert a["completion"]["value"] == pytest.approx(b["completion"]["value"])


def test_empty_and_constant_outputs_keep_missingness_and_finite_coefficients(rows):
    for row in rows:
        if not row["censored"]:
            row["targets"]["completion"] = 1.0
    fold = api().freeze_progress_folds(rows, enabled=True)[0]
    fitted = api().fit_progress(rows, [fold], enabled=True)["folds"][0]
    for model in fitted["models"].values():
        values = api().predict_progress(model, checkpoint(0.5), enabled=True)
        assert 0.5 < values["completion"]["value"] <= 1
        assert values["recovery"]["value"] is None
        assert values["completion"]["support"]["negative_episodes"] == 0


@pytest.mark.parametrize("kind", ["overlap", "restriction", "nan", "censored", "duplicate"])
def test_invalid_training_data_or_fold_cannot_change_closed_workload(rows, kind):
    folds = api().freeze_progress_folds(rows, enabled=True)
    fold = folds[0]
    training = next(r for r in rows if api()._source_cluster(r, rows) in fold["fit"])
    if kind == "overlap":
        fold["fit"][0] = fold["evaluate"][0]
    elif kind == "restriction":
        training["source"]["split"] = "regression"
        training["source"]["restriction"] = "REGRESSION"
    elif kind == "nan":
        training["checkpoints"][0]["features"][0] = float("nan")
    elif kind == "censored":
        training["censored"] = True
    else:
        rows.append(deepcopy(rows[0]))
    with pytest.raises(ValueError):
        api().fit_progress(rows, [fold], enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_progress_fitting_is_inert_before_input_inspection(enabled):
    for operation in (
        lambda: api().freeze_progress_folds(Poison(), seed=Poison(), enabled=enabled),
        lambda: api().fit_progress(Poison(), Poison(), enabled=enabled),
        lambda: api().predict_progress(Poison(), Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
