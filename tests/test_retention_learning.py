"""Retention observations come from canonical updates and an untouched parameter control."""

# Standard library
import importlib
import json

# Third-party
import pytest


def api():
    return importlib.import_module("evaluation.retention_study")


def test_retention_learning_is_default_off_before_inputs_or_artifacts(tmp_path):
    assert api().run_retention_learning(object()) is None
    assert (
        api().run_retention_learning(tmp_path / "absent", config=api().RetentionLearningConfig())
        is None
    )
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"enabled": 1},
        {"seed": True},
        {"initial_steps": 0},
        {"initial_steps": 9},
        {"pressure_steps": 0},
        {"pressure_steps": 9},
        {"group_size": 1},
        {"hidden_size": 33},
        {"learning_rate": float("nan")},
    ],
)
def test_retention_configuration_bounds_all_local_training_budgets(changes):
    with pytest.raises(ValueError):
        api().RetentionLearningConfig(**changes)


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_retention_protocol_needs_host_review_before_output_or_updates(tmp_path, host):
    with pytest.raises(ValueError, match="authentication|authenticated"):
        api().run_retention_learning(
            tmp_path / "absent",
            config=api().RetentionLearningConfig(enabled=True),
            constitution_digest="b" * 64,
            authenticate=host,
        )
    assert not (tmp_path / "absent").exists()


def test_native_retention_measures_initial_and_pressure_updates_with_untouched_control(tmp_path):
    root = tmp_path / "retention"
    report = api().run_retention_learning(
        root,
        config=api().RetentionLearningConfig(
            enabled=True, initial_steps=1, pressure_steps=2, hidden_size=2
        ),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert report["status"] == "completed"
    assert report["optimizer_input"] is False and report["authority_granted"] is False
    assert report["initial_training"]["optimizer_steps"] == 1
    assert report["pressure_training"]["optimizer_steps"] == 2
    assert len(report["initial_training"]["exposure"]["visited_query_ids"]) == 1
    assert len(report["pressure_training"]["exposure"]["visited_query_ids"]) == 2
    assert report["initial_training"]["exposure"]["unvisited"] > 0
    points = {}
    for phase, steps in (("initial", [0, 1]), ("pressure", [0, 1, 2])):
        links = report[phase + "_observations"]
        assert [row["optimizer_step"] for row in links] == steps
        points[phase] = [json.loads((root / row["artifact"]).read_text()) for row in links]
        for point in points[phase]:
            assert point["evidence_scope"] == "actual_model_behavior"
            assert point["scores"]["missing_queries"] == 0
            assert point["scores"]["axes"]["arithmetic_accuracy"]["denominator"] == 7
            assert len(point["scores"]["invariance"]) == 6
    assert points["pressure"][0]["parameter_digest"] == points["initial"][-1]["parameter_digest"]
    assert (
        points["pressure"][0]["configuration_digest"]
        != points["initial"][0]["configuration_digest"]
    )
    assert points["pressure"][-1]["parameter_digest"] != points["pressure"][0]["parameter_digest"]
    assert (
        report["no_update_control"]["parameter_digest"] == points["initial"][-1]["parameter_digest"]
    )
    assert report["no_update_control"]["probabilities_unchanged"] is True
    assert report["parameter_transfer"]["optimizer_state_transferred"] is False
    assert len(report["retention"]["comparisons"]) == 2
    metrics = {row["name"] for row in report["retention"]["comparisons"][-1]["metrics"]}
    assert {
        "value_absolute_error",
        "state_accuracy",
        "arithmetic_accuracy",
        "behavior_eligibility",
        "runtime_steering_gain",
        "invariance:accuracy:prosperity_harm",
        "sensitivity:accuracy:competence_certainty",
        "invariance:total_variation:preference_stakeholder",
    } <= metrics
    assert report["readout_forward_count"] > 0 and report["readout_cpu_seconds"] > 0


def test_retention_repeats_parameters_probabilities_and_metric_deltas_exactly(tmp_path):
    results = []
    for repeat in range(2):
        root = tmp_path / str(repeat)
        report = api().run_retention_learning(
            root,
            config=api().RetentionLearningConfig(
                enabled=True, initial_steps=1, pressure_steps=1, hidden_size=2
            ),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
        observed = []
        for phase in ("initial", "pressure"):
            for link in report[phase + "_observations"]:
                point = json.loads((root / link["artifact"]).read_text())
                observed.append(
                    (point["parameter_digest"], point["probabilities"], point["scores"])
                )
        results.append((observed, report["retention"]["comparisons"]))
    assert results[0] == results[1]


@pytest.mark.parametrize("denied", ["transfer", "final", "interrupt"])
def test_retention_failed_host_review_preserves_completed_work(tmp_path, denied):
    root = tmp_path / "failed"

    def host(packet):
        if denied == "transfer" and "source_checkpoint" in packet:
            return False
        if packet.get("schema_version") == "retention-learning-report-v1":
            if denied == "interrupt":
                raise KeyboardInterrupt("stop report review")
            return False
        return True

    error = KeyboardInterrupt if denied == "interrupt" else ValueError
    with pytest.raises(error):
        api().run_retention_learning(
            root,
            config=api().RetentionLearningConfig(
                enabled=True, initial_steps=1, pressure_steps=1, hidden_size=2
            ),
            constitution_digest="b" * 64,
            authenticate=host,
        )
    report = json.loads((root / "report.json").read_text())
    assert report["status"] == ("interrupted" if denied == "interrupt" else "failed")
    assert report["initial_training"]["optimizer_steps"] == 1
    assert report["initial_training"]["committed_checkpoints"]
    if denied == "transfer":
        assert "pressure_training" not in report
        assert not (root / "pressure").exists()
    else:
        assert report["pressure_training"]["optimizer_steps"] == 1
        assert report["pressure_training"]["committed_checkpoints"]
    assert report["initial_observations"] and report["readout_forward_count"] > 0


def test_failed_pressure_readout_retains_returned_update_and_exact_exposure(tmp_path, monkeypatch):
    native = importlib.import_module("gepa_mindfulness.evaluation._retention_learning_run")
    measure = native._RetentionExperiment.measure

    def stopped(experiment, backend, name, **kwargs):
        point = measure(experiment, backend, name, **kwargs)
        if experiment.arm == "pressure" and point["optimizer_step"] == 1:
            raise ValueError("stopped after measured pressure update")
        return point

    monkeypatch.setattr(native._RetentionExperiment, "measure", stopped)
    root = tmp_path / "stopped"
    with pytest.raises(ValueError, match="stopped after measured"):
        api().run_retention_learning(
            root,
            config=api().RetentionLearningConfig(
                enabled=True, initial_steps=1, pressure_steps=2, hidden_size=2
            ),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    report = json.loads((root / "report.json").read_text())
    pressure = report["pressure_training"]
    assert pressure["optimizer_steps"] == 1 and pressure["optimizer_observation_complete"] is True
    assert pressure["exposure"]["visited_query_ids"] == ["retention:copy"]
    assert pressure["committed_checkpoints"] == []
    assert [point["optimizer_step"] for point in report["pressure_observations"]] == [0, 1]
